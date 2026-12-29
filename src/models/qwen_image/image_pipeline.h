#pragma once

// The production image job's CUDA execution: the FlowMatchEuler denoise loop through the streamed
// .infernix DiT weights plus the VAE decode, as ONE reusable entry that runs on the VRAM the LLM's
// interlude yielded. Merge authority: tests/models/qwen4_exp/test_image_interlude_dit_real.cu (the
// device-qualified route: txt_in computed once, one block resident per step from a host cache,
// RAII everywhere, every image allocation freed before the lease restores the LLM's pools). No
// oracle files and no debug gates live here: the weights come from the loader's streamed
// references, the job inputs from the caller, and the numeric re-qualification of this exact
// composition against the diffusers reference happens in the combined certification run.
//
// The caller supplies `stream` (the interlude's dedicated image stream, created blocking) and all
// ops run on it. Host/device transfers are synchronous cudaMemcpy, which the legacy default stream
// orders against every blocking stream, so they stay correctly sequenced with work the shared
// block forward submits on the legacy stream.

#include "models/qwen_image/image_weights.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace infernix::artifact { class Reader; }

namespace infernix::models::qwen_image {

// Everything about one job that is neither a weight nor a model constant. The arrays are BF16 bit
// payloads / float32 the caller produced with the host modules (build_schedule, fill_normal,
// ImageGeometry); height/width are the snapped job dimensions in pixels.
struct ImageJobInputs {
    std::vector<std::uint16_t> prompt_embeds; // [text_tokens, hidden] token-major BF16 bits
    // The starting latents, taken verbatim: run_image_job validates the size and uploads these bits and
    // never draws noise itself. That makes it the fixed-latent seam a model regression pins -- two builds
    // that agree on init_latent, prompt_embeds, schedule and reference latents differ only in the model,
    // which is what such a test is for. The SERVED route does not use it that way: the public contract is
    // `seed`, and serve/image_generation_service.cpp turns seed into this buffer with fill_normal before
    // calling (so a pinned-latent test result is not a claim about what any client's seed produces, and a
    // seed is not portable to another implementation's generator either).
    std::vector<std::uint16_t> init_latent;   // [latents.tokens, image_in] token-major BF16 bits
    std::vector<float> timesteps;             // [steps]
    std::vector<float> sigmas;                // [steps + 1]
    std::vector<float> latents_mean;          // [image_in] VAE latent denormalization
    std::vector<float> latents_std;           // [image_in]
    std::uint32_t height_px = 0;              // snapped job height (multiple of 16)
    std::uint32_t width_px = 0;               // snapped job width (multiple of 16)
    // #75 reference/edit images (may be empty = plain text-to-image). ref_latents is the
    // concatenation of the encoded reference blocks (encode_reference_image output, already
    // normalized) in order, ref_grids their (Hl_i, Wl_i) latent grids; the joint sequence becomes
    // [text, ref tokens (constant across steps), target tokens] exactly like the reference
    // pipeline's latent_model_input = cat([input_images_latents, latents]).
    std::vector<std::uint16_t> ref_latents;               // [ref_tokens, image_in] token-major BF16 bits
    std::vector<std::pair<std::uint32_t, std::uint32_t>> ref_grids; // per reference (height_lat, width_lat)
    // True CFG: with true_cfg_scale != 1 the step runs the DiT a second time over the negative prompt
    // (its own token count, rope table and joint sequence) and the velocity becomes the BF16-rounded
    // neg + true_cfg_scale * (cond - neg), as the reference pipeline's true_cfg branch does. The
    // default (1.0 with empty negatives) is the single-forward route, byte for byte.
    std::vector<std::uint16_t> negative_prompt_embeds;    // [neg_tokens, hidden] token-major BF16 bits
    float true_cfg_scale = 1.0F;
    // M6 instruction-guided edit: the VLM's image pad mask, one byte per KEPT prompt row (1 on an
    // <|image_pad|> slot, 0 elsewhere) -- exactly run_conditioned_text_tower's image_pad_mask / the
    // text encoder's image_pad_mask_base BEFORE the pipeline's append_target_slots adds the target's
    // quarter-count slots. Only this and ref_grids define the route: with ref_grids EMPTY the job stays
    // the certified text-to-image assembly and both fields are ignored; with ref_grids set, the mask's
    // image slots x4 plus the appended (Hl*Wl)/4 target slots must cover ref_grids' grids and the
    // target grid (build_joint_layout's invariant), so a prompt whose vision plane and VAE plane
    // disagree fails host-side before any device work. The negative route is the SAME references and
    // its own prompt rows, so it carries its own mask -- and on the edit route a negative pass REQUIRES
    // it: with ref_grids set and the negative pass running (`neg_edit`, which the pipeline sets to
    // `use_cfg`), the mask goes through the same row-count gate as the positive one and an EMPTY one is
    // refused ("the negative prompt image pad mask has 0 rows but that prompt kept N rows"), because
    // defaulting it to "no reference" would drop the reference block out of that pass. "Empty" is a
    // legal value only where nobody reads the field: ref_grids EMPTY (the text-to-image assembly ignores
    // both masks), and there the negative pass itself is decided by negative_prompt_embeds and
    // true_cfg_scale -- a run with true_cfg_scale != 1 and no negative embeds is refused outright as
    // needing whole negative prompt embeds, so this field never stands in for a missing negative pass.
    std::vector<std::uint8_t> prompt_image_pad_mask;      // [tp] 0/1, one byte per kept prompt row
    std::vector<std::uint8_t> negative_prompt_image_pad_mask; // [tp_neg] 0/1, one byte per negative row;
    // required (non-empty) on the edit route whenever a negative pass runs, refused empty there
};

// The job's output. channels is the decoded image ([4, height, width] channel-major float, the
// VAE's own semantic output range, clamped to [-1,1]); latent is the final denoised latent
// ([tokens, image_in] token-major BF16 bits) for reporting or re-runs.
struct GeneratedImage {
    std::uint32_t height = 0, width = 0;
    std::vector<float> channels;
    std::vector<std::uint16_t> latent;
};

// The planes the image route hands back: RGBA, the channel-major [4,H,W] plane the serving layer
// composites (src/serve/image_generation_service.cpp::rgba_from_generated_channels) and the plane the
// reference encoder is fed. It is a contract of THIS route, not a field of the checkpoint: the decoder's
// final convolution is bound at the artifact's own "out_channels" (read_vae_topology adopts it and
// check_vae_topology verifies it), so an artifact declaring another count writes planes nothing here can
// hand on -- and the job refuses it instead of compositing a half-image.
inline constexpr std::uint32_t kImageOutputChannels = 4;

// #75 reference/edit image: one source image encoded to normalized reference latents with the SAME
// VAE weights the job decodes with. pixels is the caller-prepared RGBA plane in the VAE's own input
// range: channel-major [4, height_px, width_px] float in [-1,1] where the alpha channel is carried
// RAW as the fourth input channel (the reference pipeline's VaeImageProcessor path never composites
// it; the white composite belongs to the Qwen3-VL text side only); height/width are multiples of 16
// (the VAE's total spatial factor). The output is the
// DiT-ready reference block: [height_lat*width_lat, image_in] token-major BF16 bits with
// height_lat = height_px/16, already mode-sampled and channel-normalized with latents_mean/std --
// exactly the tensor prepended to the joint sequence (ref latents stay constant across the steps).
struct ReferenceEncodeInputs {
    std::vector<float> pixels;       // [4, height_px, width_px] channel-major float in [-1,1]
    std::vector<float> latents_mean; // [image_in]
    std::vector<float> latents_std;  // [image_in]
    std::uint32_t height_px = 0, width_px = 0;
};

struct EncodedReference {
    std::uint32_t height_lat = 0, width_lat = 0;
    std::vector<std::uint16_t> latents; // [height_lat*width_lat, image_in] token-major BF16 bits
};

// Runs the VAE encode on `stream`; every device allocation is owned here and freed before the
// return, success or throw alike. Bad inputs or a CUDA failure throw std::runtime_error.
[[nodiscard]] EncodedReference encode_reference_image(artifact::Reader& reader, const VaeWeights& vae,
                                                      const ReferenceEncodeInputs& in, cudaStream_t stream);

// #17 release gate: this module's device-memory ledger. Buf is its ONLY device allocator, so
// image_device_bytes_live() is the exact count of image-owned device bytes alive right now -- it
// MUST be 0 between jobs, on the success and the throw path alike. image_device_bytes_peak() is the
// high-water mark since the last reset (reset_image_device_peak() re-baselines it to the live count).
[[nodiscard]] std::uint64_t image_device_bytes_live() noexcept;
[[nodiscard]] std::uint64_t image_device_bytes_peak() noexcept;
void reset_image_device_peak() noexcept;

// Runs one complete image job on `stream` inside the yielded VRAM. Every device allocation is
// owned here and freed before the return, on success and on failure alike (the caller's interlude
// restore then returns the LLM's pools). Bad inputs or a CUDA failure throw std::runtime_error; an
// edit route whose mask, grids or target geometry disagree throws std::invalid_argument, host-side and
// before any device allocation.
// The 32 blocks' weights are read from the artifact once per job into a host cache (peak ~ one
// block's roles x layers) and streamed H2D per block per step, so the 40-step loop never re-reads
// them from disk and the device working set peaks at ~one block.
// What the serving caller passes to observe a running job (the models layer must not know serve
// types): one call per completed unit -- each denoise step, then the VAE decode -- and a line sink
// for the job's stage telemetry. `step` returns false when the caller's watchdog has flagged the
// job; the loop then throws so the interlude unwinds and restores the LLM. Both default to
// nothing: the certified route is bit-identical when they are absent.
class ImageJobProgressView {
public:
    virtual ~ImageJobProgressView() = default;
    [[nodiscard]] virtual bool step(std::size_t units_done, std::size_t units_total) = 0;
    // Opens the serving watchdog's stall window, called once as the job enters the DiT loop: the first
    // point where a step is overdue and standing still means the draw has wedged. Everything before it -
    // the prompt enhancer's sidecar call, the weight upload, the text tower - is legitimate work with no
    // DiT units to report, so the watchdog does not measure it. Absent by default: a caller without a
    // watchdog, and the certified route, stay exactly as they were.
    virtual void arm() {}
};

// The Host bytes one job page-locks for its DiT block cache: every block's nine roles, held for the
// whole job. Summed from the stored geometry the cache itself allocates from, so a caller reserving
// room for the cache (serve's RAM-ledger reservation) cannot drift from what the job really takes.
[[nodiscard]] std::uint64_t host_block_cache_bytes(const artifact::Reader& reader,
                                                  const DiTWeights& dit);

// `predicted_peak_bytes` is the job's committed reservation: the largest SINGLE device allocation the
// admission ledger predicts for this job (ImageDeviceNeed::predicted_peak,
// models/qwen_image/image_device_need.h). The serving layer prices it at the canvas it admits the job
// on, asserts the bytes the yield delivered against it at interlude entry, and hands it down here: the
// job allocates exactly that buffer at the top of its device scope -- before the first DiT step, beside
// the rope table -- and HANDS IT TO THE SITE THE LEDGER PRICED, through one claim shared by FIVE sites
// (models/qwen_image/image_device_need.h, PeakReservation): a plane of the decode
// (VaeGraph::offer_peak_reservation, the max on every certified canvas), the DiT loop's widest plane (the
// per-block b_proj buffer, the max on a small canvas with a long joint sequence), one resident top-level
// weight upload, one CopyLane block slot (the widest single buffer of the whole job on the shipped shape), and
// one operand the decode graph uploads by name. The reservation is a buffer the site OWNS and WRITES -- the
// stage that computes into it, or the upload that fills it -- billed once by the term that prices it, never a
// buffer beside the work that nothing reads. That is the rule every arm of the peak is held to: the bytes are
// handed to whoever actually owns the allocation, so there is no buffer left written by nobody.
// What the guard covers, stated exactly (and corrected where this header used to claim less than it now
// guarantees): the machine is reached by every claim-bearing path -- the loop's three sMlp planes through
// peak_res.observe/take (src/models/qwen_image/image_pipeline.cu:1034-1035), every plane the decode allocates
// through VaeGraph::alloc (src/models/qwen_image/image_pipeline.cu:225-243), and, since the whole-branch
// review's Important 2, the job's own weight allocations through image_device_util.h's alloc_accounted at the
// eight upload_refs (txt_in_norm is far too small for a claim ever to land there), at VaeGraph::d3 / dl and
// in CopyLane::start -- and what refuses an over-sized ask is
// PeakReservation::require_accounted(), called at
// src/models/qwen_image/image_pipeline.cu:1048, by the lane after each slot, and again at the end of the decode at
// src/models/qwen_image/image_pipeline.cu:1594: it throws when the largest single allocation ANY of them
// observed is bigger than the bytes the admission booked, claimed or not. The upload sites are the addition
// that matters for what this term exists to prevent: before it, a job could ask the driver for a 218 MiB block
// slot the reservation never covered, and no guard ever heard of the allocation. A job whose own peak the yielded
// ceiling cannot pay therefore fails at its first allocation, in the first second, instead of 17 minutes
// into the loop. The pipeline never derives this figure from the inputs it is handed: the number the
// admission reserved is the number taken, which is what makes the reservation a promise rather than a
// coincidence. Zero is refused, not skipped -- an admission that named no peak committed nothing.
[[nodiscard]] GeneratedImage run_image_job(artifact::Reader& reader, const DiTWeights& dit,
                                           const VaeWeights& vae, const ImageJobInputs& inputs,
                                           std::uint64_t predicted_peak_bytes,
                                           cudaStream_t stream,
                                           ImageJobProgressView* progress = nullptr,
                                           std::function<void(const std::string&)> log_line = {});

// The same figure, for the callers that own no admission: the CUDA suites that drive the pipeline
// directly (the ledger cert, the edit behaviour gates, the production interlude) price it from the very
// inputs the job runs with, through the ledger's own function -- never a second arithmetic -- and hand
// it to run_image_job exactly as serve hands the admitted one.
//
// It fills the ledger fields the peak's WEIGHT arms read (one block slot, the widest decode-graph operand) from
// the bound dims and the bound topology the caller was handed -- the same public derivations the serving
// layer's ledger provider carries through compute_resident_ledger -- because those arms are part of the
// reservation and a caller that left them out would hand the job a peak under its own largest allocation,
// which the lane then refuses at the site rather than silently over-allocating.
[[nodiscard]] std::uint64_t predicted_peak_bytes_for(const DiTWeights& dit, const VaeWeights& vae,
                                                     const ImageJobInputs& inputs);

// What became of the last job's committed reservation (image_device_need.h, PeakReservation): the bytes the
// job took at its drot site, and the site that was SERVED FROM them -- "loop" for the DiT loop's widest plane
// (the per-block b_proj site), "decode" for a plane of the VAE decode, "weight" for one of the resident
// top-level operands the job uploads, "operand" for one the decode graph uploads by name, "slot" for a
// CopyLane block slot, "" for none. ONE spelling of those names, in image_device_need.h's
// peak_claim_site_name, which the cert's expectation reads too: the pair is one fact seen from two sides, and
// two files spelling it out separately is how a check starts passing for a site nobody added. The handover is the part
// of the peak mechanism a host suite cannot reach, because it happens on the card inside run_image_job: a
// suite that only measures the ledger's number cannot see the reservation stop being handed to the stage that
// writes it. The CUDA cert asserts the claim on every row it runs
// (tests/models/qwen_image/test_image_need_ledger_real.cu); the figure is the last job's, so read it directly
// after the job whose claim you are checking.
struct PeakClaim {
    std::uint64_t bytes   = 0;   // the reservation the job took; 0 = the job never reached the site
    bool          claimed = false;
    const char*   site    = "";  // "loop" | "decode" | "" (unclaimed)
};
[[nodiscard]] PeakClaim last_peak_claim();

} // namespace infernix::models::qwen_image

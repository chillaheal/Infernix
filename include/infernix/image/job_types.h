#pragma once

// The value types the family seam speaks. They belong to the image layer, not to the protocol: a
// family is selected, prepared, priced and executed with these, and it never sees an HTTP request, a
// JSON document or a job store. The geometry, the DiT shape, the decoder topology and the resident
// inventory are the model layer's OWN records, so the price a family computes and the bytes the job
// takes are read off one object and cannot drift apart; the arrays are plain payloads the family's
// execute adapter hands to the pipeline.

#include "infernix/image/job_progress.h"
#include "models/qwen_image/image_device_need.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace infernix::image {

// The VAE encoder's input plane for one reference: channel-major [4, height_px, width_px] float in
// [-1,1] with the source alpha carried RAW as the fourth channel (never composited), and the
// reference geometry the plane was snapped to.
struct ReferencePixels {
    std::vector<float> pixels;
    std::uint32_t height_px = 0;
    std::uint32_t width_px  = 0;
};

// The vision encoder's copy of the SAME resized picture: row-major RGB8 with the alpha composited
// over white. The VAE plane above keeps the raw alpha and is never composited.
struct ReferenceVisionPlane {
    std::vector<std::uint8_t> rgb;
    std::uint32_t height_px = 0;
    std::uint32_t width_px  = 0;
};

// Both copies of one reference, from one decode and one resize, in the order the client sent them.
// source_width_px/source_height_px are the DECODED size, before any snap: the canvas of an edit
// follows the picture the client sent, not the plane the VAE was fed.
struct PreparedReference {
    ReferencePixels      vae;
    ReferenceVisionPlane vision;
    std::uint32_t source_width_px  = 0;
    std::uint32_t source_height_px = 0;
};

// The exact templated prompt the family's text tower will run: the rendered text, its full causal ids,
// and the leading system-prefix rows the DiT lane drops. Producing it is PURE HOST WORK (the family's
// own tokenizer and chat template), which is why it is a record of its own and not a device input: the
// family's prepare step renders, and the price reads the row COUNT (`tokens()`), while the forward that
// turns these ids into conditioning is the device step's work. The serving layer counts nothing -- it
// owns no tokenizer and no template, and a route that counted rows its own way would admit a job on a
// sequence the family never builds.
struct RenderedPrompt {
    std::string rendered;
    std::vector<int> ids;
    std::size_t drop_rows = 0;

    // The rows the joint sequence actually carries.
    [[nodiscard]] std::size_t tokens() const noexcept { return ids.size() - drop_rows; }
};

// What one request asks the family to prepare: the canvas, the schedule length, the guidance, the
// seed, the reference planes, and the rendered conditioning the host half produced for it. The two
// paths are the operator's (--image-artifact, --image-text-processor): a family binds the artifact it
// was named for and renders with the processor it was given, never with a guess.
struct PreparedJobRequest {
    std::string prompt;
    std::string negative_prompt;         // required non-empty when cfg_scale is above 1
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::uint32_t steps = 0;
    double cfg_scale = 1.0;
    std::uint64_t seed = 0;
    // The token-major BF16 prompt rows the family's text tower produced, and the negative rows for a
    // true-CFG pass. Empty negative rows are the single-forward route.
    std::vector<std::uint16_t> prompt_embeds;
    std::vector<std::uint16_t> negative_prompt_embeds;
    // The conditioned tower's picture rows for each lane: one byte per KEPT row, 1 where the row carries a
    // quarter of an image block. They are the tower's output, and the serving layer owns the tower
    // (AGENTS.md forbids the model and plugin side from acquiring media), so they travel in beside the
    // embeds they belong to and the family forwards them verbatim. The pipeline's joint layout refuses a
    // job whose mask does not cover its reference and target grids (image_pipeline.h), so a reference
    // request without them fails at the seam that owns them, not inside the family.
    std::vector<std::uint8_t> prompt_image_pad_mask;
    std::vector<std::uint8_t> negative_prompt_image_pad_mask;
    // The starting latents and the schedule, taken verbatim: the route's seed-to-latents conversion
    // (models/qwen_image/noise.h) and the artifact's schedule are the serving layer's, and run_image_job
    // validates the sizes and uploads these bits without drawing noise of its own. The family seeds and
    // schedules nothing: a second seeding site is a second picture, and the --reproducible contract has one.
    std::vector<std::uint16_t> init_latent;
    std::vector<float> timesteps;
    std::vector<float> sigmas;
    // The reference planes, owned IMMUTABLY at this boundary and shared from it. The canvas walk
    // prepares the same picture at every rung, and a PreparedJob is a copy of this request, so planes
    // held by value would be deep-copied per rung: a 1024x1024 reference is 4 MB of channel-major
    // float plus 3 MB of composited RGB per copy, and the walk runs a dozen rungs. A handle is the
    // whole of what a copy moves, and the planes are frozen the moment the request is built -- the
    // family reads them host-side (the reference accounting) and device-side (the VAE encode, the
    // vision tower) and writes through none of it. Null is "no references", and the accessor below is
    // how a reader that names no edit reads the same list.
    std::shared_ptr<const std::vector<PreparedReference>> references;
    // The rows each lane's rendered prompt carries after the family's own renderer dropped its system
    // prefix. Rendering is the family's host work (its tokenizer, its chat template), so a caller that
    // asks the family to prepare a job names the prompt and the family counts the rows itself; these
    // fields ARE that count, for a caller that already rendered -- the suite that qualifies the price
    // and the joint ceiling writes them, which is what lets both be graded without a processor. A
    // family takes the row count from nowhere else: the serving layer owns no tokenizer, and a route
    // that counted conditioning its own way admits a job on a sequence the family never builds.
    std::uint32_t prompt_rows = 0;
    std::uint32_t negative_prompt_rows = 0;
    std::string artifact_path;
    std::string processor_path;

    // The planes this request carries, for a reader that asks no question about ownership: a job with
    // no edit reads the one empty list every such job shares, so a consumer writes its loop once and
    // never dereferences a null handle. The list is the caller's, shared and const: nothing may be
    // added to, resized or written through it after the request is built.
    [[nodiscard]] const std::vector<PreparedReference>& referenced_planes() const noexcept {
        static const std::vector<PreparedReference> k_no_references{};
        return references != nullptr ? *references : k_no_references;
    }
};

// What one artifact declares, read host-side by the model layer's own loaders (bind_dit, bind_image_vae,
// bind_image_vision, read_vae_denorm, compute_resident_ledger). Plain data of the model layer's own
// records, so the family's host half is one function over this: production builds it from the artifact,
// and the suite writes it, which is what lets the refusals, the token accounting and the forwarding be
// qualified without a card. Nothing here is a value a family is allowed to guess.
struct FamilyArtifactFacts {
    infernix::models::qwen_image::DiTDims dit{};
    infernix::models::qwen_image::VisionLaneDims vision{};
    infernix::models::qwen_image::VaeTopology vae{};
    infernix::models::qwen_image::ResidentLedger resident{};
    std::vector<float> latents_mean;   // [image_in] the VAE's own per-channel latent mean
    std::vector<float> latents_std;    // [image_in] and std, read together with the topology
    // The bytes the DiT block host cache page-locks for one draw, read from the artifact by
    // qi::host_block_cache_bytes (the same derivation the job's own log line bills, so the room the
    // interlude lends and the room the lane fills are read from one source). 0: the family cannot
    // price it, and the job then asks for no loan at all -- never a guess.
    std::uint64_t host_pin_bytes = 0;
};

// The prepared job: what the family decided, and everything the price and the device work read.
// Owned by the job, so the ledger's two artifact-owned references (vae, resident) outlive the
// arithmetic that consumed them, and the job that runs is the job that was priced.
struct PreparedJob {
    PreparedJobRequest request;

    // The artifact's own answers, read host-side before any VRAM is yielded.
    infernix::models::qwen_image::DiTDims dit{};
    infernix::models::qwen_image::VisionLaneDims vision{};
    infernix::models::qwen_image::VaeTopology vae{};
    infernix::models::qwen_image::ResidentLedger resident{};

    // The two renders the host step produced, kept for the device step: the tower forwards exactly the
    // ids that were counted, so the sequence the job is priced on and the sequence it runs are one
    // render. Empty for a caller that supplied the rows and the conditioning itself.
    RenderedPrompt prompt;
    RenderedPrompt negative_prompt;

    // The job's numeric inputs, in the plain form the execute adapter hands the pipeline.
    std::vector<std::uint16_t> prompt_embeds;
    std::vector<std::uint16_t> negative_prompt_embeds;
    std::vector<std::uint16_t> init_latent;
    std::vector<float> timesteps;
    std::vector<float> sigmas;
    std::vector<float> latents_mean;
    std::vector<float> latents_std;
    std::vector<std::uint16_t> ref_latents;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> ref_grids;
    std::vector<std::uint8_t> prompt_image_pad_mask;
    std::vector<std::uint8_t> negative_prompt_image_pad_mask;
    std::uint32_t height_px = 0;
    std::uint32_t width_px  = 0;
    float true_cfg_scale = 1.0F;

    // The page-lock the job will hold for the block cache, carried from the facts (see
    // FamilyArtifactFacts::host_pin_bytes). The serving layer hands it to Engine::run_image_interlude,
    // which lends it from the chat model's expert tier for the duration of the draw; the lane's own
    // account (image_device_util.h's HostCacheAccounting) reports the pinned bytes against this number.
    std::uint64_t host_pin_bytes = 0;

    // The terms the price is computed from: the rows of each sequence and the reference planes the
    // vision lane is charged for. The peak the client's admission paid for travels to the lane
    // unchanged; the pipeline derives no peak of its own.
    std::uint32_t text_tokens     = 0;
    std::uint32_t negative_tokens = 0;
    std::uint32_t ref_tokens      = 0;
    std::uint32_t vision_tokens   = 0;
    std::uint32_t reference_lanes   = 0;
    std::uint32_t reference_patches = 0;
    std::uint64_t predicted_peak_bytes = 0;
};

// The finished picture as the device work leaves it: RGBA8 bytes on the host and their size, exactly
// what a picture encoder consumes. The encode, the base64 and the file are the caller's work after
// the device scope ends.
struct FinishedPicture {
    std::vector<std::uint8_t> rgba;
    std::uint32_t width  = 0;
    std::uint32_t height = 0;
};

} // namespace infernix::image

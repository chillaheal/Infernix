#pragma once

// The value types the family seam speaks. They belong to the image layer, not to the protocol: a
// family is selected, prepared, priced and executed with these, and it never sees an HTTP request, a
// JSON document or a job store. The geometry, the DiT shape, the decoder topology and the resident
// inventory are the model layer's OWN records, so the price a family computes and the bytes the job
// takes are read off one object and cannot drift apart; the arrays are plain payloads the family's
// execute adapter hands to the pipeline.

#include "models/qwen_image/image_device_need.h"

#include <atomic>
#include <chrono>
#include <cstdint>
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
    std::vector<PreparedReference> references;
    std::string artifact_path;
    std::string processor_path;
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

// steady_clock::now() as nanoseconds since the epoch, the unit `last_progress` carries.
[[nodiscard]] inline long long progress_clock_now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// The live progress state of one running job. The job thread is its only writer (the pipeline's step
// hook); the caller's watchdog is a lock-free reader that raises `stalled`. The family's execute
// adapter reports the pipeline's units through it, and the pipeline's loop throws at the next step
// boundary once a stall is set, which is the only point where unwinding is safe.
struct ImageJobProgress {
    // -1 until the pipeline reports its first step; then a monotone 0-100.
    std::atomic<int> percent{-1};
    // progress_clock_now(), re-stamped by every advance().
    std::atomic<long long> last_progress{progress_clock_now()};
    std::atomic<bool> stalled{false};
    // The gate on the watchdog: the span before the first DiT step is not a span whose silence means
    // a wedged draw (the job may be uploading weights), so the watchdog measures only from arm(),
    // which the pipeline calls as it enters the loop. Sticky in both directions.
    std::atomic<bool> armed{false};

    // Begins the monitored phase: stamps the clock and lets the watchdog measure this job.
    void arm(long long at_ns = progress_clock_now()) {
        last_progress.store(at_ns, std::memory_order_relaxed);
        armed.store(true, std::memory_order_relaxed);
    }

    // Records one step. False once the watchdog has flagged the job: the pipeline hook then throws
    // rather than continuing a wedged generation. An unchanged integer percent is still liveness, so
    // every step re-stamps the clock.
    bool advance(int pct, long long at_ns = progress_clock_now()) {
        percent.store(pct, std::memory_order_relaxed);
        last_progress.store(at_ns, std::memory_order_relaxed);
        return !stalled.load(std::memory_order_relaxed);
    }
};

} // namespace infernix::image

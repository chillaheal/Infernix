// The Qwen-Image-2.1 family: the numbers the protocol advertises, and the three steps a job runs through.
// The constants are copied from the values the route shipped with (src/serve/openai_images.h) and from what
// the checkpoint's own VAE config declares (z_dim, scale_factor_spatial); the steps call the model layer's
// own functions, so the geometry a job is priced on and the geometry it runs on are one reading of one
// artifact. The family's picture-producing code is the half that names a model type: the derivation of the
// pipeline's progress view and the VAE encode of one reference plane, in families/qwen_image_job_helpers.h.
// The progress mapping, the reference loop and the RGBA mapping are the shared inline helpers in
// infernix/image/job_helpers.h, which the serving route compiles too, and the seed's latents, the schedule
// and the conditioned tower's pad masks are handed in by
// the serving layer, which owns the tower and the media. What is here is the family's own judgement: what a
// request may ask for, what the canvas snaps to, what each lane's joint sequence costs, and the price.

#include "families/qwen_image_2_1.h"

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "artifact/schema.h" // ArtifactError: what a weight that will not bind throws
#include "families/qwen_image_job_helpers.h"
#include "infernix/image/family.h"
#include "infernix/image/job_helpers.h"
#include "infernix/image/text_tower.h"
#include "infernix/ops/image_joint_limits.h"
#include "models/qwen_image/image_device_need.h"
#include "models/qwen_image/image_device_util.h"
#include "models/qwen_image/image_job.h"
#include "models/qwen_image/image_pipeline.h"
#include "models/qwen_image/image_weights.h"
#include "models/qwen_image/joint_layout.h"
#include "models/qwen_image/noise.h"

#include <spdlog/logger.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infernix::image {
namespace {

namespace qi = infernix::models::qwen_image;

// The two paths the operator named, recorded once by init_family and read by every prepare and execute:
// the family binds the artifact it was named for and renders with the processor it was given. A family
// that was never initialised answers the same documented refusal every time -- there is no half-built
// family in a running server, because the lane builds it before the first request and a failure there is
// a startup failure.
struct FamilyConfig {
    std::string artifact_path;
    std::string processor_path;
    std::shared_ptr<spdlog::logger> logger;
};

std::mutex g_config_mutex;
FamilyConfig g_config;

[[nodiscard]] FamilyConfig configured() {
    const std::lock_guard lock(g_config_mutex);
    return g_config;
}

// The family's pixels-per-latent-row, named so that the guard under it and the contract over it are one
// reading of it: this is the checkpoint's own vae/config.json scale_factor_spatial, the same value
// read_vae_topology adopts from a live artifact and check_vae_topology verifies against every bound
// decoder weight.
constexpr std::uint32_t kSpatialDownscale = 16u;
// The DiT's 2x2 latent packing -- the same factor the serving layer names kDiTLatentPatchMerge, whose own
// header's static_assert(image_latent_grid_px(16U) == 32U) is what ties that factor to the artifact's
// packing. Spelled here as the grid's multiplier only: the grid's ONE definition stays the serving
// layer's, and this is the second (the product), which the canvas snap, the walk's step and the joint
// refusal's advice all divide and step by.
constexpr std::uint32_t kDiTLatentPatchMerge = 2u;
// The grid a side is snapped to and taken modulo, computed as the serving layer computes it.
constexpr std::uint32_t kLatentGridPx = kSpatialDownscale * kDiTLatentPatchMerge;

// The one guard on the number the route divides by, and it is compile time. The serving layer snaps a
// side to, and takes a side modulo, this grid. A grid of ZERO would put "0 % 0" in the request path -- an
// integer division by zero in the server, caused by a client's body -- and the route cannot check it at
// run time: the grid is a family fact, not a per-request one, and the process with no image lane has no
// contract to check at all (it answers 503 before it reads a request, which is why that gate is a
// function of nothing). So the shipped family's own declaration proves it, over the exact non-wrapping
// condition, with no runtime guard anywhere.
static_assert(kSpatialDownscale != 0u &&
                  kSpatialDownscale <= std::numeric_limits<std::uint32_t>::max() / kDiTLatentPatchMerge,
              "the shipped family's declared pixels-per-latent-row is non-zero and small enough that the "
              "grid cannot wrap to zero: a family that declares a 0 downscale, or one large enough for "
              "spatial_downscale * 2 to wrap, is refused at compile time and never reaches a request");
static_assert(kLatentGridPx != 0u,
              "the shipped family's latent grid -- spatial_downscale times the DiT's 2x2 latent packing, "
              "the divisor every side is snapped to and taken modulo by in the serving layer's size gate "
              "-- is non-zero, so no request can ever divide by it");

// The artifact's host-side answers, read the way the serving layer reads them: one Reader/Binder per
// question, Binder::finish() at the end of each, and the resident inventory computed AFTER the plan
// was built and discarded. No weight is materialized by asking, and nothing here is a constant: an
// artifact that declares a different decoder is bound, verified and priced at its own geometry, and
// bind_image_vae refuses one whose stored weights disagree with it.
[[nodiscard]] FamilyArtifactFacts read_artifact_facts_once(const std::string& artifact_path) {
    FamilyArtifactFacts facts;
    {
        artifact::Reader reader(artifact_path);
        artifact::Binder binder(reader);
        const qi::DiTWeights       dit   = qi::bind_dit(binder);
        const qi::VaeWeights       vae   = qi::bind_image_vae(binder);
        const qi::TextTowerWeights tower = qi::bind_text_encoder(binder);
        // The topology the binding just read and verified is what says how long the denormalization
        // must be: read_vae_denorm refuses a pair whose length disagrees with the artifact's z_dim.
        const qi::VaeDenorm denorm = qi::read_vae_denorm(binder, vae.topology);
        facts.dit  = dit.dims;
        facts.vae  = vae.topology;
        facts.latents_mean = denorm.mean;
        facts.latents_std  = denorm.std;
        if (denorm.mean.size() != dit.dims.image_in) {
            throw std::runtime_error(
                "image job: the artifact's VAE denormalization length differs from the DiT image_in");
        }
        (void)std::move(binder).finish();
        facts.resident = qi::compute_resident_ledger(reader, dit, vae, tower);
        // The page-lock the draw will need for its block cache, read off the same nine roles the
        // cache fills (image_pipeline.cu's host_block_cache_bytes, the number the job's own "host
        // cache | need" line bills). One source for the loan the interlude asks for and the account
        // the lane reports: an admission that priced a different cache than the job pins is a bug
        // this line makes impossible.
        facts.host_pin_bytes = qi::host_block_cache_bytes(reader, dit);
    }
    {
        artifact::Reader reader(artifact_path);
        artifact::Binder binder(reader);
        const infernix::image::VisionDims v = qi::bind_image_vision(binder).dims;
        (void)std::move(binder).finish();
        facts.vision.hidden       = v.hidden;
        facts.vision.intermediate = v.intermediate;
        facts.vision.head_dim     = v.head_dim;
        facts.vision.patch        = v.patch;
        facts.vision.temporal     = v.temporal;
        facts.vision.merge        = v.merge;
        facts.vision.out_hidden   = v.out_hidden;
    }
    return facts;
}

// One reading of one artifact, for the whole process. The admission prepares a job once per canvas it
// walks (a 2048x2048 ask walks a dozen steps), and every step asks the same question of the same
// container; the four providers this family replaced were each lazily cached for exactly that reason, and
// an uncached prepare would open the artifact a dozen times per draw. The cache is keyed by path, so the
// suite's hand-written records never enter it, and a path is never read twice.
[[nodiscard]] const FamilyArtifactFacts& cached_artifact_facts(const std::string& artifact_path) {
    static std::mutex registry_mutex;
    static std::unordered_map<std::string, FamilyArtifactFacts> registry;
    const std::lock_guard lock(registry_mutex);
    if (auto found = registry.find(artifact_path); found != registry.end()) { return found->second; }
    const FamilyArtifactFacts facts = read_artifact_facts_once(artifact_path);
    return registry.emplace(artifact_path, facts).first->second;
}

// The refusal the family answers with when the artifact it was named for cannot be read. The caller
// publishes its own 503 for this kind and logs these words, so naming the component here is for the
// operator's terminal, never for the client's response body.
[[nodiscard]] PreparedJobFailure artifact_failure(const std::string& what) {
    return PreparedJobFailure{PrepareRefusal::Artifact,
                              "qwen-image-2-1: the image artifact's " + what + " cannot be read"};
}

// The ledger's request for a prepared job: the target's snapped geometry, the bound DiT's shape, the
// rows of each sequence, and the reference planes the ViT lane is CHARGED for. vae and resident are
// references to the job's own readings, which is what forces every price to name the artifact it
// prices.
[[nodiscard]] qi::ImageDeviceNeedRequest need_request(const PreparedJob& job) {
    // The two artifact-owned members are references with no default, bound here to the job's own
    // readings: the price and the work cannot then be sized from two different artifacts.
    return qi::ImageDeviceNeedRequest{
        .geometry          = qi::ImageGeometry::derive(job.height_px, job.width_px),
        .dims              = job.dit,
        .text_tokens       = job.text_tokens,
        .negative_tokens   = job.negative_tokens,
        .ref_tokens        = job.ref_tokens,
        .vision_tokens     = job.vision_tokens,
        .vision            = job.vision,
        .reference_lanes   = job.reference_lanes,
        .reference_patches = job.reference_patches,
        .vae               = job.vae,
        .resident          = job.resident,
    };
}

// The request's own terms, the ones a client controls and the family refuses before it opens anything:
// the canvas, the schedule length, the guidance, the reference count, and true CFG's negative prompt. The
// prepare step runs these over the request alone so a refused request is refused without touching the
// artifact, and the facts step runs them again over the record it prices.
[[nodiscard]] std::expected<void, PreparedJobFailure>
validate_request_shape(const PreparedJobRequest& request) noexcept {
    const FamilyConstants& c = qwen_image_2_1_family().constants;
    const auto refused = [](std::string words) {
        return std::unexpected(PreparedJobFailure{PrepareRefusal::Request, std::move(words)});
    };
    if (request.width < c.minimum_dimension || request.width > c.maximum_dimension ||
        request.height < c.minimum_dimension || request.height > c.maximum_dimension) {
        return refused("qwen-image-2-1: the canvas is outside the family's dimension range " +
                       std::to_string(c.minimum_dimension) + ".." +
                       std::to_string(c.maximum_dimension) + " pixels");
    }
    if (request.steps < c.minimum_steps || request.steps > c.maximum_steps) {
        return refused("qwen-image-2-1: the step count is outside the family's step range " +
                       std::to_string(c.minimum_steps) + ".." + std::to_string(c.maximum_steps));
    }
    if (request.cfg_scale < c.minimum_cfg_scale || request.cfg_scale > c.maximum_cfg_scale) {
        return refused("qwen-image-2-1: the guidance scale is outside the family's range " +
                       std::to_string(c.minimum_cfg_scale) + ".." +
                       std::to_string(c.maximum_cfg_scale));
    }
    if (request.referenced_planes().size() > c.maximum_references) {
        return refused(
            "qwen-image-2-1: the request carries more references than the family allows (" +
            std::to_string(c.maximum_references) + " at most)");
    }
    if (request.cfg_scale > 1.0 && request.negative_prompt.empty()) {
        return refused(
            "qwen-image-2-1: true CFG requires a negative prompt to guide away from");
    }
    return {};
}

// The smallest canvas a refused request can be traded for: the asked canvas shrunk until its target
// tokens fit what the ceiling leaves, longer side first, one grid step at a time, never below one step --
// which keeps the aspect the client chose instead of trading it for a square. The step is the family's
// own grid (spatial_downscale times the DiT's 2x2 latent packing), so a canvas this walk lands on is one
// the family's latent geometry can tile. This is the walk the joint-sequence refusal names a size from:
// a refusal that says only "too long" sends the caller away to guess, and on the deployed engine an edit
// asked for 2048x2048, was refused five rounds running with a message that named both numbers and no
// size, and only on the sixth did the model find 1536 by itself.
[[nodiscard]] std::pair<std::uint32_t, std::uint32_t> largest_fitting_canvas(
    std::uint32_t width_px, std::uint32_t height_px, const long long target_budget,
    const std::uint32_t grid_step) noexcept
{
    const auto tokens = [](const std::uint32_t w, const std::uint32_t h) {
        return static_cast<long long>(qi::ImageGeometry::derive(h, w).tokens);
    };
    std::uint32_t w = std::max(grid_step, width_px);
    std::uint32_t h = std::max(grid_step, height_px);
    while ((w > grid_step || h > grid_step) && tokens(w, h) > target_budget) {
        if (w >= h) { w = w > 2U * grid_step ? w - grid_step : grid_step; }
        else        { h = h > 2U * grid_step ? h - grid_step : grid_step; }
    }
    return {w, h};
}

} // namespace

// The family's host half over one artifact's declared facts. Every refusal names itself and the number it
// refused against, every array the serving layer handed in travels to the job verbatim, and the peak is the
// ledger's own arithmetic over the facts it was given -- never a scaled area guess. This is the whole of
// prepare that runs without a card: the prepare step is this over the artifact's reading of the record.
[[nodiscard]] std::expected<PreparedJob, PreparedJobFailure>
prepare_qwen_image_2_1_from_facts(const PreparedJobRequest& request,
                                  const FamilyArtifactFacts& facts) noexcept {
    try {
        const FamilyConstants& c = qwen_image_2_1_family().constants;
        if (auto shape = validate_request_shape(request); !shape) {
            return std::unexpected(shape.error());
        }
        if (facts.dit.hidden == 0 || facts.dit.image_in == 0) {
            return std::unexpected(PreparedJobFailure{
                PrepareRefusal::Unpriceable,
                "qwen-image-2-1: the artifact declared no DiT shape, so nothing can be priced"});
        }
        // The resident inventory has to say something before anything is priced. An all-zero ledger is an
        // artifact whose binding never ran, and pricing a job with no resident bytes reserves nothing for
        // the weights that then occupy the card -- which is the failure this ledger exists to make
        // impossible. It is the artifact's own answer that is missing, so it is the 500 named for the
        // field (the same class as a lane with no declared plane), never a 503 a client could shrink a
        // canvas out of.
        if (facts.resident.total() == 0) {
            return std::unexpected(PreparedJobFailure{
                PrepareRefusal::Unpriceable,
                "qwen-image-2-1: the image job cannot be sized: the resident inventory is empty "
                "(every infernix::image::ResidentLedger field is 0), so the binding never reported what it binds and "
                "leaves on the device, and an admission that reserves nothing for the job's weights "
                "would admit a job that OOMs on them"});
        }

        PreparedJob job;
        job.request = request;
        job.dit      = facts.dit;
        job.vision   = facts.vision;
        job.vae      = facts.vae;
        job.resident = facts.resident;
        job.latents_mean = facts.latents_mean;
        job.latents_std  = facts.latents_std;
        // The loan the interlude will ask the chat model's expert tier for, verbatim from the
        // artifact's facts: the serving layer forwards it, the Engine lends it, and the lane's own
        // account reports the pinned bytes against it. 0 travels as 0 (an unpriceable cache borrows
        // nothing, and the picture runs as it did before the lease existed).
        job.host_pin_bytes = facts.host_pin_bytes;

        // The canvas the lane will really draw: the request snapped to the VAE's multiple of 32.
        const qi::ImageGeometry geom = qi::ImageGeometry::derive(request.height, request.width);
        job.height_px = geom.height;
        job.width_px  = geom.width;

        // The arrays the caller supplied -- pre-computed conditioning, the conditioned tower's picture
        // masks, the seed's latents and the artifact's schedule -- forwarded unchanged. A served request
        // supplies none of them: the family renders the prompt, seeds the noise, builds the schedule and
        // runs the tower forward itself, in the one place each of those belongs. A device-qualified
        // regression that hands in its own bytes is answered with exactly those bytes, and
        // run_image_job validates the sizes it is handed.
        job.prompt_embeds                = request.prompt_embeds;
        job.negative_prompt_embeds       = request.negative_prompt_embeds;
        job.prompt_image_pad_mask        = request.prompt_image_pad_mask;
        job.negative_prompt_image_pad_mask = request.negative_prompt_image_pad_mask;
        job.init_latent                  = request.init_latent;
        job.timesteps                    = request.timesteps;
        job.sigmas                       = request.sigmas;
        if (request.cfg_scale > 1.0) {
            job.true_cfg_scale = static_cast<float>(request.cfg_scale);
        }

        // The reference terms the price reads, from the planes the host already prepared. Each vision
        // token is one pad row that expands to merge*merge joint rows, and the patch grid is the
        // artifact's own patch size; the lane is billed for the WIDEST plane this job hands it.
        const std::uint32_t patch = facts.vision.patch == 0 ? 1U : facts.vision.patch;
        const std::uint32_t merge = facts.vision.merge == 0 ? 1U : facts.vision.merge;
        std::uint64_t vision_tokens = 0;
        for (const PreparedReference& reference : request.referenced_planes()) {
            const std::uint32_t h = reference.vision.height_px;
            const std::uint32_t w = reference.vision.width_px;
            vision_tokens += static_cast<std::uint64_t>(h / patch / merge) * (w / patch / merge);
            const std::uint32_t planes = (w / patch) * (h / patch);
            job.reference_patches = std::max(job.reference_patches, planes);
        }
        job.reference_lanes = static_cast<std::uint32_t>(request.referenced_planes().size());
        job.vision_tokens   = static_cast<std::uint32_t>(vision_tokens);
        job.ref_tokens      = static_cast<std::uint32_t>(vision_tokens * merge * merge);
        // The rows each lane's rendered prompt carries. The renderer produced them: the prepare step
        // renders with the processor the family was given, and the suite that qualifies the price writes
        // them into the record it hands this function. Nothing here counts rows off a byte length -- the
        // serving layer owns no tokenizer, and a route that measured conditioning its own way would
        // admit a job on a sequence the family never builds.
        job.text_tokens     = request.prompt_rows;
        job.negative_tokens = request.negative_prompt_rows;

        // The joint sequence's LENGTH is a host fact once the rows are known, so it is refused here -- the
        // same arithmetic the attention Op's ceiling is checked against (models/qwen_image/joint_layout.h),
        // per lane, because the CFG negative pass is its own joint sequence over the SAME references. A
        // request over the ceiling is the client's own to hear about, with the number, before any VRAM is
        // yielded; the family's ceiling is the constant the protocol advertises.
        //
        // Naming the two numbers is not enough to act on, so the refusal names a canvas too. The joint
        // count is rows + 3 * vision + target and of those only the target is the canvas, so the asked
        // canvas shrunk one grid step at a time until its own tokens fit what the ceiling leaves is the
        // biggest one this prompt fits; when not even the smallest canvas does, the answer says so
        // plainly instead of advising a shrink that cannot help. Measured on the deployed engine: an edit
        // was refused five rounds running with a message that named both counts and no size, and only on
        // the sixth did the model find 1536 by itself.
        const std::pair<const char*, std::uint32_t> lanes[] = {
            {"prompt", job.text_tokens}, {"negative prompt", job.negative_tokens}};
        const std::uint32_t joint_grid = c.spatial_downscale * kDiTLatentPatchMerge;
        for (const auto& [lane, rows] : lanes) {
            if (rows == 0) { continue; }
            const long long joint = qi::joint_token_count(static_cast<long long>(rows),
                                                          static_cast<long long>(job.vision_tokens),
                                                          static_cast<long long>(geom.tokens));
            if (joint > static_cast<long long>(c.joint_max_tokens)) {
                const long long budget =
                    static_cast<long long>(c.joint_max_tokens) - (joint - static_cast<long long>(geom.tokens));
                const auto [fit_w, fit_h] =
                    largest_fitting_canvas(request.width, request.height, budget, joint_grid);
                const std::string advice =
                    qi::joint_token_count(
                        static_cast<long long>(rows), static_cast<long long>(job.vision_tokens),
                        static_cast<long long>(qi::ImageGeometry::derive(fit_h, fit_w).tokens)) <=
                            static_cast<long long>(c.joint_max_tokens)
                        ? std::string("a smaller size or a shorter ") + lane + " both work: " +
                              std::to_string(fit_w) + "x" + std::to_string(fit_h) + " fits"
                        : std::string("no canvas fits this many ") + lane +
                              " rows, so only a shorter " + lane + " works";
                return std::unexpected(PreparedJobFailure{
                    PrepareRefusal::PromptTooLong,
                    std::string("qwen-image-2-1: the ") + lane +
                        " is too long for this canvas: it makes a joint sequence of " +
                        std::to_string(joint) + " tokens, and the family serves at most " +
                        std::to_string(c.joint_max_tokens) + " (" + advice + ")"});
            }
        }

        // The job's committed reservation, from the same arithmetic the admission runs: the largest
        // single allocation the lane will take, which the device step hands to the stage that writes
        // it. A job whose peak the yield cannot pay fails at its first allocation, not 17 minutes in.
        job.predicted_peak_bytes = qi::image_device_need(need_request(job)).predicted_peak;
        return job;
    } catch (const std::exception& error) {
        // A throw out of the arithmetic, the tokenizer or the artifact reader is the family's own answer
        // that it cannot size this job from what it was given: the Artifact refusal, whose words the
        // caller logs and never quotes to the client.
        return std::unexpected(PreparedJobFailure{
            PrepareRefusal::Artifact, std::string("qwen-image-2-1 prepare: ") + error.what()});
    } catch (...) {
        return std::unexpected(PreparedJobFailure{
            PrepareRefusal::Artifact, "qwen-image-2-1 prepare: unknown failure"});
    }
}

namespace {

// The vision tokens one reference contributes to the prompt: the processor's own grid, the plane's side
// over the patch size over the spatial merge. This is the count the tokenizer expands a single
// <|image_pad|> to, so the rendered prompt carries exactly this many pad rows per reference and the joint
// sequence the price reads is the one the tower will forward.
[[nodiscard]] std::uint64_t vision_tokens_of(const PreparedReference& reference,
                                             const std::uint32_t patch,
                                             const std::uint32_t merge) noexcept {
    return static_cast<std::uint64_t>(reference.vision.height_px / patch / merge) *
           (reference.vision.width_px / patch / merge);
}

// One render per (processor, prompt, pad counts): the canvas walk prepares the same prompt once per
// canvas it walks, and a render is a chat-template render plus a tokenization, which does not depend on
// the canvas at all. The renderer behind it is the shared one (one tokenizer and one compiled template
// per processor directory), so a cache hit costs a string compare.
[[nodiscard]] RenderedPrompt render_prompt(const std::string& processor_path, const std::string& prompt,
                                           const std::vector<std::uint64_t>& tokens_per_image) {
    static std::mutex cache_mutex;
    static std::unordered_map<std::string, RenderedPrompt> cache;

    std::string key = processor_path + "\n" + prompt + "\n";
    for (const std::uint64_t count : tokens_per_image) { key += std::to_string(count) + ","; }
    {
        const std::lock_guard lock(cache_mutex);
        if (auto found = cache.find(key); found != cache.end()) { return found->second; }
    }
    RenderedPrompt rendered =
        tokens_per_image.empty()
            ? make_tower_prompt_renderer(processor_path)(prompt)
            : make_tower_reference_prompt_renderer(processor_path)(prompt, tokens_per_image);
    const std::lock_guard lock(cache_mutex);
    if (cache.size() > 64U) { cache.clear(); } // a bounded memo, not a leak: a draw re-renders in ms
    cache.emplace(key, rendered);
    return rendered;
}

// Host only, exactly as the seam promises: the family's own rendering of the prompt, the artifact's
// declarations read by the model layer's own loaders, and the family's host half over both. The reference
// VAE encode and the tower forwards need the yielded VRAM, so they are the device step's work, not here;
// a device call from prepare would take the resident model down with it.
[[nodiscard]] std::expected<PreparedJob, PreparedJobFailure>
prepare_qwen_image_2_1(const PreparedJobRequest& request) noexcept {
    try {
        // The arms the client controls are refused before the artifact is opened: a refused request costs
        // the client nothing but a named answer.
        if (auto shape = validate_request_shape(request); !shape) {
            return std::unexpected(shape.error());
        }
        const FamilyConfig config = configured();
        if (config.artifact_path.empty()) {
            return std::unexpected(PreparedJobFailure{
                PrepareRefusal::Artifact, "qwen-image-2-1: no image artifact is configured"});
        }
        if (config.processor_path.empty()) {
            return std::unexpected(PreparedJobFailure{
                PrepareRefusal::Artifact,
                "qwen-image-2-1: no image text processor is configured, so the prompt cannot be rendered"});
        }
        const FamilyArtifactFacts facts = cached_artifact_facts(config.artifact_path);

        // The prompt, rendered the way this family renders it: the raw t2i template for a plain request,
        // the ti2i template with every pad expanded to its reference's vision rows when one conditions.
        // The row counts are what the price and the joint ceiling are measured on, and they are the
        // family's own answer -- the serving layer counts nothing.
        const std::uint32_t patch = facts.vision.patch == 0 ? 1U : facts.vision.patch;
        const std::uint32_t merge = facts.vision.merge == 0 ? 1U : facts.vision.merge;
        std::vector<std::uint64_t> tokens_per_image;
        tokens_per_image.reserve(request.referenced_planes().size());
        for (const PreparedReference& reference : request.referenced_planes()) {
            tokens_per_image.push_back(vision_tokens_of(reference, patch, merge));
        }
        PreparedJobRequest priced = request;
        priced.artifact_path   = config.artifact_path;
        priced.processor_path  = config.processor_path;
        priced.prompt_rows = static_cast<std::uint32_t>(
            render_prompt(config.processor_path, request.prompt, tokens_per_image).tokens());
        RenderedPrompt rendered;
        RenderedPrompt rendered_negative;
        priced.negative_prompt_rows = 0U;
        if (request.cfg_scale > 1.0) {
            priced.negative_prompt_rows = static_cast<std::uint32_t>(
                render_prompt(config.processor_path, request.negative_prompt, tokens_per_image).tokens());
        }
        auto job = prepare_qwen_image_2_1_from_facts(priced, facts);
        if (job.has_value()) {
            // The renders travel with the job: the device step forwards exactly the ids that were
            // counted, so the sequence the job was priced on and the one it runs are one render.
            job->prompt =
                render_prompt(config.processor_path, request.prompt, tokens_per_image);
            if (request.cfg_scale > 1.0) {
                job->negative_prompt =
                    render_prompt(config.processor_path, request.negative_prompt, tokens_per_image);
            }
            job->request = priced;
        }
        return job;
    } catch (const std::exception& error) {
        return std::unexpected(PreparedJobFailure{
            PrepareRefusal::Artifact, std::string("qwen-image-2-1 prepare: ") + error.what()});
    } catch (...) {
        return std::unexpected(PreparedJobFailure{
            PrepareRefusal::Artifact, "qwen-image-2-1 prepare: unknown failure"});
    }
}

// The VRAM the prepared job needs, from the artifact-owned topology it was bound on. Never a scaled
// area guess: the ledger sizes every sequence-shaped buffer by the longer joint sequence and carries
// the reference block ahead of the target.
[[nodiscard]] std::uint64_t need_qwen_image_2_1(const PreparedJob& job) noexcept {
    try {
        return qi::image_device_need(need_request(job)).total();
    } catch (...) {
        return 0; // 0 prices nothing: the caller refuses a job it cannot admit, never serves one
    }
}

// The device work of one artifact, bound once per path and reused for every later job: the streamed
// weights, the VAE and its denormalization constants, the schedule memo, and the tower the prompt rows
// come from. One instance per artifact path (the tower's own registry is keyed the same way), because a
// second reader of the same container is a second streaming of the same weights.
class FamilyExecutor {
public:
    FamilyExecutor(std::string artifact_path, std::shared_ptr<spdlog::logger> logger)
        : path_(std::move(artifact_path)), logger_(std::move(logger)) {}

    [[nodiscard]] std::function<void(const std::string&)> stage_logger() const {
        auto logger = logger_;
        if (logger == nullptr) { return {}; }
        return [logger](const std::string& line) { logger->info("{}", line); };
    }

    // The logger is the lane's, handed at init, and the executor is keyed by artifact path: a process
    // that built one before the lane had a logger to give it adopts the one it is given next.
    [[nodiscard]] std::shared_ptr<spdlog::logger> logger() const { return logger_; }
    void set_logger(std::shared_ptr<spdlog::logger> logger) { logger_ = std::move(logger); }

    [[nodiscard]] std::expected<FinishedPicture, FinishedJobFailure>
    run(const PreparedJob& job, cudaStream_t stream,
        const std::shared_ptr<ImageJobProgress>& progress) {
        std::lock_guard lock(mutex_);
        ensure_locked();

        qi::ImageJobInputs inputs;
        inputs.latents_mean   = job.latents_mean;
        inputs.latents_std    = job.latents_std;
        inputs.height_px      = job.height_px;
        inputs.width_px       = job.width_px;
        inputs.true_cfg_scale = job.true_cfg_scale;
        inputs.prompt_image_pad_mask          = job.prompt_image_pad_mask;
        inputs.negative_prompt_image_pad_mask = job.negative_prompt_image_pad_mask;

        // The conditioning. A caller that handed rows in gets exactly those rows; a served request has
        // none, and the tower forward -- the half that needs the yielded VRAM -- runs HERE, on the ids
        // the host step rendered and the price was measured on. Nothing re-renders the prompt: the
        // sequence the job was admitted on and the sequence that runs are the same ids.
        const bool conditioned = !job.request.referenced_planes().empty();
        if (job.prompt_embeds.empty() && !conditioned) {
            inputs.prompt_embeds = tower_(job.prompt);
        } else {
            inputs.prompt_embeds = job.prompt_embeds;
        }
        if (job.negative_prompt_embeds.empty() && !conditioned && !job.negative_prompt.ids.empty()) {
            inputs.negative_prompt_embeds = tower_(job.negative_prompt);
        } else {
            inputs.negative_prompt_embeds = job.negative_prompt_embeds;
        }

        const qi::ImageGeometry geom = qi::ImageGeometry::derive(job.height_px, job.width_px);

        // The starting noise and the schedule, verbatim when the caller supplied them (the fixed-latent
        // GPU regressions do, which is why the two routes are documented as separate contracts) and
        // otherwise produced here: this engine's own reproducible N(0,1) stream (noise.h) snapped to
        // BF16 the way every other activation here is, and the artifact's own resolution-dependent
        // schedule. The family seeds and schedules nothing twice: one site per byte, and the seed the
        // request named is the only noise the job draws.
        inputs.init_latent = job.init_latent;
        if (inputs.init_latent.empty()) {
            inputs.init_latent.resize(static_cast<std::size_t>(geom.tokens) * dit_.dims.image_in);
            std::vector<float> noise(inputs.init_latent.size());
            qi::fill_normal(job.request.seed, noise);
            inputs.init_latent = qi::bits_of(noise); // the model layer's one BF16 codec
        }
        if (job.timesteps.empty()) {
            const qi::Schedule& sched = schedule_cache_for(geom.height, geom.width, job.request.steps);
            inputs.timesteps = sched.timesteps;
            inputs.sigmas    = sched.sigmas;
        } else {
            inputs.timesteps = job.timesteps;
            inputs.sigmas    = job.sigmas;
        }

        // Every host-prepared plane becomes part of the constant reference block of the joint sequence,
        // encoded with the SAME VAE the job decodes with, in the order the client sent them -- which is
        // the order the ti2i template numbered them and the order build_joint_layout scatters them: three
        // lists that must agree, driven by the one loop in the shared helper.
        append_reference_blocks(*reader_, vae_, job.request.referenced_planes(), job.latents_mean,
                                job.latents_std, inputs, stream);

        // The edit route: the reference must ALSO reach the DiT as text rows that have seen the picture.
        // The vision tower and the conditioned forward are the halves that need the yielded VRAM, so they
        // run here -- inside the interlude, after the probe said the lane fits -- on the same artifact the
        // job opened. A plain text-tower forward over rows that never saw the picture is not merely wasted
        // work: it is the near pixel copy this route used to return.
        if (conditioned) {
            // One ViT pass per reference, their rows concatenated in request order. ConditionedVision
            // already describes the WHOLE picture set -- merger_rows is [total pad rows, hidden] and the
            // grids are in pad order -- so N references are N runs appended, which is what the reference
            // family hands the tower when it is given a list.
            infernix::image::ConditionedVision vision;
            bool first_reference = true;
            for (const PreparedReference& reference : job.request.referenced_planes()) {
                infernix::image::ConditionedVision one = vision_rows_(reference.vision);
                if (first_reference) {
                    // The first answer IS the aggregate. Assigning the levels and then appending them
                    // again leaves every deepstack level at twice the pad rows while merger_rows stays
                    // correct, and the text tower's coverage check is the only thing that catches it.
                    vision.merge          = one.merge;
                    vision.merger_rows    = std::move(one.merger_rows);
                    vision.deepstack_rows = std::move(one.deepstack_rows);
                    vision.grids          = std::move(one.grids);
                    first_reference = false;
                    continue;
                }
                if (vision.deepstack_rows.size() != one.deepstack_rows.size()) {
                    throw std::runtime_error(
                        "image job: the vision tower returned a different number of deepstack levels "
                        "for two references of the same artifact");
                }
                vision.merger_rows.insert(vision.merger_rows.end(), one.merger_rows.begin(),
                                          one.merger_rows.end());
                for (std::size_t level = 0; level < one.deepstack_rows.size(); ++level) {
                    vision.deepstack_rows[level].insert(vision.deepstack_rows[level].end(),
                                                        one.deepstack_rows[level].begin(),
                                                        one.deepstack_rows[level].end());
                }
                vision.grids.insert(vision.grids.end(), one.grids.begin(), one.grids.end());
            }
            const ConditionedPromptEmbeds embeds = conditioned_(job.prompt, vision);
            inputs.prompt_embeds         = embeds.prompt_embeds;
            inputs.prompt_image_pad_mask = embeds.image_pad_mask;
            if (!job.negative_prompt.ids.empty()) {
                // Same references, own text: the CFG joint differs only in the instruction rows, which is
                // what the reference family trains.
                const ConditionedPromptEmbeds negative = conditioned_(job.negative_prompt, vision);
                inputs.negative_prompt_embeds         = negative.prompt_embeds;
                inputs.negative_prompt_image_pad_mask = negative.image_pad_mask;
            }
        }

        ImageJobProgressAdapter view(progress.get());

        // The admitted number travels to the lane unchanged: the peak the client's admission paid for is
        // the buffer the job takes before its first step, and the pipeline prices nothing of its own.
        const qi::GeneratedImage out = qi::run_image_job(
            *reader_, dit_, vae_, inputs, job.predicted_peak_bytes, stream,
            progress ? &view : nullptr, stage_logger());

        // Four channels in, four channels out: the alpha is the VAE's own fourth decoded channel, and the
        // mapping is the shared one the serving route compiles too.
        return FinishedPicture{rgba_from_generated_channels(out.channels, out.width, out.height),
                               out.width, out.height};
    }

private:
    void ensure_locked() {
        if (reader_ != nullptr) { return; }
        if (path_.empty()) { throw std::runtime_error("image job: no image artifact is configured"); }
        reader_ = std::make_unique<artifact::Reader>(path_);
        binder_ = std::make_unique<artifact::Binder>(*reader_);
        dit_    = qi::bind_dit(*binder_);
        vae_    = qi::bind_image_vae(*binder_);
        // The topology the binding just read and verified is what says how long the denormalization
        // must be: read_vae_denorm refuses a pair whose length disagrees with the artifact's z_dim.
        denorm_ = qi::read_vae_denorm(*binder_, vae_.topology);
        if (denorm_.mean.size() != dit_.dims.image_in) {
            throw std::runtime_error(
                "image job: the artifact's VAE denormalization length differs from the DiT image_in");
        }
        (void)std::move(*binder_).finish();
        tower_        = make_tower_prompt_embeds_provider(path_);
        vision_rows_  = make_tower_vision_rows_provider(path_);
        conditioned_  = make_tower_conditioned_embeds_provider(path_);
    }

    // The resolution-dependent schedule is fixed per (height, width, steps); the certified production
    // scheduler is pure, so a memoized cache keeps repeated jobs identical and cheap. The constants are
    // the artifact's own (DiTWeights::scheduler, bound above), never a compiled default.
    const qi::Schedule& schedule_cache_for(std::uint32_t height_px, std::uint32_t width_px,
                                           std::uint32_t steps) {
        for (const auto& entry : schedules_) {
            if (entry.key_height == height_px && entry.key_width == width_px &&
                entry.key_steps == steps) {
                return entry.schedule;
            }
        }
        qi::ImageJob desc;
        desc.height = height_px;
        desc.width  = width_px;
        desc.steps  = steps;
        schedules_.push_back(
            ScheduleCache{height_px, width_px, steps, desc.schedule(dit_.scheduler)});
        return schedules_.back().schedule;
    }

    struct ScheduleCache {
        std::uint32_t key_height = 0;
        std::uint32_t key_width  = 0;
        std::uint32_t key_steps  = 0;
        qi::Schedule schedule;
    };

    std::string path_;
    std::shared_ptr<spdlog::logger> logger_;
    std::mutex mutex_;
    std::unique_ptr<artifact::Reader> reader_;
    std::unique_ptr<artifact::Binder> binder_;
    qi::DiTWeights dit_;
    qi::VaeWeights vae_;
    // The artifact's own per-channel latent denormalization, read at the binding that verified the
    // topology it is sized for. The job carries the pair it was priced with; this is the lane's reading
    // of the same artifact, and the two agreeing is what the length check below proves.
    qi::VaeDenorm denorm_;
    std::function<std::vector<std::uint16_t>(const RenderedPrompt&)> tower_;
    std::function<infernix::image::ConditionedVision(const ReferenceVisionPlane&)> vision_rows_;
    std::function<ConditionedPromptEmbeds(const RenderedPrompt&, const infernix::image::ConditionedVision&)>
        conditioned_;
    std::vector<ScheduleCache> schedules_;
};

// One bound executor per artifact path, shared by every job of that path. Weak entries so an artifact
// nobody draws with does not pin its mapping.
[[nodiscard]] std::shared_ptr<FamilyExecutor> shared_executor(const std::string& path,
                                                               const std::shared_ptr<spdlog::logger>& logger) {
    static std::mutex registry_mutex;
    static std::unordered_map<std::string, std::weak_ptr<FamilyExecutor>> registry;
    const std::lock_guard lock(registry_mutex);
    for (auto it = registry.begin(); it != registry.end();) {
        if (it->second.expired()) {
            it = registry.erase(it);
        } else {
            ++it;
        }
    }
    if (auto found = registry.find(path); found != registry.end()) {
        if (auto state = found->second.lock()) {
            if (state->logger() == nullptr) { state->set_logger(logger); }
            return state;
        }
    }
    auto state = std::make_shared<FamilyExecutor>(path, logger);
    registry.emplace(path, state);
    return state;
}

// The device work on the caller's image stream, inside the yielded VRAM. The adapter the seam promises:
// bind this artifact's weights, hand the pipeline the arrays the job was prepared with, call
// run_image_job once, map the decoded plane. No HTTP, no json, no job store, no second copy of the
// picture-producing path -- the reference encode, the progress mapping and the RGBA mapping are the
// helpers in infernix/image/job_helpers.h that the serving route compiles too.
//
// The answer is typed, and that is the contract the serving layer's codes rest on: the production route
// produced "a kernel refused the geometry" versus "the draw failed" versus "a weight could not be bound"
// from the C++ TYPE it threw, and the caller cannot catch a model layer's type across this seam. The
// taxonomy therefore travels as data, and the family's words travel with it: they are what the client
// reads and what the stored record keeps, exactly as the thrown what() was.
[[nodiscard]] std::expected<FinishedPicture, FinishedJobFailure>
execute_qwen_image_2_1(const PreparedJob& job, void* image_stream,
                       const std::shared_ptr<ImageJobProgress>& progress) noexcept {
    const FamilyConfig config = configured();
    if (config.artifact_path.empty()) {
        return std::unexpected(FinishedJobFailure{
            ExecuteFailure::Draw, "qwen-image-2-1: no image artifact is configured"});
    }
    const auto stream = static_cast<cudaStream_t>(image_stream);
    try {
        return shared_executor(config.artifact_path, config.logger)
            ->run(job, stream, progress);
    } catch (const artifact::ArtifactError& error) {
        // A weight could not be bound or streamed: the artifact lane, not the request.
        return std::unexpected(FinishedJobFailure{
            ExecuteFailure::ArtifactBind, std::string("qwen-image-2-1 execute: ") + error.what()});
    } catch (const std::invalid_argument& error) {
        // Only an Op's own shape/range check throws this (image_device_util.h makes every CUDA failure a
        // runtime_error), so it names a case the host admission should have refused and never did.
        return std::unexpected(FinishedJobFailure{
            ExecuteFailure::KernelRefused, std::string("qwen-image-2-1 execute: ") + error.what()});
    } catch (const std::exception& error) {
        return std::unexpected(FinishedJobFailure{
            ExecuteFailure::Draw, std::string("qwen-image-2-1 execute: ") + error.what()});
    } catch (...) {
        return std::unexpected(
            FinishedJobFailure{ExecuteFailure::Draw, "qwen-image-2-1 execute: unknown failure"});
    }
}

// The shipped family's advertised request limits, and the reason each number says what it says. The
// protocol keeps no copy of any of them: these fields are what src/serve/openai_images.h's parsers
// validate a request against, what /v1/capabilities publishes, what the chat tool this server injects
// quotes to the model, and what the service admits a job on -- one object, read by all four, so the
// client's document, the model's schema and the route's refusals cannot describe three families.
const FamilyConstants kQwenImage21Constants{
    // The canvas a request with no size, no ratio and no reference gets: the deployment's working
    // square, published as canvas.default_without_reference.
    /*default_width=*/768,
    /*default_height=*/768,
    /*default_steps=*/40,
    // Inclusive range for a requested image dimension (pixels). The floor is the snap grid itself: a
    // side shorter than one latent patch is not a picture the geometry can tile.
    /*minimum_dimension=*/32,
    /*maximum_dimension=*/2048,
    // Inclusive range for the denoise-step count (num_inference_steps == the number of DiT forwards).
    // The floor is 2, not 1: the resolution-dependent schedule (build_schedule) divides by (steps - 1)
    // and is defined only for two or more steps. The ceiling bounds one request's wall-clock/interlude
    // hold so a client cannot pin the shared LLM's VRAM for an unbounded run.
    /*minimum_steps=*/2,
    /*maximum_steps=*/100,
    // Inclusive range for the true-CFG guidance scale. 1.0 means off: one DiT forward per step, the
    // route certified before CFG existed. Above 1 each step also runs the negative prompt and the
    // velocity becomes neg + scale * (cond - neg), so the wall clock of a step roughly doubles. The
    // floor is the one line, read by the parser that requires the negative prompt above it and by the
    // service that runs the second forward above it.
    /*minimum_cfg_scale=*/1.0,
    /*maximum_cfg_scale=*/20.0,
    // How many references one request may carry. The family allows up to 10, and every one of them
    // conditions the same forward, so this is a route policy and not a model limit. What really bounds
    // it is measured per request, not here: each reference costs 4 * its vision tokens of joint sequence
    // (models/qwen_image/joint_layout.h joint_token_count, admitted against the ceiling below before any
    // VRAM is yielded) plus its latent tokens in the reservation (image_device_need.h: all_img ==
    // ref_tokens + target). Four 1024^2-area references reach roughly half the joint ceiling with room
    // left for the instruction and a CFG pass; a fifth, or any set that does not fit, is the admission's
    // refusal -- never a silent drop. The joint attention, the rope walk and the host template were built
    // for N from the start (build_joint_layout scatters the blocks in order, render_ti2i_template loops
    // image_count, expand_image_pads takes tokens_per_image); it was the serve plumbing that held one of
    // each.
    /*maximum_references=*/4,
    // The area an aspect-only request is filled to. This is a DEPLOYMENT policy, not a request semantic:
    // 768^2 is the canvas the interlude yield on this card affords (1024^2 OOM'd it), and it keeps the
    // joint sequence roughly token-neutral however the canvas is rotated -- `ratio_follow` turns a
    // landscape into a portrait, it does not make it bigger. Raising it is P14, which also has to raise
    // the joint-attention token ceiling and add VAE tiling; it is not a constant change on its own.
    /*canvas_target_area=*/768.0 * 768.0,
    // The latent geometry the checkpoint's own vae/config.json declares: z_dim 64 and
    // scale_factor_spatial 16, the same pair read_vae_topology adopts from a live artifact and
    // check_vae_topology verifies against every bound decoder weight. The serving layer snaps a side to
    // spatial_downscale * the DiT's 2x2 latent packing (serve::image_latent_grid_px), which for this
    // family is the 32-px grid models/qwen_image/image_device_need.h restates as kReferenceSnapGridPx.
    /*latent_channels=*/64,
    /*spatial_downscale=*/kSpatialDownscale,
    // The one attention sequence the DiT serves: the text rows, the reference pads and the canvas tokens
    // together. Published as canvas.joint_sequence.ceiling_tokens, quoted into the chat tool's schema,
    // and refused over by the admission -- one number, so a client that sized itself to the document is
    // sized to the op.
    /*joint_max_tokens=*/static_cast<std::uint32_t>(infernix::ops::kImageJointMaxTokens),
    // The vision encoder's patch side and the widest reference plane it will be handed, taken from the
    // SAME derivation the image ledger bills the lane from (image_device_need.h's kVisionPatchSidePx and
    // the kVisionWorstReferencePatches it derives from the target area and the snap grid) -- not restated
    // here. The serving layer needs them because it decodes and snaps the reference plane and must refuse
    // one whose patches the lane was never priced for; it reads them off this contract, which is the only
    // way a serving file can name them without naming a model.
    /*vision_patch_px=*/static_cast<std::uint32_t>(qi::kVisionPatchSidePx),
    /*maximum_reference_patches=*/static_cast<std::uint32_t>(qi::kVisionWorstReferencePatches),
    // The enhancer this family's prompt_enhance parameter names: a SEPARATE shipped checkpoint, run by
    // the sidecar serve's --image-prompt-enhancer-url points at. One string, so the refusal, the
    // capability block and the docs cannot disagree about what is missing. A family that ships no
    // rewriter leaves this empty, and the route then refuses a request that asked for one.
    /*prompt_enhancer_model=*/"Qwen/Qwen-Image-2.1-PE-I2I",
};

} // namespace

const ImageFamily& qwen_image_2_1_family() {
    static const ImageFamily family{
        /*name=*/"qwen-image-2-1",
        /*constants=*/kQwenImage21Constants,
        /*prepare=*/&prepare_qwen_image_2_1,
        /*need=*/&need_qwen_image_2_1,
        /*execute=*/&execute_qwen_image_2_1,
    };
    return family;
}

// The plain-data half of the same one switch, for the C++20 serving layer that publishes and enforces
// these limits (see infernix/image/family.h): the contract of the family the operator named, reached
// through image_family_for, so there is no second route to a family and no contract that was not
// chosen. A family is never selected on a caller's behalf here.
const FamilyConstants& family_constants_for(ImageFamilyKind kind) noexcept {
    return image_family_for(kind).constants;
}

// The lane's ONE family construction, and the only place the two operator paths enter the family. It
// asks the artifact every question a job will ask it -- the DiT, the VAE and its denormalization, the
// prompt tower, the vision lane, the resident inventory -- and it renders one probe prompt with the
// processor it was given, so a container that does not open, a component that is missing, a stored shape
// that disagrees with its declared topology, and a processor directory without a tokenizer are all
// answers THIS call gets, before a request exists. The lane turns a failure here into a startup failure,
// which is what makes a broken artifact a startup error rather than a 503 a running server discovers.
std::expected<ImageFamily, std::string>
init_family(ImageFamilyKind kind, const FamilyInitOptions& options) {
    if (kind != ImageFamilyKind::QwenImage2_1) {
        return std::unexpected("init_family: the family kind is not one this build ships");
    }
    if (options.artifact_path.empty()) {
        return std::unexpected("qwen-image-2-1: no image artifact was configured for this family");
    }
    try {
        (void)read_artifact_facts_once(options.artifact_path); // the artifact's own readiness test
    } catch (const std::exception& error) {
        return std::unexpected(std::string("qwen-image-2-1: the image artifact ") +
                               options.artifact_path + " cannot be used: " + error.what());
    }
    if (options.processor_path.empty()) {
        return std::unexpected(
            "qwen-image-2-1: no image text processor was configured, so this family cannot render a prompt");
    }
    std::error_code path_error;
    for (const char* file : {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}) {
        const std::filesystem::path probe =
            std::filesystem::path(options.processor_path) / file;
        if (!std::filesystem::is_regular_file(probe, path_error)) {
            return std::unexpected("qwen-image-2-1: the image text processor at " +
                                   options.processor_path + " has no readable " + file);
        }
    }
    try {
        (void)make_tower_prompt_renderer(options.processor_path)("readiness");
    } catch (const std::exception& error) {
        return std::unexpected("qwen-image-2-1: the image text processor at " + options.processor_path +
                               " cannot render a prompt: " + error.what());
    }

    const std::lock_guard lock(g_config_mutex);
    g_config = FamilyConfig{options.artifact_path, options.processor_path, options.logger};
    return image_family_for(kind);
}

} // namespace infernix::image

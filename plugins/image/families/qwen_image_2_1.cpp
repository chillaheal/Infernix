// The Qwen-Image-2.1 family: the numbers the protocol advertises, and the three steps a job runs through.
// The constants are copied from the values the route shipped with (src/serve/openai_images.h) and from what
// the checkpoint's own VAE config declares (z_dim, scale_factor_spatial); the steps call the model layer's
// own functions, so the geometry a job is priced on and the geometry it runs on are one reading of one
// artifact. The family owns no picture-producing code: the reference encode, the progress mapping and the
// RGBA mapping are the shared inline helpers in infernix/image/job_helpers.h, which the serving route
// compiles too, and the seed's latents, the schedule and the conditioned tower's pad masks are handed in by
// the serving layer, which owns the tower and the media. What is here is the family's own judgement: what a
// request may ask for, what the canvas snaps to, what each lane's joint sequence costs, and the price.

#include "families/qwen_image_2_1.h"

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "infernix/image/family.h"
#include "infernix/image/job_helpers.h"
#include "infernix/ops/image_joint_limits.h"
#include "models/qwen_image/image_device_need.h"
#include "models/qwen_image/image_job.h"
#include "models/qwen_image/image_pipeline.h"
#include "models/qwen_image/image_weights.h"
#include "models/qwen_image/joint_layout.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infernix::image {
namespace {

namespace qi = infernix::models::qwen_image;

// The artifact's host-side answers, read the way the serving layer reads them: one Reader/Binder per
// question, Binder::finish() at the end of each, and the resident inventory computed AFTER the plan
// was built and discarded. No weight is materialized by asking, and nothing here is a constant: an
// artifact that declares a different decoder is bound, verified and priced at its own geometry, and
// bind_image_vae refuses one whose stored weights disagree with it.
[[nodiscard]] FamilyArtifactFacts read_artifact_facts(const std::string& artifact_path) {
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
    }
    {
        artifact::Reader reader(artifact_path);
        artifact::Binder binder(reader);
        const qi::VisionDims v = qi::bind_image_vision(binder).dims;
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

[[nodiscard]] std::uint32_t rows_of(const std::vector<std::uint16_t>& embeds, std::uint32_t hidden) {
    if (hidden == 0) { return 0; }
    return static_cast<std::uint32_t>(embeds.size() / hidden);
}

// The request's own terms, the ones a client controls and the family refuses before it opens anything:
// the canvas, the schedule length, the guidance, the reference count, and true CFG's negative prompt. The
// prepare step runs these over the request alone so a refused request is refused without touching the
// artifact, and the facts step runs them again over the record it prices.
[[nodiscard]] std::expected<void, std::string>
validate_request_shape(const PreparedJobRequest& request) noexcept {
    const FamilyConstants& c = qwen_image_2_1_family().constants;
    if (request.width < c.minimum_dimension || request.width > c.maximum_dimension ||
        request.height < c.minimum_dimension || request.height > c.maximum_dimension) {
        return std::unexpected("qwen-image-2-1: the canvas is outside the family's dimension range " +
                               std::to_string(c.minimum_dimension) + ".." +
                               std::to_string(c.maximum_dimension) + " pixels");
    }
    if (request.steps < c.minimum_steps || request.steps > c.maximum_steps) {
        return std::unexpected("qwen-image-2-1: the step count is outside the family's step range " +
                               std::to_string(c.minimum_steps) + ".." + std::to_string(c.maximum_steps));
    }
    if (request.cfg_scale < c.minimum_cfg_scale || request.cfg_scale > c.maximum_cfg_scale) {
        return std::unexpected("qwen-image-2-1: the guidance scale is outside the family's range " +
                               std::to_string(c.minimum_cfg_scale) + ".." +
                               std::to_string(c.maximum_cfg_scale));
    }
    if (request.references.size() > c.maximum_references) {
        return std::unexpected(
            "qwen-image-2-1: the request carries more references than the family allows (" +
            std::to_string(c.maximum_references) + " at most)");
    }
    if (request.cfg_scale > 1.0 && request.negative_prompt.empty()) {
        return std::unexpected(
            "qwen-image-2-1: true CFG requires a negative prompt to guide away from");
    }
    return {};
}

} // namespace

// The family's host half over one artifact's declared facts. Every refusal names itself and the number it
// refused against, every array the serving layer handed in travels to the job verbatim, and the peak is the
// ledger's own arithmetic over the facts it was given -- never a scaled area guess. This is the whole of
// prepare that runs without a card: the prepare step is this over the artifact's reading of the record.
[[nodiscard]] std::expected<PreparedJob, std::string>
prepare_qwen_image_2_1_from_facts(const PreparedJobRequest& request,
                                  const FamilyArtifactFacts& facts) noexcept {
    try {
        const FamilyConstants& c = qwen_image_2_1_family().constants;
        if (auto shape = validate_request_shape(request); !shape) {
            return std::unexpected(shape.error());
        }
        if (facts.dit.hidden == 0 || facts.dit.image_in == 0) {
            return std::unexpected(
                "qwen-image-2-1: the artifact declared no DiT shape, so nothing can be priced");
        }

        PreparedJob job;
        job.request = request;
        job.dit      = facts.dit;
        job.vision   = facts.vision;
        job.vae      = facts.vae;
        job.resident = facts.resident;
        job.latents_mean = facts.latents_mean;
        job.latents_std  = facts.latents_std;

        // The canvas the lane will really draw: the request snapped to the VAE's multiple of 32.
        const qi::ImageGeometry geom = qi::ImageGeometry::derive(request.height, request.width);
        job.height_px = geom.height;
        job.width_px  = geom.width;

        // The arrays the serving layer produced -- the rendered rows, the conditioned tower's picture
        // masks, the seed's latents and the artifact's schedule -- forwarded unchanged. The family reseeds
        // and reschedules nothing: the route's seed-to-latents conversion and its schedule cache are the
        // one source of these bytes, and run_image_job validates the sizes it is handed.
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
        for (const PreparedReference& reference : request.references) {
            const std::uint32_t h = reference.vision.height_px;
            const std::uint32_t w = reference.vision.width_px;
            vision_tokens += static_cast<std::uint64_t>(h / patch / merge) * (w / patch / merge);
            const std::uint32_t planes = (w / patch) * (h / patch);
            job.reference_patches = std::max(job.reference_patches, planes);
        }
        job.reference_lanes = static_cast<std::uint32_t>(request.references.size());
        job.vision_tokens   = static_cast<std::uint32_t>(vision_tokens);
        job.ref_tokens      = static_cast<std::uint32_t>(vision_tokens * merge * merge);
        job.text_tokens     = rows_of(job.prompt_embeds, facts.dit.hidden);
        job.negative_tokens = rows_of(job.negative_prompt_embeds, facts.dit.hidden);

        // The joint sequence's LENGTH is a host fact once the rows are known, so it is refused here -- the
        // same arithmetic the attention Op's ceiling is checked against (models/qwen_image/joint_layout.h),
        // per lane, because the CFG negative pass is its own joint sequence over the SAME references. A
        // request over the ceiling is the client's own to hear about, with the number, before any VRAM is
        // yielded; the family's ceiling is the constant the protocol advertises.
        const std::pair<const char*, std::uint32_t> lanes[] = {
            {"prompt", job.text_tokens}, {"negative prompt", job.negative_tokens}};
        for (const auto& [lane, rows] : lanes) {
            if (rows == 0) { continue; }
            const long long joint = qi::joint_token_count(static_cast<long long>(rows),
                                                          static_cast<long long>(job.vision_tokens),
                                                          static_cast<long long>(geom.tokens));
            if (joint > static_cast<long long>(c.joint_max_tokens)) {
                return std::unexpected(
                    std::string("qwen-image-2-1: the ") + lane +
                    " is too long for this canvas: it makes a joint sequence of " +
                    std::to_string(joint) + " tokens, and the family serves at most " +
                    std::to_string(c.joint_max_tokens) +
                    " (a smaller size or a shorter " + lane + " both work)");
            }
        }

        // The job's committed reservation, from the same arithmetic the admission runs: the largest
        // single allocation the lane will take, which the device step hands to the stage that writes
        // it. A job whose peak the yield cannot pay fails at its first allocation, not 17 minutes in.
        job.predicted_peak_bytes = qi::image_device_need(need_request(job)).predicted_peak;
        return job;
    } catch (const std::exception& error) {
        return std::unexpected(std::string("qwen-image-2-1 prepare: ") + error.what());
    } catch (...) {
        return std::unexpected("qwen-image-2-1 prepare: unknown failure");
    }
}

namespace {

// Host only, exactly as the seam promises: the artifact's declarations read by the model layer's own
// loaders, and the family's host half over them. The reference VAE encode and the conditioned tower need
// the yielded VRAM, so they are the device step's work, not here; a device call from prepare would take
// the resident model down with it.
[[nodiscard]] std::expected<PreparedJob, std::string>
prepare_qwen_image_2_1(const PreparedJobRequest& request) noexcept {
    try {
        // The arms the client controls are refused before the artifact is opened: a refused request costs
        // the client nothing but a named answer.
        if (auto shape = validate_request_shape(request); !shape) {
            return std::unexpected(shape.error());
        }
        if (request.artifact_path.empty()) {
            return std::unexpected("qwen-image-2-1: no image artifact is configured");
        }
        return prepare_qwen_image_2_1_from_facts(request, read_artifact_facts(request.artifact_path));
    } catch (const std::exception& error) {
        return std::unexpected(std::string("qwen-image-2-1 prepare: ") + error.what());
    } catch (...) {
        return std::unexpected("qwen-image-2-1 prepare: unknown failure");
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

// The device work on the caller's image stream, inside the yielded VRAM. The thin adapter the seam
// promises: bind this artifact's weights, hand the pipeline the arrays the job was prepared with, call
// run_image_job once, map the decoded plane. No HTTP, no json, no job store, no second copy of the
// picture-producing path -- the reference encode, the progress mapping and the RGBA mapping are the
// helpers in infernix/image/job_helpers.h that the serving route calls too.
[[nodiscard]] std::expected<FinishedPicture, std::string>
execute_qwen_image_2_1(const PreparedJob& job, void* image_stream,
                       const std::shared_ptr<ImageJobProgress>& progress) noexcept {
    try {
        if (job.request.artifact_path.empty()) {
            return std::unexpected("qwen-image-2-1: no image artifact is configured");
        }
        const auto stream = static_cast<cudaStream_t>(image_stream);

        artifact::Reader reader(job.request.artifact_path);
        artifact::Binder binder(reader);
        const qi::DiTWeights dit = qi::bind_dit(binder);
        const qi::VaeWeights vae = qi::bind_image_vae(binder);
        (void)std::move(binder).finish();

        qi::ImageJobInputs inputs;
        inputs.prompt_embeds                = job.prompt_embeds;
        inputs.negative_prompt_embeds       = job.negative_prompt_embeds;
        inputs.prompt_image_pad_mask        = job.prompt_image_pad_mask;
        inputs.negative_prompt_image_pad_mask = job.negative_prompt_image_pad_mask;
        inputs.init_latent                  = job.init_latent;
        inputs.timesteps                    = job.timesteps;
        inputs.sigmas                       = job.sigmas;
        inputs.latents_mean                 = job.latents_mean;
        inputs.latents_std                  = job.latents_std;
        inputs.height_px                    = job.height_px;
        inputs.width_px                     = job.width_px;
        inputs.true_cfg_scale               = job.true_cfg_scale;

        // Every host-prepared plane becomes part of the constant reference block of the joint sequence,
        // encoded with the SAME VAE the job decodes with, in the order the client sent them.
        append_reference_blocks(reader, vae, job.request.references, job.latents_mean,
                                job.latents_std, inputs, stream);

        ImageJobProgressAdapter view(progress.get());

        // The admitted number travels to the lane unchanged: the peak the client's admission paid for
        // is the buffer the job takes before its first step, and the pipeline prices nothing of its own.
        const qi::GeneratedImage out = qi::run_image_job(
            reader, dit, vae, inputs, job.predicted_peak_bytes, stream,
            progress ? &view : nullptr);

        return FinishedPicture{rgba_from_generated_channels(out.channels, out.width, out.height),
                               out.width, out.height};
    } catch (const std::exception& error) {
        return std::unexpected(std::string("qwen-image-2-1 execute: ") + error.what());
    } catch (...) {
        return std::unexpected("qwen-image-2-1 execute: unknown failure");
    }
}

// The family's pixels-per-latent-row, named so that the guard under it and the contract over it are one
// reading of it: this is the checkpoint's own vae/config.json scale_factor_spatial, the same value
// read_vae_topology adopts from a live artifact and check_vae_topology verifies against every bound
// decoder weight.
constexpr std::uint32_t kSpatialDownscale = 16u;
// The DiT's 2x2 latent packing -- the same factor the serving layer names kDiTLatentPatchMerge, whose own
// header's static_assert(image_latent_grid_px(16U) == 32U) is what ties that factor to the artifact's
// packing. Spelled here as the guard's divisor only: the grid's ONE definition stays the serving layer's.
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

} // namespace infernix::image

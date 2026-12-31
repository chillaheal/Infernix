// IMAGE_FAMILY_SELECTION_TEST: PASS
// The public contract of the picture-family switch: the name the operator gives is the family that
// runs, a name this build cannot run is refused, and the numbers /v1/capabilities advertises are the
// shipped ones. Nothing here reaches into the family's private files: the suite speaks only the public
// header, which is the point of the seam.
#include "infernix/image/family.h"
#include <iostream>
#include <memory>
#include <string>

namespace {
int failures = 0;
void check(bool ok, const std::string& what) {
    std::cout << (ok ? "ok: " : "FAIL: ") << what << '\n' << std::flush;
    if (!ok) { ++failures; }
}
} // namespace

int main() {
    using namespace infernix::image;
    check(parse_image_family("qwen-image-2-1") == ImageFamilyKind::QwenImage2_1,
          "the family the operator names is the family that runs");
    check(!parse_image_family("minimax-h3-image").has_value(),
          "a family this build cannot run is refused, not approximated");
    check(!parse_image_family("").has_value(), "an empty name is not a family");

    const auto& family = image_family_for(ImageFamilyKind::QwenImage2_1);
    check(family.name == "qwen-image-2-1", "the family names itself");
    // The shipped numbers, from today's openai_images.h - the external contract must not move.
    check(family.constants.default_width == 768 && family.constants.default_height == 768,
          "the default canvas is unchanged");
    check(family.constants.minimum_dimension == 32 && family.constants.maximum_dimension == 2048,
          "the advertised dimension range is unchanged");
    check(family.constants.minimum_steps == 2 && family.constants.maximum_steps == 100,
          "the advertised step range is unchanged");
    check(family.constants.maximum_references == 4, "the advertised reference limit is unchanged");
    check(family.constants.canvas_target_area == 768.0 * 768.0, "the aspect canvas area is unchanged");
    check(family.constants.joint_max_tokens == 20480, "the joint ceiling is the shared constant");
    check(family.prepare != nullptr && family.need != nullptr && family.execute != nullptr,
          "all three family steps are present");

    // ---- the family's host half over facts a test writes ----
    // No artifact and no card: the record below is what the artifact loaders return, and the family's own
    // answers (the named refusals, the joint-sequence ceiling, the verbatim forwarding of the arrays the
    // serving layer hands in) are all computable from it. The serving route answers the same refusals with
    // HTTP codes; the family answers them for itself, which is what makes Task 3 a delete.
    FamilyArtifactFacts facts;
    facts.dit.layers        = 2;
    facts.dit.heads         = 2;
    facts.dit.head_dim      = 64;
    facts.dit.hidden        = 128;
    facts.dit.intermediate  = 256;
    facts.dit.image_in      = 64;
    facts.dit.image_out     = 64;
    facts.dit.context_in    = 128;
    facts.dit.eps           = 1.0e-6F;
    facts.vision.hidden     = 128;
    facts.vision.intermediate = 256;
    facts.vision.head_dim   = 64;
    facts.vision.patch      = 2;
    facts.vision.temporal   = 2;
    facts.vision.merge      = 2;
    facts.vision.out_hidden = 128;
    facts.vae.latent_channels   = 64;
    facts.vae.spatial_downscale = 16;
    facts.vae.final_channels    = 128;
    facts.vae.denorm_elements   = 64;
    facts.resident.dit_top_level_bytes = 4096;
    facts.resident.block_slot_bytes    = 8192;
    facts.resident.vae_decoder_bytes   = 2048;
    facts.resident.vae_encoder_bytes   = 1024;
    facts.resident.text_tower_bytes    = 512;
    facts.latents_mean.assign(64, 0.0F);
    facts.latents_std.assign(64, 1.0F);
    // What the job will ask the chat model's expert tier to lend it: the bytes the DiT block host
    // cache page-locks for the draw. The real lane fills this from the artifact through
    // host_block_cache_bytes; here it is a number the record owns, so the test can watch it travel.
    facts.host_pin_bytes = 6658ULL << 20;

    // A request the family accepts: the canvas, the schedule length, the rendered rows, the seed's
    // latents, the schedule and the two pad masks -- all of them produced by the serving layer.
    const auto valid_request = [&facts]() {
        PreparedJobRequest request;
        request.prompt          = "a fox";
        request.negative_prompt = "";
        request.width           = 768;
        request.height          = 768;
        request.steps           = 40;
        request.cfg_scale       = 1.0;
        request.seed            = 7;
        request.prompt_embeds.assign(3ULL * facts.dit.hidden, 0x3f80);   // 3 rows
        request.prompt_rows = 3U;   // the count of the rows above: the family prices the sequence on
                                    // THIS number, which is the caller's own statement of what it rendered
        request.init_latent.assign(2304ULL * facts.dit.image_in, 0x0000); // (48x48) target tokens
        request.timesteps.assign(40, 1.0F);
        request.sigmas.assign(41, 1.0F);
        request.prompt_image_pad_mask.assign(3, 0);
        request.artifact_path   = "image.infernix";
        return request;
    };

    // The family's own words for a request it refuses; "<accepted>" when it refuses nothing, so a check
    // that looks for a phrase fails loudly on an arm that was dropped.
    const auto refused_with = [&](const PreparedJobRequest& request) {
        const auto outcome = prepare_qwen_image_2_1_from_facts(request, facts);
        if (outcome.has_value()) { return std::string("<accepted>"); }
        return outcome.error().message;
    };

    {
        PreparedJobRequest request = valid_request();
        request.width = 31;
        check(refused_with(request).find("dimension") != std::string::npos,
              "a canvas below the family's minimum dimension is refused by name");
    }
    {
        PreparedJobRequest request = valid_request();
        request.height = 2080;
        check(refused_with(request).find("dimension") != std::string::npos,
              "a canvas above the family's maximum dimension is refused by name");
    }
    {
        PreparedJobRequest request = valid_request();
        request.steps = 1;
        check(refused_with(request).find("step") != std::string::npos,
              "one denoise step is refused by name");
    }
    {
        PreparedJobRequest request = valid_request();
        request.steps = 101;
        check(refused_with(request).find("step") != std::string::npos,
              "a step count above the family's maximum is refused by name");
    }
    {
        PreparedJobRequest request = valid_request();
        request.references = std::make_shared<const std::vector<PreparedReference>>(
            std::vector<PreparedReference>(5));
        check(refused_with(request).find("reference") != std::string::npos,
              "a fifth reference is refused by name");
    }
    {
        PreparedJobRequest request = valid_request();
        request.cfg_scale = 4.0;
        request.negative_prompt = "";
        check(refused_with(request).find("negative prompt") != std::string::npos,
              "true CFG with an empty negative prompt is refused by name");
    }
    {
        // 20000 prompt rows over the 2304-token canvas is a joint sequence of 22304 against the
        // family's ceiling of 20480: the refusal names the ceiling, so the caller shrinks the right
        // thing instead of guessing.
        PreparedJobRequest request = valid_request();
        request.prompt_embeds.assign(20000ULL * facts.dit.hidden, 0x3f80);
        request.prompt_rows = 20000U;   // 20000 rows over a 2304-token canvas: the number the price reads
        request.prompt_image_pad_mask.assign(20000, 0);
        request.init_latent.assign(2304ULL * facts.dit.image_in, 0x0000);
        const std::string message = refused_with(request);
        check(message.find("joint") != std::string::npos &&
                  message.find("20480") != std::string::npos,
              "a prompt whose joint sequence passes the ceiling is refused by name and number");
    }
    {
        // The negative lane is its own joint sequence over the SAME references, so it is admitted on
        // its own count: a short prompt with a long negative prompt is refused too.
        PreparedJobRequest request = valid_request();
        request.negative_prompt = "no";
        request.cfg_scale = 2.0;
        request.negative_prompt_embeds.assign(20000ULL * facts.dit.hidden, 0x3f80);
        request.negative_prompt_rows = 20000U;   // the negative lane is its own joint sequence, and its
                                                 // count is the number the price reads
        request.negative_prompt_image_pad_mask.assign(20000, 0);
        const std::string message = refused_with(request);
        check(message.find("joint") != std::string::npos &&
                  message.find("20480") != std::string::npos,
              "a negative prompt whose joint sequence passes the ceiling is refused by name");
    }
    {
        // The seam's forwarding: the pad masks the conditioned tower produced, and the seed's latents
        // and the artifact's schedule, travel to the job verbatim. execute hands these same arrays to
        // run_image_job, so an edit request's joint layout is built from what the serving layer sent --
        // with any reference present the pipeline refuses a job whose mask is missing its rows.
        PreparedJobRequest request = valid_request();
        request.negative_prompt = "blurry";
        request.cfg_scale = 2.0;
        request.negative_prompt_embeds.assign(2ULL * facts.dit.hidden, 0x3f80);
        request.negative_prompt_rows = 2U;   // the count of those two rows, as the caller rendered them
        request.prompt_image_pad_mask = {0, 1, 1};
        request.negative_prompt_image_pad_mask = {1, 0};
        const auto outcome = prepare_qwen_image_2_1_from_facts(request, facts);
        check(outcome.has_value(), "a request the family accepts is prepared");
        if (outcome.has_value()) {
            check(outcome->prompt_image_pad_mask == request.prompt_image_pad_mask,
                  "prepare forwards the prompt's image pad mask to the job execute hands the pipeline");
            check(outcome->negative_prompt_image_pad_mask == request.negative_prompt_image_pad_mask,
                  "prepare forwards the negative prompt's image pad mask to the job");
            check(outcome->init_latent == request.init_latent,
                  "prepare forwards the seed's starting latents verbatim");
            check(outcome->timesteps == request.timesteps && outcome->sigmas == request.sigmas,
                  "prepare forwards the artifact's schedule verbatim");
            check(outcome->text_tokens == 3 && outcome->negative_tokens == 2,
                  "prepare counts each lane's rows off the embeds it was handed");
            check(outcome->predicted_peak_bytes > 0,
                  "prepare prices the job from the artifact's own resident inventory");
            // The page-lock need travels with the job, unchanged: the serving layer asks the Engine
            // to lend exactly this much, and the lane's own account (image_device_util.h's
            // HostCacheAccounting) is measured against it. A prepare that loses the number leaves
            // the picture drawing on a pageable cache, which is the 205-second loop.
            check(outcome->host_pin_bytes == facts.host_pin_bytes,
                  "prepare carries the block cache's page-lock need from the facts to the job");
        }
    }
    {
        // A family that cannot price its cache asks for nothing: the loan must be 0, not a guess.
        PreparedJobRequest request = valid_request();
        FamilyArtifactFacts unpriced = facts;
        unpriced.host_pin_bytes = 0;
        const auto outcome = prepare_qwen_image_2_1_from_facts(request, unpriced);
        check(outcome.has_value() && outcome->host_pin_bytes == 0,
              "an artifact whose cache the family cannot price lends nothing");
    }
    {
        // The step the service calls is this host half over the artifact's own reading: an accepted
        // request with no artifact configured is refused by name, so the family never draws with a
        // record nobody gave it.
        PreparedJobRequest request = valid_request();
        request.artifact_path = "";
        const auto outcome = family.prepare(request);
        check(!outcome.has_value() &&
                  outcome.error().message.find("no image artifact") != std::string::npos,
              "the prepare step refuses to draw without the artifact the operator configured");
    }
    std::cout << (failures == 0 ? "IMAGE_FAMILY_SELECTION_TEST: PASS"
                                : "IMAGE_FAMILY_SELECTION_TEST: FAIL") << '\n';
    return failures == 0 ? 0 : 1;
}

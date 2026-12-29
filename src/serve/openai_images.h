#pragma once

// OpenAI Images wire objects: POST /v1/images/generations request parsing and the
// image-response object builder. Serve-internal: this module translates the external
// OpenAI contract only; it does not acquire media or own model/device state.

#include "serve/request.h"
#include "serve/request_json.h"

#include "infernix/image/family.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::serve {

// How the finished picture is delivered. `url` points at this server's own artifact route
// (GET /v1/images/<id>), which serves the picture written to the on-disk `images` collection.
enum class ImageResponseFormat : std::uint8_t {
    Base64,
    Url,
};

// `prompt_enhance` as the wire sends it: absent or false is Off, true is On, and the string "auto"
// hands the decision to the server (image_generation_service.cpp wants_prompt_enhancement). Off and
// On are the only two states this parameter ever had; Auto is additive, so no client that works
// today sends it and none can be broken by it.
enum class PromptEnhanceMode : std::uint8_t {
    Off,
    On,
    Auto,
};

// Parsed, validated subset of the OpenAI image-generation request. Protocol-only
// fields we cannot honor are rejected during parse, never silently dropped.
struct OpenAIImagesRequest {
    std::string model;                 // presence/type validated here; value membership is route-side
    std::string prompt;                // non-empty, <= kMaximumImagePromptBytes
    std::uint32_t width  = 768;        // the canvas: from `size`, or from the aspect below, or this
    std::uint32_t height = 768;        // default (which is also the text-to-image canvas)
    // How the canvas was asked for. Exactly one of these three may be present; the reference's own
    // aspect is the fourth, implicit answer (an edit with no size follows its reference, as the
    // reference pipeline does). `size` wins its own path and sets size_requested.
    bool size_requested = false;
    std::optional<std::string> wh_ratio;      // "W:H"; the canvas keeps it at the family's working area
    std::optional<std::string> ratio_follow;  // "<imageI>"; the canvas keeps that reference's aspect
    std::uint32_t steps  = 40;         // internal default; no OpenAI counterpart
    double true_cfg_scale = 1.0;       // product extension; > 1 steers with a second DiT forward
    std::string negative_prompt;       // required non-empty when true_cfg_scale > 1
    std::optional<std::uint64_t> seed; // product extension; absent => engine-chosen
    std::string user;                  // opaque client tag; never echoed back
    // #75 product extension: the base64 reference images (PNG/JPEG), in the order the client sent
    // them. Each accepts the plain string or a data: URI prefix; the JSON field takes one string or an
    // array of up to the family's reference cap (the family's list form). Empty means plain
    // text-to-image. The LAST entry is what the canvas follows when no size is named -- the reference
    // pipeline derives the geometry from image[-1] (image-edit/refs/q21_pipeline_qwenimage21.py:630-636).
    std::vector<std::string> images;
    // Ask the server to rewrite the instruction with the family's prompt enhancer before drawing.
    // That enhancer is a SEPARATE shipped model, not a template: Qwen/Qwen-Image-2.1-PE-I2I is a
    // fine-tuned Qwen3.5-VL 9B that reads the instruction AND the source images and answers
    // {rewritten_prompt, wh_ratio, ratio_follow} (image-edit/refs/q21_prompt_rewrite_README.md:1-12,
    // q21_system_prompt_edit.txt:175-183). The vision-language tower inside the image artifact is a
    // different checkpoint, never trained against that system prompt, so it cannot stand in for it.
    // serve's --image-prompt-enhancer-url points the route at the sidecar that runs it; without that
    // flag, or with the sidecar not answering, asking is the 503 image_prompt_enhancer_unavailable
    // that says so -- never a drawing made from words the client believed had been rewritten. When it
    // does run, the rewrite replaces `prompt`, and its answer may decide the canvas ONLY where the
    // client left the canvas free: a request that named size, wh_ratio or ratio_follow keeps the
    // client's geometry, because the enhancer's job is the instruction. The key is whitelisted rather
    // than left unknown so a client is never told "unsupported key" about a parameter that exists
    // upstream. See capabilities image_edit.instruction for what to send without it.
    //
    // "auto" is that parameter's third value, for a client that does not want to decide per request.
    // It differs from true in one way that matters to a client that knows nothing about this server:
    // when no rewriter is running, or the card cannot be had for one, true is the documented 503 -- a
    // client that asked for a rewrite must never be handed a picture drawn from words it believed had
    // been rewritten -- while auto has already delegated that judgement and is served the client's own
    // words instead. What it runs on is wants_prompt_enhancement, not a guess about the prose.
    PromptEnhanceMode prompt_enhance = PromptEnhanceMode::Off;
    ImageResponseFormat response_format = ImageResponseFormat::Base64;
};

// Path prefix of the route that serves a finished picture: GET <prefix><artifact id>.
inline constexpr std::string_view kImageArtifactRoutePrefix = "/v1/images/";

// What the images protocol owns, and what it does not. The constants kept here are the WIRE's own: the
// byte budgets one request may carry and the aspect span the wire accepts, neither of which a picture
// family has a say in. Every request limit the route ADVERTISES -- the dimension range, the step range,
// the CFG range, the reference cap, the working area, the latent grid, the joint-sequence ceiling and
// the prompt enhancer's name -- is a field of the selected family's infernix::image::FamilyConstants
// and is read from the contract the caller hands in. The protocol keeps no number of its own to
// VALIDATE against: /v1/capabilities publishes the family's fields, the parsers enforce them, and the
// two cannot drift because they read the same object. That is the whole of this module's share of the
// image surface -- the request parsers, the canvas decision, the reference plane and the capability
// blocks, and the chat tool's schema, which substitutes every family number its prose advertises out of
// the same struct (plugins/image/serve/chat_image_tool.cpp -- the grid, the ranges, the defaults, the
// ceiling and the cap, so the tool the model reads and the parser that answers it state one contract).
// One neighbour is outside that, and keeps literals by right: the geometry the artifact
// answers (the ViT's patch side, the reference pipeline's own target area, the VAE's latent depth),
// which is artifact-owned and stays where the artifact is read.
inline constexpr std::size_t kMaximumImageInputBytes = 16ULL * 1024 * 1024;

// Upper bound on prompt length accepted at the images boundary (bytes). This is a WIRE bound -- what one
// request may carry -- and deliberately not the model's bound: the model's limit is the joint sequence
// (the family's own count of text rows, reference pads and canvas tokens, admitted against the contract's
// joint_max_tokens field), which depends on the canvas and the reference and is therefore admitted
// per request after the prompt is rendered. The two used to be the same 4096, which refused a
// text-rendering prompt the model would have served fine: Qwen-Image-2.1's own prompt enhancer writes
// an instruction of thousands of characters, and 4096 bytes is a few hundred CJK characters. Nothing on
// this route truncates a prompt -- over the byte bound is a 400, under it is the whole text.
inline constexpr std::size_t kMaximumImagePromptBytes = 16ULL * 1024;

// Inclusive range for an aspect ratio (width / height) a client may name. The reference geometry
// already stops at about this aspect, and past it the snap leaves a side below the family's minimum
// dimension (which is what the canvas clamps to).
inline constexpr double kMinimumImageAspectRatio = 1.0 / 64.0;
inline constexpr double kMaximumImageAspectRatio = 64.0;

// A `ratio_follow` tag names one reference by the same <imageN> the engine renders in the ti2i
// template (image_text_tower.cpp kTi2iImageBlock), so the wire and the template agree. N is 1-based
// and must name a reference the request actually carries: following a picture nobody sent is the
// client's error, never a fallback to "whichever one we like". parse_image_reference_tag is the one
// parser of the form.
inline constexpr std::string_view kImageRatioFollowPrefix = "<image";

// The DiT's 2x2 latent packing, named. The DiT packs the VAE's latent plane 2x2 into one image token,
// so a pixel side must be a whole number of latent patches: the grid is the family's pixels-per-latent-
// row times this factor. For the shipped family 16 * 2 = 32, and that lattice is the one the family's
// own layers agree on: the job geometry states a 16x pixel-to-latent downscale with 2x2 latent packing,
// its mask counts the target as (Hl*Wl)/4 slots, its joint layout refuses a latent grid that is not "a
// whole number of 2x2 packed slots", and its device ledger restates the same number as the reference
// snap grid for the plane's patch grid. It is the DiT's topology, not an advertised
// request limit, which is why it is a name here and not a FamilyConstants field: the family declares
// the downscale it was trained with, and the packing follows from the artifact that family ships.
inline constexpr std::uint32_t kDiTLatentPatchMerge = 2u;

// The pixel grid a side is snapped to. ONE definition, read by the size gate, the canvas, the
// reference plane and the device reservation, which all have to land on the same lattice: a side the
// parser admits has to be a side the VAE and the vision tower can both tile.
[[nodiscard]] constexpr std::uint32_t image_latent_grid_px(std::uint32_t spatial_downscale) noexcept {
    return spatial_downscale * kDiTLatentPatchMerge;
}

static_assert(image_latent_grid_px(16U) == 32U,
              "the shipped family's 16x downscale on the DiT's 2x2 packing is the 32-px grid the route "
              "has always snapped to, the one the family's ledger bills the reference plane at and the "
              "one its vision lane's worst plane is derived over: if this fires, the packing factor "
              "stopped describing the artifact it is read from");

// A family's number in the shape a client reads it: 1.0 prints as "1", 1.5 as "1.5", 20.0 as "20".
// Every advertised SENTENCE that carries a family number -- a parser's refusal, a capability block's
// prose -- is written with this, so the document that tells a client the range and the message that
// refuses a value outside it are the same digits, and a double never reaches a client as "20.000000".
[[nodiscard]] inline std::string image_limit_text(double value) {
    std::ostringstream out;
    out << value;
    return std::move(out).str();
}

// The reference pipeline's calculate_dimensions rounding: the nearest multiple of the family's pixel
// grid, with Python round()'s banker's rounding on an exact .5 so boundary geometries match the oracle.
// ONE implementation, used for the reference plane and for the canvas: two roundings that can drift is
// exactly the class of bug this geometry has.
//
// The grid is the family's latent geometry, not a protocol number: `spatial_downscale` is the contract's
// pixels-per-latent-row field (the artifact's VAE scale_factor_spatial, which the family declares) and
// the grid is that times the DiT's 2x2 latent packing -- 16 * 2 = 32 for the shipped family, which is
// the grid the family's own ledger restates as its reference snap grid and the plane's patch grid
// divides into exactly. A family whose VAE downscales by 8 snaps to
// 16, and the protocol has no opinion about which.
[[nodiscard]] int snap_to_latent(double pixels, std::uint32_t spatial_downscale);

// "W:H" -> width/height. Throws HTTP 400 image_ratio_invalid for a malformed pair, a zero side, or an
// aspect outside [kMinimumImageAspectRatio, kMaximumImageAspectRatio].
[[nodiscard]] double parse_image_aspect_ratio(std::string_view wh_ratio);

// "<imageN>" -> the 0-based index into the request's references. False for any other shape (a bare
// "image1", a zero index, a number past what was sent, trailing text): the caller turns that into a
// 400 rather than guessing which picture the client meant.
[[nodiscard]] bool parse_image_reference_tag(std::string_view tag, std::size_t reference_count,
                                             std::size_t& index);

// Decide the canvas. `size` (size_requested) is honored exactly and nothing else is consulted.
// Otherwise the aspect comes from `wh_ratio`, from the reference named by `ratio_follow` (whose
// decoded size is `reference_width`/`reference_height`), or from the reference when an edit names
// none -- then that aspect is filled to the contract's working area (`canvas_target_area`) and both
// sides snapped to the contract's grid, and the result is clamped into the contract's dimension range.
// A request with no reference and no aspect keeps the request's own default canvas.
// `reference_width`/`reference_height` may be 0 for text-to-image. Throws HTTP 400 image_size_conflict
// if more than one of the three keys was given, before any of them is applied.
void resolve_canvas_geometry(const OpenAIImagesRequest& request, std::uint32_t reference_width,
                             std::uint32_t reference_height, std::uint32_t& width,
                             std::uint32_t& height,
                             const infernix::image::FamilyConstants& constants);

// The public id of the image resource this process serves: the image artifact's file stem, which is
// the name of the model actually loaded. Empty when no image artifact is configured. It is the id
// listed in /v1/models next to the chat model and the value a client sends as `model` here.
[[nodiscard]] std::string image_model_id_from_artifact(std::string_view artifact_path);

// True for the id shape the artifact route serves: img-<created>-<sequence>. The stored job id is
// the only legal way to name a picture, so a caller can never steer this route at a path.
[[nodiscard]] bool is_image_artifact_id(std::string_view id) noexcept;

// Parse and validate the JSON body of POST /v1/images/generations. Throws ApiException
// (HTTP 400) for every violation of the accepted subset. `constants` is the selected family's
// advertised contract: every limit the accepted subset carries (the dimension range and grid, the step
// range, the CFG range and its floor, the reference cap) is a field of it, so the parser validates a
// request against the family this process serves and the document that advertises those limits to the
// client cannot say something this function does not enforce.
OpenAIImagesRequest parse_openai_images_request(const RequestJson& body,
                                                const infernix::image::FamilyConstants& constants);

// The edit route's parser: the generations parser, plus the one thing that makes this route an
// edit -- a reference is required. Falling through to text-to-image instead would answer a client
// that mis-attached its picture with an unrelated drawing, which is a worse failure than a
// refusal. Code: 400 image_reference_required.
OpenAIImagesRequest parse_openai_images_edit_request(
    const RequestJson& body, const infernix::image::FamilyConstants& constants);

// POST /v1/images/edits also arrives as the multipart/form-data an OpenAI SDK posts: a file part
// named image plus text fields. This is the httplib-free view of that form (text parts and file
// parts, each in the order the client sent them), and edit_body_from_multipart turns it into
// EXACTLY the JSON document parse_openai_images_request validates -- one validation for both wire
// shapes, because a rule that lives on only one of them is a bug waiting to be filed.
struct MultipartEditParts {
    std::vector<std::pair<std::string, std::string>> fields;  // text parts: name, value
    std::vector<std::pair<std::string, std::string>> files;   // file parts: name, bytes
};

// Build that document. n, seed and steps become numbers when their text is all digits, true_cfg_scale
// when it is a number, and the text "true"/"false" in prompt_enhance becomes the JSON boolean the parser
// takes -- all so a bad value gets the ordinary range or type error from the parser rather than a
// translation that invents a rule of its own; a text part named image is taken as the base64 reference
// (some clients send it that
// way). A file part named image is base64-encoded here. More than the contract's
// `maximum_references` references is 400 image_count_invalid (the same cap the parser enforces on the
// JSON form, measured against the same contract, so the two wire shapes cannot refuse differently); a
// mask part is 400 image_mask_not_supported (this
// pipeline has no mask input, and quietly ignoring one would draw an unmasked picture); any other
// file part name is 400 image_unsupported_file_field naming it. Absent reference is NOT an error
// here -- that is parse_openai_images_edit_request's call, with its own code.
[[nodiscard]] RequestJson edit_body_from_multipart(
    const MultipartEditParts& parts, const infernix::image::FamilyConstants& constants);

// Build the synchronous image-generation response object:
// { "created": <epoch>, "data": [ { "b64_json": <b64> [, "revised_prompt": <str>] }, ... ] }
RequestJson make_openai_image_response(std::int64_t created,
                                       const std::vector<std::string>& b64_images,
                                       const std::optional<std::string>& revised_prompt = {});

// The same object for response_format:"url": { "created", "data": [ { "url": <absolute> } ] }.
// `artifact_urls` are the absolute URLs of the pictures this server already wrote to disk.
RequestJson make_openai_image_url_response(std::int64_t created,
                                           const std::vector<std::string>& artifact_urls);

} // namespace infernix::serve

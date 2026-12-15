#include "image/serve/chat_image_tool.h"

#include "infernix/ops/image_joint_limits.h"
#include "product/media_acquire/source.h"
#include "serve/image_generation_service.h"

#include <charconv>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infernix::serve {
namespace {

// The tool schema the model sees. Everything but `prompt` is optional and validated by the images
// route's own parser, so a wrong `size` or `steps` comes back as a tool error the model can correct.
constexpr std::string_view kChatImageToolSchema = R"JSON({
  "type": "object",
  "properties": {
    "prompt": {"type": "string", "description": "What to draw: subject, style, lighting, composition."},
    "size": {"type": "string", "description": "WIDTHxHEIGHT, each a multiple of %LATENT_GRID% in [%DIM_MIN%,%DIM_MAX%]. Default %DEFAULT_CANVAS%. The picture and the words share ONE attention sequence of at most %JOINT_CEILING% tokens: the canvas costs %TOKEN_CELL% of them, every attached reference costs triple its vision tokens, and your words cost their rows. So %DIM_MAX%x%DIM_MAX% only fits a text-to-picture draw with almost no words; with a reference attached it does not fit at all, and 1792x1792 is the largest edit measured to draw on this machine. An ask over the ceiling is refused before anything is drawn and the refusal names the largest canvas that fits this prompt -- ask that one. Give at most one of size, wh_ratio and ratio_follow."},
    "wh_ratio": {"type": "string", "description": "Aspect ratio \"W:H\" such as \"16:9\" or \"9:16\", drawn at the engine's working area instead of a fixed size. Give at most one of size, wh_ratio and ratio_follow."},
    "ratio_follow": {"type": "string", "description": "\"<image1>\" to draw on the reference picture's own aspect ratio. This is what an edit of a photo should usually do -- a portrait reference should not come back square. Give at most one of size, wh_ratio and ratio_follow; with a reference and none of the three, the canvas follows the reference."},
    "steps": {"type": "integer", "description": "Denoise steps, %STEPS_MIN% to %STEPS_MAX%. Default %STEPS_DEFAULT%."},
    "negative_prompt": {"type": "string", "description": "What must not appear. Only used when true_cfg_scale is above 1."},
    "true_cfg_scale": {"type": "number", "description": "Guidance %CFG_MIN% to %CFG_MAX%; %CFG_MIN% (default) runs one forward per step."},
    "seed": {"type": "integer", "description": "Repeatable draw."},
    "prompt_enhance": {"type": "string", "description": "Ask this server to rewrite `prompt` with its image prompt enhancer before drawing. \"auto\" rewrites when the call carries a reference and the prompt does not already address it as <imageN>; \"true\" always rewrites and fails with image_prompt_enhancer_unavailable when no rewriter is running; \"false\" never rewrites. Absent means false. A short, ordinary-language instruction is what the enhancer expects -- a prompt you wrote out in full does not need it. The rewrite runs a second model before the draw, so the request takes longer. The booleans true and false are accepted for the same switch."},
    "image": {"type": "string", "description": "Draw from an existing picture instead of from nothing. Three forms only: a job id this server drew (\"img-...\"), the URL of a picture this server drew (\".../v1/images/img-...\"), or \"attachment:N\" for the Nth picture attached to this chat request, counted from zero. Not base64, and not a picture from another machine. To condition on several pictures at once, pass a JSON LIST of those same forms (up to %MAX_REFERENCES%): the instruction then addresses them as <image1>, <image2>, ... in the order given, so a swap names one as the canvas and one as the material source."}
  },
  "required": ["prompt"]
})JSON";

// Every family number the schema above advertises, written into the text from the selected family's
// contract. The model reads each one and the route's parser enforces it, so each is a field of the one
// contract /v1/capabilities publishes and is read from that object: the schema can then never advertise
// a grid the size gate snaps to a different way, a step range or guidance span a refusal refuses outside
// of, a canvas default that is not the one a request with no size gets, a sequence an op would refuse, a
// picture count the parser would refuse -- or any of a family this process does not serve. The one figure
// that stays written out is the largest edit ever measured to draw on this machine: it is a measurement
// of a finished run, not a limit anything enforces, and no contract field states it.
constexpr std::string_view kJointCeilingPlaceholder = "%JOINT_CEILING%";
constexpr std::string_view kMaximumReferencesPlaceholder = "%MAX_REFERENCES%";
constexpr std::string_view kLatentGridPlaceholder = "%LATENT_GRID%";
constexpr std::string_view kDimensionMinimumPlaceholder = "%DIM_MIN%";
constexpr std::string_view kDimensionMaximumPlaceholder = "%DIM_MAX%";
constexpr std::string_view kDefaultCanvasPlaceholder = "%DEFAULT_CANVAS%";
constexpr std::string_view kTokenCellPlaceholder = "%TOKEN_CELL%";
constexpr std::string_view kStepsMinimumPlaceholder = "%STEPS_MIN%";
constexpr std::string_view kStepsMaximumPlaceholder = "%STEPS_MAX%";
constexpr std::string_view kStepsDefaultPlaceholder = "%STEPS_DEFAULT%";
constexpr std::string_view kCfgMinimumPlaceholder = "%CFG_MIN%";
constexpr std::string_view kCfgMaximumPlaceholder = "%CFG_MAX%";

void write_family_number(std::string& schema, std::string_view placeholder,
                         const std::string& number) {
    for (std::size_t at = schema.find(placeholder); at != std::string::npos;
         at = schema.find(placeholder, at + number.size())) {
        schema.replace(at, placeholder.size(), number);
    }
}

[[nodiscard]] std::string chat_image_tool_schema(
    const infernix::image::FamilyConstants& constants) {
    // The two spellings the contract's numbers take on the wire: a latent grid, from the one definition
    // the size gate, the canvas, the reference plane and the device reservation all snap by, and a family
    // double in the shape a client reads it -- so the schema and the refusal that names the same limit
    // print the same digits.
    const std::string downscale = std::to_string(constants.spatial_downscale);
    std::string schema{kChatImageToolSchema};
    write_family_number(schema, kJointCeilingPlaceholder, std::to_string(constants.joint_max_tokens));
    write_family_number(schema, kMaximumReferencesPlaceholder,
                        std::to_string(constants.maximum_references));
    write_family_number(schema, kLatentGridPlaceholder,
                        std::to_string(image_latent_grid_px(constants.spatial_downscale)));
    write_family_number(schema, kDimensionMinimumPlaceholder,
                        std::to_string(constants.minimum_dimension));
    write_family_number(schema, kDimensionMaximumPlaceholder,
                        std::to_string(constants.maximum_dimension));
    write_family_number(schema, kDefaultCanvasPlaceholder,
                        std::to_string(constants.default_width) + "x" +
                            std::to_string(constants.default_height));
    write_family_number(schema, kTokenCellPlaceholder,
                        "(W/" + downscale + ")x(H/" + downscale + ")");
    write_family_number(schema, kStepsMinimumPlaceholder, std::to_string(constants.minimum_steps));
    write_family_number(schema, kStepsMaximumPlaceholder, std::to_string(constants.maximum_steps));
    write_family_number(schema, kStepsDefaultPlaceholder, std::to_string(constants.default_steps));
    write_family_number(schema, kCfgMinimumPlaceholder, image_limit_text(constants.minimum_cfg_scale));
    write_family_number(schema, kCfgMaximumPlaceholder, image_limit_text(constants.maximum_cfg_scale));
    return schema;
}

[[nodiscard]] std::string json_error_result(std::string_view code, std::string_view message) {
    return RequestJson{{"error", code}, {"message", message}}.dump();
}

// The base64 length above which the decoded payload cannot fit `kMaximumImageInputBytes`. The same
// expression the images route itself uses, so the chat tool and the route refuse the same payloads.
[[nodiscard]] constexpr std::size_t kMaximumChatImageReferenceBase64 =
    (kMaximumImageInputBytes / 3) * 4 + 4;

// Everything a refused `image` argument has to say: the reason the model gave, and the forms it may
// give instead. The forms are in the text because the model is the one that has to retry -- an error
// that only says "invalid" tells it nothing it can act on.
[[nodiscard]] std::invalid_argument rejected_image_argument(std::string_view argument,
                                                            std::string_view reason) {
    return std::invalid_argument(
        std::string("the image argument \"") + std::string(argument) + "\" is not usable: " +
        std::string(reason) +
        ". Pass one of: the job id of a picture this server drew (\"img-...\"), the URL of a picture "
        "this server drew (\".../v1/images/img-...\"), or \"attachment:N\" for the Nth picture "
        "attached to this chat request, counted from zero. Base64 and pictures from another machine "
        "are not accepted here.");
}

// The base64 payload of one attached picture, in the shape the images route takes. The protocols put
// the media in the request as `source`; a data URI is already the route's own accepted shape and is
// passed through rather than decoded and re-encoded, which would only add a copy of a 16 MiB buffer.
[[nodiscard]] std::string attached_image_payload(
    const infernix::product::media_acquire::Source& source) {
    using SourceKind = infernix::product::media_acquire::SourceKind;
    switch (source.kind) {
    case SourceKind::Data:
        if (source.value.size() > kMaximumChatImageReferenceBase64) {
            throw rejected_image_argument("attachment",
                                          "the attached picture is larger than the " +
                                              std::to_string(kMaximumImageInputBytes / (1024 * 1024)) +
                                              " MiB a reference may be");
        }
        return source.value;
    case SourceKind::Bytes:
        if (source.bytes.size() > kMaximumImageInputBytes) {
            throw rejected_image_argument("attachment",
                                          "the attached picture is larger than the " +
                                              std::to_string(kMaximumImageInputBytes / (1024 * 1024)) +
                                              " MiB a reference may be");
        }
        return base64_encode_bytes(source.bytes);
    case SourceKind::Url:
        // An attachment that is a URL to another machine is refused like any other foreign picture:
        // nothing in the chat tool fetches media, which is why the protocols' own acquisition is the
        // only way media gets here at all.
        throw rejected_image_argument("attachment",
                                      "that attachment names a URL on another machine rather than "
                                      "picture bytes this request carries");
    case SourceKind::Path:
        break;
    }
    throw rejected_image_argument("attachment",
                                  "that attachment names a file on this server's disk, which the "
                                  "chat tool does not read");
}

// Resolves the model's `image` argument into the images route's own reference payload. This is the
// chat layer's job and not the route's: only here are the chat request's attachments and this
// process's URL prefix both in reach, and the route's contract stays the one base64 shape it has
// always had. Accepted forms, in the order the design names them:
//   1. a job id this server handed out (`img-<created>-<sequence>`), read back from its file;
//   2. a URL of this server's own artifact route -- absolute as this server gives it, or in its
//      path form -- which is the same picture, named the way a client saw it;
//   3. `attachment:N`, the Nth picture the user attached to this request.
// Everything else is refused here with the forms named, including base64: a model cannot type a
// picture, so base64 in this argument is always a hallucination, and sending it to the route would
// trade a clear rejection for an undecodable-image error.
[[nodiscard]] std::string resolve_chat_image_reference(const std::string& argument,
                                                      const GenerationRequest& request,
                                                      std::string_view artifact_url_base) {
    if (argument.empty()) {
        throw rejected_image_argument(argument, "it is empty");
    }

    if (argument.starts_with("attachment:")) {
        constexpr std::string_view kPrefix = "attachment:";
        const std::string_view digits = std::string_view(argument).substr(kPrefix.size());
        std::size_t index = 0;
        const std::from_chars_result parsed =
            std::from_chars(digits.data(), digits.data() + digits.size(), index);
        if (digits.empty() || parsed.ec != std::errc{} ||
            parsed.ptr != digits.data() + digits.size()) {
            throw rejected_image_argument(argument,
                                          "the part after \"attachment:\" must be a plain number");
        }
        std::size_t seen = 0;
        for (const ChatTurn& turn : request.messages) {
            for (const ContentPart& part : turn.content) {
                if (part.kind != ContentKind::Image) { continue; }
                if (seen++ != index) { continue; }
                return attached_image_payload(part.source);
            }
        }
        throw rejected_image_argument(argument,
                                      "this request carries only " + std::to_string(seen) +
                                          " attached picture(s), so there is no number " +
                                          std::to_string(index));
    }

    // The picture this server drew, named either by its id or by the URL it came back with.
    std::string_view id = argument;
    if (argument.starts_with("http://") || argument.starts_with("https://")) {
        if (artifact_url_base.empty() || argument.rfind(artifact_url_base, 0) != 0) {
            throw rejected_image_argument(argument,
                                          "it is a URL on a machine other than this server, and "
                                          "nothing here fetches media");
        }
        id = std::string_view(argument).substr(artifact_url_base.size());
    } else if (const std::size_t route = argument.rfind(kImageArtifactRoutePrefix);
               route != std::string::npos) {
        id = std::string_view(argument).substr(route + kImageArtifactRoutePrefix.size());
    }
    if (!is_image_artifact_id(id)) {
        throw rejected_image_argument(argument,
                                      "it is neither a job id this server handed out nor one of the "
                                      "other accepted forms");
    }
    std::vector<std::uint8_t> png = load_generated_image(id);
    if (png.empty()) {
        throw rejected_image_argument(argument,
                                      "no picture with that id is on this server's disk: it was "
                                      "never drawn here, or its retention has run out");
    }
    return base64_encode_bytes(png);
}

// What the model asked for, read off its own arguments BEFORE the reference names below are replaced
// by picture bytes. The order is the whole point: the same object carries base64 a moment later, and an
// attempt that leaked a picture would put the user's photo into a response body and a log line.
void fill_attempt_from_arguments(ChatImageAttempt& attempt, const RequestJson& body) {
    attempt.canvas_set = true;
    if (const auto field = body.find("size"); field != body.end() && field->is_string()) {
        attempt.size = field->get<std::string>();
    }
    if (const auto field = body.find("steps"); field != body.end() && field->is_number_unsigned()) {
        attempt.steps = field->get<std::uint32_t>();
    }
    if (const auto field = body.find("seed"); field != body.end() && field->is_number_unsigned()) {
        attempt.has_seed = true;
        attempt.seed     = field->get<std::uint64_t>();
    }
    if (const auto field = body.find("image"); field != body.end()) {
        if (field->is_string()) {
            attempt.image_count = field->get_ref<const std::string&>().empty() ? 0U : 1U;
        } else if (field->is_array()) {
            attempt.image_count = field->size();
        }
    }
    if (const auto field = body.find("prompt_enhance"); field != body.end()) {
        if (field->is_boolean()) { attempt.prompt_enhance = field->get<bool>() ? "true" : "off"; }
        else if (field->is_string()) { attempt.prompt_enhance = field->get<std::string>(); }
    }
}

// The canvas the route's parser settled on, once its defaults are in: what actually ran, which is what
// a client comparing two attempts needs. `images` is counted, never copied.
void fill_attempt_from_request(ChatImageAttempt& attempt, const OpenAIImagesRequest& image_request) {
    attempt.canvas_set     = true;
    attempt.size           = std::to_string(image_request.width) + "x" + std::to_string(image_request.height);
    attempt.steps          = image_request.steps;
    attempt.has_seed       = image_request.seed.has_value();
    attempt.seed           = image_request.seed.value_or(0);
    attempt.image_count    = image_request.images.size();
    attempt.prompt_enhance = prompt_enhance_word(image_request.prompt_enhance);
}

} // namespace

const char* prompt_enhance_word(PromptEnhanceMode mode) noexcept {
    switch (mode) {
        case PromptEnhanceMode::On:   return "true";
        case PromptEnhanceMode::Auto: return "auto";
        case PromptEnhanceMode::Off:  break;
    }
    return "off";
}

const char* image_outcome_word(int http_status) noexcept {
    // A 500 is the only status that says the machine itself broke. Everything else the image routes
    // answer with is the admission gate saying no to THIS ask -- which the caller can act on by
    // changing the ask -- so it is a refusal, at every reader, including the operator's. See the
    // declaration in chat_image_tool.h for why the two witnesses must not disagree.
    return http_status == 500 ? "failed" : "refused";
}

ToolDefinition make_chat_image_tool_definition(
    const infernix::image::FamilyConstants& constants) {
    return ToolDefinition{
        .name        = std::string(kChatImageToolName),
        .description = "Generate a new picture from a text prompt using this server's image model. "
                       "Call it when the user asks for an image, illustration, photo, poster or "
                       "diagram, and call it again for a second, different picture. Set `image` to "
                       "redraw an existing picture -- one this server drew earlier, or one the user "
                       "attached to this request -- with the prompt as the change to make. The result "
                       "is the URL of the finished PNG; put that URL in your reply.",
        .input_schema_json = chat_image_tool_schema(constants),
        // An internal definition has no client request path to name in an error.
        .schema_param = "infernix.image_tool.input_schema",
    };
}

void append_chat_image_tool(GenerationRequest& request, bool image_pipeline_configured,
                            const infernix::image::FamilyConstants& constants) {
    if (!image_pipeline_configured) { return; }
    // Only a free tool choice may gain a tool: a disabled, pinned or forced selection is the client's
    // own decision about which tools exist, and a client that named this tool owns that name.
    if (request.tool_choice.mode != ToolChoiceMode::Auto || request.tool_choice.allowed_names) {
        return;
    }
    for (const ToolDefinition& tool : request.tools) {
        if (tool.name == kChatImageToolName) { return; }
    }
    request.tools.push_back(make_chat_image_tool_definition(constants));
}

bool outcome_is_chat_image_tool_round(const GenerationOutcome& outcome) noexcept {
    if (outcome.tool_calls.empty()) { return false; }
    for (const infernix::GeneratedToolCall& call : outcome.tool_calls) {
        if (call.name != kChatImageToolName) { return false; }
    }
    return true;
}

RequestJson chat_image_attempts_json(const std::vector<ChatImageAttempt>& attempts) {
    // One entry per picture this request asked for, even several calls inside one round. `request` is
    // what was asked and `error` or `result` what came of it, kept apart so a client can print the
    // first and the second without guessing which half a flat record was holding.
    RequestJson out = RequestJson::array();
    for (const ChatImageAttempt& attempt : attempts) {
        RequestJson item = {{"round", attempt.round}, {"outcome", attempt.outcome}};
        if (!attempt.tool_call_id.empty()) { item["tool_call_id"] = attempt.tool_call_id; }
        if (attempt.canvas_set) {
            // What the call actually said, and nothing else: a 0 here would read as "it asked for zero
            // steps" when it means the call never named a number and the server's default took over.
            RequestJson asked = RequestJson::object();
            if (!attempt.size.empty()) { asked["size"] = attempt.size; }
            if (attempt.steps != 0)    { asked["steps"] = attempt.steps; }
            asked["image_count"] = attempt.image_count;
            if (attempt.has_seed) { asked["seed"] = attempt.seed; }
            if (!attempt.prompt_enhance.empty()) { asked["prompt_enhance"] = attempt.prompt_enhance; }
            item["request"] = std::move(asked);
        }
        if (attempt.outcome == "succeeded") {
            RequestJson result = RequestJson::object();
            if (!attempt.id.empty())  { result["id"]  = attempt.id; }
            if (!attempt.url.empty()) { result["url"] = attempt.url; }
            if (!attempt.enhancer_outcome.empty()) {
                result["prompt_enhance_outcome"] = attempt.enhancer_outcome;
            }
            // Only there when the card could not hold what the call asked for: the size the picture came
            // out at, beside the `request` block's own size above.
            if (!attempt.drawn_size.empty()) { result["size"] = attempt.drawn_size; }
            item["result"] = std::move(result);
        } else {
            RequestJson error = RequestJson::object();
            if (!attempt.code.empty())    { error["code"]    = attempt.code; }
            if (!attempt.message.empty()) { error["message"] = attempt.message; }
            if (attempt.http_status != 0) { error["http_status"] = attempt.http_status; }
            item["error"] = std::move(error);
        }
        out.push_back(std::move(item));
    }
    return out;
}

RequestJson chat_image_attempts_for_response(const GenerationOutcome& outcome) {
    if (!outcome.image_tool_attempts_json) { return RequestJson(); }
    RequestJson parsed = RequestJson::parse(*outcome.image_tool_attempts_json, nullptr, false);
    if (parsed.is_discarded()) { return RequestJson(); }
    return parsed;
}

ChatImageToolRound run_chat_image_tool_round(GenerationRequest& request,
                                            const GenerationOutcome& outcome,
                                            std::string_view image_model_id,
                                            const infernix::image::FamilyConstants& constants,
                                            std::string_view artifact_url_base, std::int64_t now,
                                            std::size_t already_generated,
                                            const ChatImageGenerator& generate) {
    ChatImageToolRound round;
    (void)now; // the generator stamps `created`; the round itself needs no clock

    ChatTurn assistant;
    assistant.role = ChatRole::Assistant;
    if (!outcome.text.empty()) {
        assistant.content.push_back(
            ContentPart{.kind = ContentKind::Text, .text = outcome.text});
    }

    std::vector<ChatTurn> results;
    results.reserve(outcome.tool_calls.size());
    for (std::size_t index = 0; index < outcome.tool_calls.size(); ++index) {
        const infernix::GeneratedToolCall& call = outcome.tool_calls[index];
        // Server-internal: these ids correlate the two turns inside this request and never reach a
        // client, so they are unique here rather than in any protocol's id space.
        const std::string call_id = "infernix_img_" + std::to_string(already_generated + index);
        assistant.tool_calls.push_back(ToolCall{
            .id             = call_id,
            .name           = std::string(kChatImageToolName),
            .arguments_json = call.arguments_json,
        });

        std::string result;
        bool is_error = false;
        // The client's view of this one call, filled on every path below and pushed once. It starts
        // empty rather than at "error" so a path cannot report a code it never got.
        ChatImageAttempt attempt;
        if (already_generated + round.executed >= kMaximumChatImageGenerations) {
            is_error = true;
            ++round.rejected;
            result = json_error_result(
                "image_generation_limit_reached",
                "one chat request may generate at most " + std::to_string(kMaximumChatImageGenerations) +
                    " pictures");
            attempt.outcome    = "refused";
            attempt.code       = "image_generation_limit_reached";
            attempt.http_status = 429;
            attempt.message    = "one chat request may generate at most " +
                                 std::to_string(kMaximumChatImageGenerations) + " pictures";
            attempt.tool_call_id = call_id;
        } else {
            try {
                RequestJson body = RequestJson::parse(call.arguments_json);
                if (!body.is_object()) { throw std::runtime_error("arguments are not an object"); }
                // Read the ask while it is still names and numbers: the reference resolution below
                // writes base64 into this same object, and nothing after that point is safe to echo.
                fill_attempt_from_arguments(attempt, body);
                // Whatever the model asked for is validated by the images contract itself; only the
                // delivery fields are the server's, because the answer carries a URL.
                body["model"]             = image_model_id;
                body["n"]                 = 1;
                body["response_format"]   = "url";
                // `image` is the one argument the model cannot give the route directly: it names
                // pictures, the route wants their bytes. Resolved here, before the route's parser, so a
                // name that means nothing comes back naming the forms that do. The route takes one
                // reference or up to the contract's maximum_references of them (openai_images.cpp, read
                // from the family this process serves), and the chat
                // argument carries the same two shapes: one name, or a list of them each resolved on its
                // own -- without the list form an instruction addressed at <image1> and <image2> could
                // never be answered from a chat request at all, because every element past the first was
                // left as the model typed it and died as an undecodable reference. An empty string is the
                // route's own "no reference" and is left to it, and so is a non-string element: count and
                // shape refusals belong to the route, whose codes the client was told to expect.
                if (auto field = body.find("image"); field != body.end()) {
                    // A model that reads the declared type of `image` as a string and still wants the
                    // list form types that list as TEXT. Measured 2026-11-02 19:21 on
                    // /v1/chat/completions with two attachments: the argument arrived as the string
                    // ["attachment:0", "attachment:1"] and died as an unusable job id, so the chat path
                    // could not answer a two-reference instruction at all while the route can. The bytes
                    // ARE the list form, so they are read as one here; a bracket that is not a JSON array
                    // stays the string it is and the resolver below refuses it with the forms named.
                    if (field->is_string() && !field->get_ref<const std::string&>().empty() &&
                        field->get_ref<const std::string&>().front() == '[') {
                        const RequestJson parsed =
                            RequestJson::parse(field->get<std::string>(), nullptr, false);
                        if (parsed.is_array()) { *field = parsed; }
                    }
                    if (field->is_string()) {
                        if (!field->get_ref<const std::string&>().empty()) {
                            (*field) = resolve_chat_image_reference(field->get<std::string>(), request,
                                                                    artifact_url_base);
                        }
                    } else if (field->is_array()) {
                        for (RequestJson& item : *field) {
                            if (item.is_string() && !item.get_ref<const std::string&>().empty()) {
                                item = resolve_chat_image_reference(item.get<std::string>(), request,
                                                                    artifact_url_base);
                            }
                        }
                    }
                }
                const OpenAIImagesRequest image_request =
                    parse_openai_images_request(body, constants);
                const RequestJson response = generate(image_request);
                const std::string url      = response.at("data").at(0).at("url").get<std::string>();
                const std::string id = url.size() > artifact_url_base.size() &&
                                              url.rfind(artifact_url_base, 0) == 0
                                          ? url.substr(artifact_url_base.size())
                                          : url.substr(url.find_last_of('/') + 1);
                round.ids.push_back(id);
                round.urls.push_back(url);
                ++round.executed;
                result = RequestJson{{"id", id}, {"url", url}}.dump();
                fill_attempt_from_request(attempt, image_request);
                attempt.outcome      = "succeeded";
                attempt.id           = id;
                attempt.url          = url;
                attempt.tool_call_id = call_id;
                // The route already reports which of the enhancer's outcomes this was; carrying it to
                // the client is free, and it is the one fact a picture cannot testify to.
                if (const auto field = response.find("prompt_enhance_outcome");
                    field != response.end() && field->is_string()) {
                    attempt.enhancer_outcome = field->get<std::string>();
                }
                // And the canvas it really drew. The route only names one when it is not the canvas this
                // call asked for, so the field's presence IS the downgrade -- and a model that cannot see
                // it tells the user about a picture that does not exist at that size.
                if (const auto data = response.find("data");
                    data != response.end() && data->is_array() && !data->empty()) {
                    if (const auto size = data->front().find("size");
                        size != data->front().end() && size->is_string()) {
                        attempt.drawn_size = size->get<std::string>();
                    }
                }
            } catch (const ApiException& exception) {
                // EVERY image failure comes back to the model as the tool's error result, including the
                // ones that used to be rethrown (no VRAM for this size, another draw in flight, a failed
                // job): the user's request is about an answer, and a picture that could not be drawn is
                // the model's to work around -- the code and the reason tell it to retry smaller, wait,
                // or answer in words. The rounds stay invisible to the client either way.
                is_error = true;
                result   = json_error_result(exception.error().code.empty() ? "image_arguments_invalid"
                                                                            : exception.error().code,
                                             exception.error().message);
                attempt.code         = exception.error().code.empty() ? "image_arguments_invalid"
                                                                      : exception.error().code;
                attempt.message      = exception.error().message;
                attempt.http_status  = exception.error().status;
                // A 503 is the admission gate saying no to THIS ask -- no room for this canvas, another
                // draw already on the card, no rewriter to be had. The caller can change the ask, so it
                // reads as a refusal. A 500 is the draw falling over after nobody objected to anything:
                // nothing to change, only to retry or report a broken server. Status alone would have
                // called the VRAM refusal a failure, which is how a client is talked into blaming the
                // machine for a size it chose. The operator's image_job line asks for the same word from
                // the same status, so both come out of image_outcome_word.
                attempt.outcome      = image_outcome_word(exception.error().status);
                attempt.tool_call_id = call_id;
            } catch (const std::exception& exception) {
                is_error = true;
                result   = json_error_result("image_arguments_invalid", exception.what());
                attempt.outcome      = "refused";
                attempt.code         = "image_arguments_invalid";
                attempt.message      = exception.what();
                attempt.http_status  = 400;
                attempt.tool_call_id = call_id;
            }
        }
        round.attempts.push_back(std::move(attempt));

        ChatTurn tool;
        tool.role                        = ChatRole::Tool;
        tool.tool_call_id                = call_id;
        tool.tool_result_name            = std::string(kChatImageToolName);
        tool.tool_result_is_error        = is_error;
        tool.content.push_back(ContentPart{.kind = ContentKind::Text, .text = std::move(result)});
        results.push_back(std::move(tool));
    }

    request.messages.push_back(std::move(assistant));
    for (ChatTurn& tool : results) { request.messages.push_back(std::move(tool)); }
    return round;
}

std::string missing_image_url_suffix(std::string_view answer_text,
                                     const std::vector<std::string>& urls) {
    std::string suffix;
    for (const std::string& url : urls) {
        if (answer_text.find(url) != std::string_view::npos) { continue; }
        suffix += "\n\n![generated image](" + url + ")";
    }
    return suffix;
}

ChatImageRounds run_chat_image_rounds(GenerationRequest& request, GenerationOutcome answer,
                                      std::string_view image_model_id,
                                      const infernix::image::FamilyConstants& constants,
                                      std::string_view artifact_url_base, std::int64_t now,
                                      const ChatImageGenerator& make_picture,
                                      const std::function<GenerationOutcome()>& run_next_answer) {
    ChatImageRounds loop;
    loop.answer = std::move(answer);

    int prompt_tokens     = 0;
    int completion_tokens = 0;
    int reasoning_tokens  = 0;
    // Everything the rounds before the answer said is part of the one answer the client gets, in the
    // order it was produced; a streaming client may already have received the first round's text, and
    // the terminal output must still contain everything already streamed. Thinking is not: a round
    // after the first cannot put reasoning behind content already on the wire in any of the three
    // protocols, so only the first round's thinking is reported.
    std::string spoken_text   = loop.answer.text;
    std::string first_reasoning = loop.answer.reasoning;

    while (loop.answer.finish_reason != infernix::FinishReason::Cancelled &&
           outcome_is_chat_image_tool_round(loop.answer) && loop.rounds < kMaximumChatImageRounds) {
        ++loop.rounds;
        // An internal round only asked for pictures: its token counts are work this request really
        // did on top of the answer, because each round re-ran its own prompt.
        prompt_tokens += loop.answer.prompt_tokens;
        completion_tokens += loop.answer.completion_tokens;
        reasoning_tokens += loop.answer.reasoning_tokens;

        const ChatImageToolRound round =
            run_chat_image_tool_round(request, loop.answer, image_model_id, constants,
                                      artifact_url_base, now, loop.generations, make_picture);
        loop.generations += round.executed;
        loop.urls.insert(loop.urls.end(), round.urls.begin(), round.urls.end());
        // The round number is the loop's, not the call's: one call knows what it asked for, only the
        // loop knows it was the third try. A client reading "attempt 3 of 3 refused" can tell a model
        // that gave up early from one that looped, and the cap is a refusal like any other.
        for (ChatImageAttempt attempt : round.attempts) {
            attempt.round = loop.rounds;
            loop.attempts.push_back(std::move(attempt));
        }

        loop.answer = run_next_answer();
        spoken_text += loop.answer.text;
    }

    loop.answer.text     = std::move(spoken_text);
    loop.answer.reasoning = std::move(first_reasoning);

    // The loop can only end on a call the client cannot execute if the round budget ran out. The
    // collected URLs still make the reply usable, so it is reported as an ordinary answer.
    if (loop.answer.finish_reason != infernix::FinishReason::Cancelled &&
        outcome_is_chat_image_tool_round(loop.answer)) {
        loop.answer.tool_calls.clear();
        loop.answer.finish_reason = infernix::FinishReason::StopToken;
    }
    loop.answer.prompt_tokens += prompt_tokens;
    loop.answer.completion_tokens += completion_tokens;
    loop.answer.reasoning_tokens += reasoning_tokens;
    // The attempts ride out on the answer, serialized once here rather than rebuilt in six response
    // writers. Nothing asked for it: a request that drew no picture gets no field, because an empty
    // vector leaves this unset rather than an empty array -- and a client that never touched the image
    // tool must not see its response change shape at all.
    if (!loop.attempts.empty()) {
        loop.answer.image_tool_attempts_json = chat_image_attempts_json(loop.attempts).dump();
    }
    return loop;
}

} // namespace infernix::serve

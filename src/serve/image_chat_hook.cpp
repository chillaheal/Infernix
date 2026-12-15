// The image lane's side of its doors on the plain server (serve/image_chat_hook.h): every call below is
// one line to the attached ImageModule, and this file is compiled only when INFERNIX_IMAGE is ON
// (src/serve/image_lane.sources.cmake). With the flag off, serve/image_chat_hook_null.cpp is compiled in
// its place and answers the same interface with the lane's documented "no image pipeline" state -- which
// is why the protocol handlers, the response renderers and the server's own files carry no image text and
// no #ifdef of their own.
#include "serve/image_chat_hook.h"

#include "image/serve/image_module.h"
#include "serve/http_server.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infernix::serve {

// The document type the three renderers add the field to (`using Json = nlohmann::json;` in each of
// them), spelled out here because that alias is file-local to theirs.
using Json = nlohmann::json;

void inject_chat_image_tool(ImageModule* module, GenerationRequest& request) {
    // The handler asks unconditionally; a null module is the lane's own answer that this process has no
    // image pipeline, which is what `image_pipeline_configured` said when the handler computed it. No
    // pipeline means no tool, and a server with no pipeline has no family to name -- the schema's numbers
    // come from the attached pipeline and nowhere else.
    if (module == nullptr) { return; }
    module->decorate_chat_request(request);
}

bool chat_image_round_needed(const ImageModule* module, const GenerationOutcome& outcome) noexcept {
    // The two halves of the handler's old `images_configured && outcome_is_chat_image_tool_round(...)`,
    // in that order: no pipeline means no round whatever the answer says.
    return module != nullptr && module->wants_image_round(outcome);
}

bool chat_image_replay_needed(const ImageModule* module) noexcept {
    return module != nullptr && module->draws_pictures();
}

ChatImageRounds run_chat_image_rounds(ImageModule* module, GenerationRequest& request,
                                      GenerationOutcome answer,
                                      const std::function<GenerationOutcome()>& run_next_answer,
                                      std::string_view url_base, std::string_view protocol,
                                      std::string correlation) {
    // Every round of one request is one HTTP request: the same observation wiring, and the same request
    // log, so an image round is visible as part of this request rather than as a new one. The handler keeps
    // its own observation and log identity; the rounds are what they exist for.
    //
    // The model answered with nothing but the server's own calls, so the lane runs them: the hour is
    // stamped by the clock the handlers always stamped it with, every picture goes through the lane's one
    // draw door, and the witness line names the protocol that asked -- so a chat draw and a route draw are
    // recorded by one code path and told apart by one field.
    //
    // A round replaces the answer, so a handler re-derives its own call bookkeeping from the answer that
    // comes back. That bookkeeping is the handler's; what makes it necessary is the lane's hidden call, so
    // the reason is stated here. The Anthropic handler's rule in its own words, in both the aggregate and
    // the streamed form:
    //
    // The segment's calls follow its generation: the hidden image call of the round
    // before is no longer part of this one, and any call the answer now carries is a
    // client call.
    //
    // The segment's calls follow its generation: the hidden image call of the
    // round before is no longer part of this one.
    if (module == nullptr) { return {}; } // never reached: chat_image_round_needed gated it
    return module->run_image_rounds(request, std::move(answer), run_next_answer, url_base, protocol,
                                   std::move(correlation));
}

std::string chat_image_missing_url_suffix(const ImageModule* module, const std::string& answer_text,
                                          const ChatImageRounds& rounds) {
    if (module == nullptr) { return {}; } // the answer quoted no server-drawn picture
    return module->missing_url_suffix(answer_text, rounds);
}

std::string chat_image_progress_note(const ImageModule* module) {
    return module == nullptr ? std::string{} : module->progress_note();
}

std::shared_ptr<ImageJobProgress> chat_image_watch_progress(const ImageModule* module) {
    return module == nullptr ? nullptr : module->watch_progress();
}

void append_image_health_fields(const HttpServer& server, nlohmann::json& body) {
    if (ImageModule* const module = server.image_module()) { module->append_health_fields(body); }
}

std::string image_model_id_of(const HttpServer& server) {
    ImageModule* const module = server.image_module();
    return module == nullptr ? std::string{} : module->advertised_model_id();
}

ImageCapabilities image_capabilities_of(const HttpServer& server) {
    ImageModule* const module = server.image_module();
    // No lane attached: the chat-only document, which carries no image block and names no images route.
    if (module == nullptr) { return {}; }
    return module->capabilities_block();
}

// What the server-executed image tool tried, in the field every protocol carries under the same name.
// The string is this process's own writing (plugins/image/serve/chat_image_tool.cpp), never socket input,
// so a parse that fails is a bug -- and the answer to a bug here is no field, not a failed response.
// Absent when this request drew no picture, which is what keeps a plain answer's bytes unchanged.
RequestJson chat_image_attempts_json(const GenerationOutcome& outcome) {
    return chat_image_attempts_for_response(outcome);
}

void add_chat_image_attempts(nlohmann::json& payload, const GenerationOutcome& outcome) {
    // The attempt array, or null when this request drew no picture -- and null means the field is not
    // emitted at all, which is the whole reason a plain chat answer is the same bytes it was before the
    // field existed. The reading itself belongs to the tool that writes the string: see
    // chat_image_attempts_for_response.
    //
    // Additive, and absent whenever this request drew no picture: the picture's fate is the server's
    // own record, and the client is not left to take the model's word for it.
    //
    // The hidden tool's attempts belong on the terminal chunk only, beside usage and timings: they
    // describe work that is finished, and a client accumulating deltas should read them once.
    //
    // A sibling of usage, not a content block: the picture's fate is a fact about this request, and a
    // client must be able to read it without believing anything the model said about it.
    //
    // Inside the response object, which is where the Responses protocol puts everything about the
    // response: the streaming terminal event ships this same body, so one write covers both shapes.
    //
    // Beside usage and stop_reason, in the one event that closes the message: content blocks are
    // already on the wire and indexed, and this is not content -- it is what the server did.
    if (Json attempts = chat_image_attempts_json(outcome); !attempts.is_null()) {
        payload["image_tool_attempts"] = std::move(attempts);
    }
}

// The Anthropic response and its terminal event are built with the request's own ordered document type,
// so that renderer reaches the same rule through this shape. The attempts are still read into the
// sorted document above first and copied over as it, which is what keeps one written attempt's keys in
// the same order on all three protocols.
void add_chat_image_attempts(nlohmann::ordered_json& payload, const GenerationOutcome& outcome) {
    if (Json attempts = chat_image_attempts_json(outcome); !attempts.is_null()) {
        payload["image_tool_attempts"] = std::move(attempts);
    }
}

bool chat_image_tool_hidden(std::string_view tool_name) noexcept {
    return tool_name == kChatImageToolName;
}

} // namespace infernix::serve

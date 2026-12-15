// INFERNIX_IMAGE=OFF: the null implementation of the image lane's doors on the plain server
// (serve/image_chat_hook.h). The lane's own definitions -- serve/image_chat_hook.cpp, which forwards to
// the attached ImageModule, plugins/image/serve/image_module.cpp, and the two image route handlers in
// src/serve/openai_images_http.cpp -- are compiled only by src/serve/image_lane.sources.cmake, which
// src/serve/CMakeLists.txt includes only when the flag is ON. With the lane compiled out, this file is
// compiled into infernix_serve in its place, so the chat server links with the image code absent and the
// handlers, the renderers and the server's own files are left byte-for-byte untouched: no #ifdef in any of
// them, and no object of the lane's for them to name.
//
// Every body below is the interface's documented "no image pipeline" answer -- the same state a serve
// without --image-artifact already reaches at runtime (serve/image_chat_hook.h). That state, and the whole
// of what an OFF build does not have, is kept in one place: plugins/image/serve/image_module.h. This is
// that answer realized at build time, not a runtime fallback.

#include "serve/image_chat_hook.h"

#include "serve/http_server.h"
#include "serve/openai_images.h"
#include "serve/request_json.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::serve {

void inject_chat_image_tool(ImageModule*, GenerationRequest&) {
    // No pipeline -> no tool: the lane's append_chat_image_tool(request, true, family) is never
    // reached, so a chat-only build names no family and offers no schema to read one from.
}

bool chat_image_round_needed(const ImageModule*, const GenerationOutcome&) noexcept {
    return false;
}

bool chat_image_replay_needed(const ImageModule*) noexcept { return false; }

ChatImageRounds run_chat_image_rounds(ImageModule*, GenerationRequest&, GenerationOutcome,
                                      const std::function<GenerationOutcome()>&, std::string_view,
                                      std::string_view, std::string) {
    return {}; // never reached: chat_image_round_needed is always false
}

std::string chat_image_missing_url_suffix(const ImageModule*, const std::string&,
                                          const ChatImageRounds&) {
    return {}; // the answer quoted no server-drawn picture
}

std::string chat_image_progress_note(const ImageModule*) { return {}; }

std::shared_ptr<ImageJobProgress> chat_image_watch_progress(const ImageModule*) { return {}; }

void append_image_health_fields(const HttpServer&, nlohmann::json&) {
    // No lane, no picture queue to promise: /health says "ok" and nothing about a job this build cannot
    // run. The fields are absent, which is the honest answer -- a zero would read as a queue that is empty
    // today and a hang tomorrow.
}

std::string image_model_id_of(const HttpServer&) {
    return {}; // a plain server advertises no image model, so /v1/models lists the chat model alone
}

ImageCapabilities image_capabilities_of(const HttpServer&) {
    return {}; // lane_present false: the document carries no image block and names no images route
}

RequestJson chat_image_attempts_json(const GenerationOutcome&) { return {}; }

void add_chat_image_attempts(nlohmann::json&, const GenerationOutcome&) {}
void add_chat_image_attempts(nlohmann::ordered_json&, const GenerationOutcome&) {}

bool chat_image_tool_hidden(std::string_view) noexcept { return false; }

} // namespace infernix::serve

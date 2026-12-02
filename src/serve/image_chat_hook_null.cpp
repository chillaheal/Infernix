// INFERNIX_IMAGE=OFF: the null-object implementation of the chat serve's image-hook interface
// (serve/image_chat_hook.h), plus HttpServer::run_image_job, whose only caller is the chat handlers'
// ChatImageDoors. The three protocol handlers and the three response renderers are part of the plain
// chat server and reach the image lane through these typed calls; the lane's real definitions live in
// serve/image_chat_hook.cpp and serve/image_startup.cpp, which src/serve/image_lane.sources.cmake
// compiles only when INFERNIX_IMAGE is ON. With the lane compiled out, this file is compiled into
// infernix_serve in its place, so the chat server links with the image code absent and the handlers are
// left byte-for-byte untouched.
//
// Every body below is the header's documented "no image pipeline" answer -- the same state a serve
// without --image-artifact already reaches at runtime (serve/image_chat_hook.h: "Null when this process
// has no image pipeline ... a serve without --image-artifact behaves byte-for-byte as it does today").
// No tool is injected, no round is ever wanted, no attempts field is written, no call is hidden and no
// picture is drawn. This is the interface's null state realized at build time, not a runtime fallback.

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

std::shared_ptr<ChatImageHook>
make_chat_image_hook(HttpServer&, const httplib::Request&, std::string_view, std::uint64_t,
                     const ServeOptions&, const ChatImageDoors&) {
    return nullptr; // no image pipeline in this process
}

void inject_chat_image_tool(const std::shared_ptr<ChatImageHook>&, GenerationRequest&) {
    // No pipeline -> no tool: the lane's append_chat_image_tool(request, true, family) is never
    // reached, so a chat-only build names no family and offers no schema to read one from.
}

bool chat_image_round_needed(const std::shared_ptr<ChatImageHook>&, const GenerationOutcome&) noexcept {
    return false;
}

bool chat_image_replay_needed(const std::shared_ptr<ChatImageHook>&) noexcept { return false; }

ChatImageRounds run_chat_image_rounds(const ChatImageHook&, GenerationRequest&, GenerationOutcome,
                                      const std::function<GenerationOutcome()>&) {
    return {}; // never reached: chat_image_round_needed is always false
}

std::string chat_image_missing_url_suffix(const ChatImageHook&, std::string_view,
                                          const std::vector<std::string>&) {
    return {}; // the answer quoted no server-drawn picture
}

std::string chat_image_progress_note(const ChatImageHook&) { return {}; }

std::shared_ptr<ImageJobProgress> chat_image_watch_progress(const ChatImageHook&) { return {}; }

RequestJson chat_image_attempts_json(const GenerationOutcome&) { return {}; }

void add_chat_image_attempts(nlohmann::json&, const GenerationOutcome&) {}
void add_chat_image_attempts(nlohmann::ordered_json&, const GenerationOutcome&) {}

bool chat_image_tool_hidden(std::string_view) noexcept { return false; }

// The draw door the chat handlers hand to their ChatImageDoors. It is only ever invoked from a round
// the lane runs, and run_chat_image_rounds above is never reached, so this body never executes; it
// exists so the handler's lambda that names it links. A plain server draws no picture.
RequestJson HttpServer::run_image_job(const OpenAIImagesRequest&, std::string_view, std::string_view,
                                      std::string_view, std::string) {
    return {};
}

} // namespace infernix::serve

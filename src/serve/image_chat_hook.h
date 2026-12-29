#pragma once

// The image lane's doors on the plain server: the three protocol handlers, the three response renderers,
// and the server's own three readers of picture facts (/health's busy fields, /v1/models' image id,
// /v1/capabilities' two blocks). Everything the lane says about those -- the tool it injects, the rounds
// that run it, the wording of the progress note, the witness a client reads, the hidden-call rule, the busy
// fields, the advertised id and the capability blocks -- belongs to the lane, in
// plugins/image/serve/image_module.h, and is reached only through the typed calls below. There is no
// registry and no name-driven dispatch: each call names one method of the one attached ImageModule.
//
// WHY FREE FUNCTIONS TAKING THE MODULE POINTER, and not plain calls on it. Every handler and renderer that
// uses a door is part of the plain chat server, and an INFERNIX_IMAGE=OFF build compiles no lane: no
// ImageModule is ever built there, and a direct call to one of its methods would name a symbol that does
// not exist. So the doors sit in ONE file pair that is always built, with two implementations selected by
// the flag: serve/image_chat_hook.cpp (compiled with the lane, forwards to the module) and
// serve/image_chat_hook_null.cpp (compiled in its place when the flag is off, answers every door with the
// documented "no image pipeline" state). That is where the content goes missing when the flag is off, and
// the handlers, renderers and server files stay byte-identical between the two builds: no #ifdef, no
// half-built object, and no runtime fallback to a lane the build has no code for.
//
// A door that is handed a null module is the same state as a build with no lane, and answers the same way:
// that is a serve started with INFERNIX_IMAGE=ON and no --image-artifact, whose advertised picture answer
// is the 503 the lane's own route gives (registered by the lane with no pipeline, in
// ImageModule::register_routes).

#include "image/serve/chat_image_tool.h"
// The server's own three doors below answer with its types: the busy /health fields are written into the
// /health document and the capability blocks are the document's own ImageCapabilities record, so this
// header reads serve/http_server.h rather than naming its types from memory.
#include "serve/http_server.h"
#include "serve/http_transport.h"
#include "serve/openai_images.h"
#include "serve/request_json.h"
#include "serve/serve_options.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::serve {

class HttpServer;
class ImageModule;
// The job's live progress state is named by the include above (serve/http_transport.h reaches
// serve/image_job_progress.h, which names the image layer's own record): this header hands the type over
// and never reads its members, so it declares nothing of it. It must not forward-declare it either -- the
// serve-side name is an alias of infernix::image::ImageJobProgress, and a declaration here would declare a
// second, distinct struct of that name.

// The chat handler side, one call per site, all of them null-tolerant so a handler asks unconditionally:
// a null module is the lane's own answer that this process draws no picture, and every door below gives the
// answer a serve without --image-artifact gives.

// Adds the hidden tool to a request that left tool choice free. Not noexcept, because the tool it appends
// is a push_back into the request's tool list and a throw there is the handler's to answer with its own
// 500, exactly as it was when the handler called the tool directly.
void inject_chat_image_tool(ImageModule* module, GenerationRequest& request);

// True when the rounds below owe this request work: a pipeline in this process and an answer made of
// nothing but the server's own calls. The two halves are the lane's rule; the handler keeps the branch.
[[nodiscard]] bool chat_image_round_needed(const ImageModule* module,
                                           const GenerationOutcome& outcome) noexcept;

// True when this process could still answer a picture request, which is what tells a handler whether the
// conversation has to stay whole for the rounds that would re-render it. The handler decides what that
// costs it; the rule for when it applies is here.
[[nodiscard]] bool chat_image_replay_needed(const ImageModule* module) noexcept;

// Runs the internal rounds to their end, drawing through the lane's one picture door and stamping the hour
// with the clock the handlers have always stamped them with. `run_next_answer` stays the handler's: it owns
// service_, the request and the consumer mode, exactly as it did when it was an inline lambda.
// `url_base` is this server's artifact prefix as the request's own Host gives it, `protocol` the handler's
// route label and `correlation` its request id, so the draw's witness line names the chat turn that asked
// for the picture. The witness SOURCE a chat draw is filed under is the lane's constant, not the handler's
// string: three handlers writing it is three ways for one log to stop answering "which door".
[[nodiscard]] ChatImageRounds run_chat_image_rounds(
    ImageModule* module, GenerationRequest& request, GenerationOutcome answer,
    const std::function<GenerationOutcome()>& run_next_answer, std::string_view url_base,
    std::string_view protocol, std::string correlation);

// The answer must carry the picture: any URL the answer still does not quote is appended here.
[[nodiscard]] std::string chat_image_missing_url_suffix(const ImageModule* module,
                                                        const std::string& answer_text,
                                                        const ChatImageRounds& rounds);

// The streaming "one draw is at NN%" note: the percent rule and the prose belong to the lane, so a
// committed stream asks the lane for the comment instead of reading the job. Empty means nothing to
// say this tick, which is what keeps the heartbeat's own silence byte-for-byte what it was.
[[nodiscard]] std::string chat_image_progress_note(const ImageModule* module);

// The job this request's hidden tool round is drawing, for the ticker's stall watchdog. It is the same
// live state chat_image_progress_note reads, handed over rather than read here, because the thread that has
// to notice a wedged draw is the ticker's and not the handler's -- the handler is blocked inside the draw.
// Null when this process has no image pipeline or no job yet; the only reader is
// serve/http_transport.h's HeartbeatTicker, and it measures nothing until the job's own DiT loop opens the
// window (serve/image_job_progress.h's `armed`, set by the family's device step).
[[nodiscard]] std::shared_ptr<ImageJobProgress>
chat_image_watch_progress(const ImageModule* module);

// The server's own three readers, which ask the attached lane and are answered by the same file pair.

// The busy fields /health advertises, appended to the body the handler is about to write: absent, not
// zero, on a server with no lane and on a lane with no pipeline.
void append_image_health_fields(const HttpServer& server, nlohmann::json& body);

// The image resource's public id, or empty: what /v1/models lists beside the chat model, what
// GET /v1/models/<id> answers for, and what the capability document names when it publishes a picture.
[[nodiscard]] std::string image_model_id_of(const HttpServer& server);

// The document's image half: the two blocks, the id, and whether this build has a lane to publish them
// from at all. The empty answer is a chat-only server's, and make_capabilities_json adds nothing for it.
[[nodiscard]] ImageCapabilities image_capabilities_of(const HttpServer& server);

// The renderer side, for all three protocols. One owner so the field cannot drift.
[[nodiscard]] RequestJson chat_image_attempts_json(const GenerationOutcome& outcome);

// Adds `image_tool_attempts` to a response body, a chunk payload or a terminal SSE event, and emits
// nothing at all when this request drew no picture -- which is the whole reason a plain chat answer
// is still the exact bytes it was before the field existed. A caller that has two possible carriers
// asks only one of them, because the field is read once per response.
//
// The two shapes are the renderers' own document types, spelled out here because both aliases are
// file-local to theirs: two of them build plain `nlohmann::json` bodies, and the Anthropic response
// carries its parts in the request's ordered document. Both read the attempts through the sorted
// document first, which is what makes the keys of one written attempt come out in the same order on
// all three protocols rather than in the order the tool happened to write them.
void add_chat_image_attempts(nlohmann::json& payload, const GenerationOutcome& outcome);
void add_chat_image_attempts(nlohmann::ordered_json& payload, const GenerationOutcome& outcome);

// Was `delta.name == kChatImageToolName` in three upstream renderers: the call the server runs itself
// is the one the client never sees.
[[nodiscard]] bool chat_image_tool_hidden(std::string_view tool_name) noexcept;

} // namespace infernix::serve

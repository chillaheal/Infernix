#pragma once
// The image lane's whole footprint on the HTTP server, in one class: the routes it registers, what /health
// promises about a picture in flight, what /v1/models and /v1/capabilities advertise, the tool every chat
// request is offered, the rounds that draw the pictures that tool is asked for, and the record every one of
// those draws leaves in the operator's log. One hook per protocol, registered once, so an upstream merge
// that touches a chat handler touches nothing image-related -- the handlers keep their service, their
// request, their re-prepare callbacks and their own route label, and they reach the lane through the three
// typed doors of serve/image_chat_hook.h.
//
// WHAT AN OFF BUILD (INFERNIX_IMAGE=OFF) DOES NOT HAVE, exactly. Every method below is defined in
// plugins/image/serve/image_module.cpp, and the two route bodies in src/serve/openai_images_http.cpp;
// src/serve/CMakeLists.txt compiles both only through src/serve/image_lane.sources.cmake, which it includes
// only when INFERNIX_IMAGE is ON. The server's own files name this class twice -- a forward declaration in
// serve/http_server.h and one ImageModule* field set by attach_image_module -- and never read a member of
// it, so an OFF server compiles and links with nothing from here on its link line. What that costs the
// plain server, in the open:
//   * the /v1/images routes are never registered, so a picture request is the router's own 404 and not a
//     lane's 503. The advertised 503 image_generation_not_configured belongs to a build that HAS the lane
//     and was started without --image-artifact; that answer is unchanged, and is answered from this class's
//     no-pipeline state below. The OFF answer is measured, not reasoned: on the OFF binary, over a socket,
//     GET and POST /v1/images/generations, POST /v1/images/edits, GET /v1/images/<id> and the doubled
//     /v1/v1/images/generations form all answer 404 with no body and no Content-Type, while a route that IS
//     registered answers 200 on the same server. docs/serving.md carries the same answer where a reader of
//     the manual meets it: the --image-artifact row, the 404 row of the /v1/images error table, and the
//     paragraph that introduces the routes (it names the four things this build also does not advertise).
//   * /v1/capabilities publishes no image_generation and no image_edit block, and its endpoints table names
//     no images route, because the lane is what names them;
//   * /health carries no image_jobs fields, /v1/models lists no image model and GET /v1/images/<id> does
//     not exist, because the lane is what answers all three;
//   * no chat request is offered the generate_image tool, no answer is treated as a picture round, no
//     picture is drawn, no image_tool_attempts field is written and no hidden call is hidden: the lane's
//     answers to all of those are the ones serve/image_chat_hook_null.cpp compiles in place of
//     image_chat_hook.cpp, and each of them is the documented "no image pipeline" answer.
// There is no runtime fallback to an image lane on a build that compiled none, and no second object that
// answers for this one when it is absent.

#include "image/serve/chat_image_tool.h"
#include "serve/http_server.h"
#include "serve/request_json.h"
#include "serve/serve_options.h"

#include <nlohmann/json.hpp>

#include <httplib.h>

#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::image {
struct FamilyConstants;
struct ImageJobProgress;
} // namespace infernix::image

namespace infernix::serve {

class ImageGenerationService;
class JsonlRequestLog;

// POST /v1/images/generations and POST /v1/images/edits in a process that has no image pipeline: the
// documented 503 image_generation_not_configured, and the operator's record of it. This is the route's
// FIRST answer -- before the body is parsed and before the model gate -- and it takes no request at all:
// the request is the thing this process cannot serve, so nothing of it is consulted, and the signature is
// the proof. It reads no FamilyConstants either, because a process with no attached pipeline has no
// family and the parsers validate against the contract they are handed: a body that reached them on such
// a process would be measured against a contract of zeros -- a grid of 0, a dimension range of [0, 0] --
// which is an integer division by zero in the size gate, not a 503.
//
// The record is the route's own facts (source, protocol, outcome, stage, code, message, status) and
// nothing else. The request fields -- model, size, steps, seed, reference count -- belong to the parser
// that settles them, and no parser runs on this path: filling them from the raw body would put a second,
// lenient reading of the request beside the one authoritative reading, for a request the process refused
// on its configuration alone. The answer is the same 503 for every body, a malformed one included,
// because what this process can serve does not depend on what the request asked for.
//
// Declared here, with the lane that owns the two routes, and defined in src/serve/openai_images_http.cpp
// (compiled only through src/serve/image_lane.sources.cmake, so only INFERNIX_IMAGE=ON ever builds it):
// an answer only the lane's handlers give has no business in the plain server's header, where the first
// upstream caller of it would fail to link in the configuration its chat maintainers build.
void write_image_not_configured(httplib::Response& res, std::string_view route,
                                JsonlRequestLog& log);

// The lane's attachment to one server. Built once per process, in src/serve/image_startup.cpp, over the
// one family that process resolved; attached once, with HttpServer::attach_image_module; never replaced,
// and never rebuilt behind a running server.
class ImageModule final {
public:
    // The lane WITH a pipeline: the service that yields the card and draws, the options the routes and the
    // capability document read (the image artifact whose stem is the advertised id, and the enhancer's
    // sidecar address), and the request log every draw is witnessed in. `options` and `request_log` are
    // process objects that outlive the server's routes by construction, exactly as the service does.
    explicit ImageModule(ImageGenerationService& service, const ServeOptions& options,
                         JsonlRequestLog& request_log);

    // The lane WITHOUT one: this process was started with no --image-artifact, so it draws nothing. The
    // routes this lane registers answer the documented 503 image_generation_not_configured, the document
    // reports the image surface as absent, /health promises no picture queue and no chat request is
    // offered a tool. This is the state HttpServer's null image-service pointer used to be, carried by the
    // lane that owns the routes -- and it is a lane with a documented answer, not a pipeline that failed
    // to build.
    explicit ImageModule(const ServeOptions& options, JsonlRequestLog& request_log);

    ~ImageModule();

    // Adds POST /v1/images/generations, POST /v1/images/edits and GET /v1/images/<id> to `server`, and
    // returns the image model id this server advertises from then on: the image artifact's stem, or the
    // empty string when this lane draws no picture -- which is what reports the image surface as absent
    // rather than as an endpoint that answers 503 to everything. The /health busy fields travel with the
    // same lane and are answered by append_health_fields below, where the pair is documented.
    [[nodiscard]] std::string register_routes(HttpServer& server);

    // What the chat handler may hand out, answered without the caller knowing images exist: the
    // server-executed generate_image tool, sized against the family this process draws by, on a request
    // that left tool choice free. A lane with no pipeline adds nothing, and a client that pinned,
    // suppressed or named the tool itself keeps exactly the tool list it sent.
    void decorate_chat_request(GenerationRequest& request) const;

    // True when the answer in front of the handler is made of nothing but this process's own image calls,
    // and this process could still draw them. The handler keeps the branch; the rule is here.
    [[nodiscard]] bool wants_image_round(const GenerationOutcome& outcome) const noexcept;

    // Runs the internal rounds to their end: every picture goes through the route's own parser and this
    // lane's one draw door, so a chat draw is measured, recorded and billed exactly as a route draw is.
    // `run_next_answer` stays the caller's -- it owns the service, the consumer mode and the transport, as
    // it did when it was an inline lambda -- and so does the answer's own bookkeeping. `url_base` is the
    // absolute prefix of this server's artifact route, `protocol` the handler's own route label and
    // `correlation` the handler's already-allocated request id, which is what ties the draw's witness line
    // to the chat turn that asked for it.
    [[nodiscard]] ChatImageRounds run_image_rounds(
        GenerationRequest& request, GenerationOutcome answer,
        const std::function<GenerationOutcome()>& run_next_answer, std::string_view url_base,
        std::string_view protocol, std::string correlation) const;

    // The answer must carry the picture. Empty when it already quotes every URL the rounds produced; the
    // ones it does not are appended, in generation order.
    [[nodiscard]] std::string missing_url_suffix(const std::string& text,
                                                 const ChatImageRounds& rounds) const;

    // What /v1/capabilities publishes for the image surface: the two blocks and the id, built from the
    // contract of the family this process draws by. The document has no image number of its own; every
    // limit in these blocks is a field of that contract, and the same fields are what the route's parsers
    // enforce. See capabilities_from for the shape and the null rule.
    [[nodiscard]] ImageCapabilities capabilities_block() const;

    // The document's image half over the data it publishes, with no pipeline in sight: the id the routes
    // take, the family's contract, and the deployment's enhancer address. capabilities_block() is this
    // over the three the attached lane owns. Public and free of the service because the schema suites
    // hold the advertised document to the family's numbers, and a test that had to build a pipeline to
    // read a paragraph would be a test that cannot state the paragraph.
    [[nodiscard]] static ImageCapabilities capabilities_from(
        const ServeOptions& options, std::string_view image_model_id,
        const infernix::image::FamilyConstants& constants);

    // The server's four remaining reads, each the whole of what used to sit in serve/http_server.cpp.

    // True when this lane can draw: a pipeline is attached and the family can run all three of its steps.
    // The handler's one question about the picture half of its own request -- no tool, no round, no
    // attempts field, and no conversation kept whole for rounds that can never run, without it.
    [[nodiscard]] bool draws_pictures() const noexcept;

    // The id this process advertises as its image model, or empty: the artifact's file stem, which is the
    // name of the model actually loaded, and the value a client sends as `model` on the image routes.
    [[nodiscard]] std::string advertised_model_id() const;

    // The busy fields /health carries: image_jobs.in_flight and image_jobs.oldest_age_seconds. A
    // keepalive that only asks "does the chat model answer" cannot tell a drawing engine from a dead one,
    // and killing the serve mid-interlude destroys a job that was succeeding (measured 2026-11-01 22:30).
    // The fields are ABSENT, not zero, for a lane with no pipeline: a supervisor cannot distinguish a
    // promised zero from an answer.
    void append_health_fields(nlohmann::json& body) const;

    // The streaming "one draw is at NN%" note an SSE stream carries while the card is drawing, and the
    // job the ticker's stall watchdog measures. The percent rule and the prose are the lane's; empty and
    // nullptr are the ordinary answer when nothing is in flight, which keeps a plain stream's bytes exactly
    // what they were.
    [[nodiscard]] std::string progress_note() const;
    [[nodiscard]] std::shared_ptr<infernix::image::ImageJobProgress> watch_progress() const;

    // The two routes, as the lane's own handlers. `chat_model_id` is the server's public chat id: the
    // model gate accepts it beside the image resource's own id, because one process routes one image
    // pipeline. handle_images is the two image routes with one flag -- they differ in exactly one rule,
    // that an edit requires its reference, and everything else (the 503 that stands in front of the
    // parsing, the parse order, the model gate, the response shape) must not be able to drift between
    // them.
    void handle_images(const httplib::Request& req, httplib::Response& res, bool require_reference,
                       std::string_view chat_model_id) const;
    // GET /v1/images/<id>: the picture file this server wrote, then the stored job's status object (so a
    // client polling an in-flight id can watch it), then the 404 that says polling will not help. The id
    // is validated against its stored shape before any path is built, so a request cannot name a file.
    void handle_image_artifact(const httplib::Request& req, httplib::Response& res) const;

private:
    // The two members below are the lane's private reading of its family and its own act of drawing, and
    // they stay private on purpose. The claim that nothing outside the lane reads them used to be carried
    // by prose alone; here the compiler carries it. A server file that asked a lane with no pipeline for
    // its contract would be handed the all-zero answer and read it as a family that draws 0x0 canvases in
    // 0 steps, which is exactly the mistake the gates above exist to prevent. Every caller is inside this
    // class: the images routes, through their one shared body handle_images in
    // src/serve/openai_images_http.cpp, and, in image_module.cpp, the chat doors' rounds, the request
    // decoration that advertises the tool and the capability block. Nothing in tests/ calls either -- the
    // suites drive the routes and the handlers.
    //
    // The contract the attached family draws by, and which every argument set is parsed against. A lane
    // with no pipeline has no family and answers with the all-zero contract, which nothing reads: every
    // reader is behind the 503 gate, the tool-injection gate or the round gate.
    [[nodiscard]] const infernix::image::FamilyConstants& family_constants() const noexcept;

    // THE door to a picture, and the one place one is written down. Both callers come through it -- the
    // images routes, and the hidden chat tool each protocol runs through its own rounds -- so a draw is
    // recorded exactly once whoever paid for it, and the line says which door it came in by. Throws
    // whatever the service threw, after recording it: this is a witness, not a gatekeeper.
    // `correlation` is the chat request id the tool call belongs to, and it is absent for a draw the
    // images route was posted: the route has no chat turn to name, and its record says who asked through
    // `source` and which route through `protocol`.
    [[nodiscard]] RequestJson run_image_job(const OpenAIImagesRequest& request,
                                            std::string_view artifact_url_base,
                                            std::string_view source, std::string_view protocol,
                                            std::string correlation = {}) const;

    // The pipeline, or null for the lane that draws nothing. Read, never owned: the lane that built it
    // (src/serve/image_startup.cpp's ImageLane) outlives every route this class registers.
    ImageGenerationService* service_ = nullptr;
    const ServeOptions& options_;
    JsonlRequestLog& request_log_;
};

} // namespace infernix::serve

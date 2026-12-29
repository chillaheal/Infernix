#pragma once

#include "serve/console_stats.h"
#include "serve/decide.h"
#include "serve/generation_service.h"
#include "serve/metrics.h"
#include "serve/metrics_json.h"
#include "serve/openai_common.h"
#include "serve/operational_log.h"
#include "serve/openai_responses_store.h"
#include "serve/reasoning_store.h"
#include "serve/request_log.h"
#include "serve/serve_options.h"

#include <httplib.h>

#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <thread>

namespace infernix::serve {

// The image lane, in one class: plugins/image/serve/image_module.h. The server names it twice -- the
// pointer below and the attach that sets it -- and reads nothing of it here, which is what lets this
// header, this file and every protocol handler compile and link with the lane compiled out entirely.
class ImageModule;

// What /v1/capabilities publishes for the image surface, produced by the lane that owns it and poured into
// the document by make_capabilities_json. The three fields are the whole of what the plain server cannot
// answer for itself: whether this build has an image lane at all (the two blocks join the document and the
// endpoints table names the two routes only then), the id the routes take as `model`, and the blocks
// themselves -- null when this process advertises no image model, which is the lane's own way of reporting
// a process with no pipeline, so a client that reads only this document still learns which routes exist and
// which answers 503.
struct ImageCapabilities {
    bool lane_present = false;
    std::string model_id;
    nlohmann::json image_generation = nullptr;
    nlohmann::json image_edit       = nullptr;
};

// GET /v1/capabilities: what this process actually serves. The OpenAI model object has no capability
// field, so a client that needs to know whether an image route exists (and under which id) asks here.
// This is a documented Infernix extension, not an OpenAI or Anthropic object; clients are free to
// ignore it.
//
// The document's image half is the two top-level keys `image_generation` and `image_edit`, and the image
// lane is its only author: this function adds the two
// blocks and the two endpoint names when a lane produced them and adds nothing at all when none did, which
// is the plain server's document. It reads no limit and names no family: every number the image blocks
// carry is a field of the selected family's contract, published by the lane that draws by it
// (ImageModule::capabilities_block), so the document a client reads and the contract the request parsers
// enforce are the same fields of the same object. A document with no lane in it has no image number to read.
[[nodiscard]] std::string make_capabilities_json(const ServeOptions& options,
                                                std::string_view chat_model_id,
                                                const ImageCapabilities& image);

// infernix-serve's exit status after an Engine-wide failure stopped it, so a launcher can restart
// it; startup and other failures exit with 1.
inline constexpr int kEngineFailureExitStatus = 2;
// How often a listening server checks the Engine for such a failure.
inline constexpr std::chrono::milliseconds kEngineWatchInterval{250};

void write_openai_error(httplib::Response& response, const ApiError& error);
void write_anthropic_error(httplib::Response& response, const ApiError& error,
                           const std::string& request_id);

// cpp-httplib invokes the error handler for every application response with status >= 400. Only
// an empty 413 is its own pre-routing payload-limit rejection; application-authored errors must be
// left untouched. That rejection is also cpp-httplib's own limit on a web form's body, which a JSON body sent without its
// content type meets: a 415 that names the type to send, since the server's limit was not exceeded.
httplib::Server::HandlerResponse handle_unrendered_http_error(const ServeOptions& options,
                                                              const httplib::Request& request,
                                                              httplib::Response& response);

// GET /v1/responses. OpenAI's WebSocket mode for Responses (`response.create` over a GET upgrade) is not served: an
// upgrade is answered 426 with the OpenAI error envelope, which Codex's built-in provider takes as a switch to HTTP for
// the session instead of failing the turn (candidates IJ-02; Ollama answers it so too); any other GET answers 404.
void handle_responses_upgrade(const httplib::Request& request, httplib::Response& response);

[[nodiscard]] bool matches_bearer_credential(std::string_view authorization,
                                             std::string_view api_key) noexcept;

// Anthropic SDKs append /v1/<endpoint> to their base URL, so a client given the OpenAI-style base
// URL that already ends in /v1 requests /v1/v1/<endpoint>. Every API route also answers there:
// api_route_pattern("/messages") matches /v1/messages and /v1/v1/messages without adding a capture
// group, and canonical_api_path maps the doubled form back to the /v1/<endpoint> it names.
[[nodiscard]] std::string api_route_pattern(std::string_view endpoint);
[[nodiscard]] std::string_view canonical_api_path(std::string_view path) noexcept;

// The two picture routes' answer in a process that has no image pipeline is NOT declared here: it is the
// lane's own 503, declared in plugins/image/serve/image_module.h and defined in the lane's openai_images_http.cpp.

// The HTTP server's worker pool (its new_task_queue, owned by the server): a worker for every
// admitted or waiting request and one more, growing to --max-http-clients open connections.
[[nodiscard]] httplib::TaskQueue* new_http_worker_pool(const ServeOptions& options);

class HttpServer {
public:
    // `panel` is the console panel for the session statistics; it is drawn only when enabled by
    // the options and supported by the terminal, and may be null.
    HttpServer(ServeOptions options, std::shared_ptr<spdlog::logger> logger,
               std::shared_ptr<product::TerminalPanel> panel = nullptr);

    // Reserves the configured address before model loading. The service is attached only after its
    // Engine is ready, then listen() enters the blocking accept loop on the already-bound socket.
    bool bind();
    void attach(GenerationBackend& service);

    // The image lane's one attachment. The lane -- its routes, its /health fields, its advertised model id
    // and its capability blocks -- is attached once, at startup, by src/serve/image_startup.cpp; until it
    // is, this server serves no image route at all. Called with the lane that has no pipeline (serve
    // started without --image-artifact, INFERNIX_IMAGE=ON) the routes exist and answer their documented 503
    // image_generation_not_configured, which is the advertised behaviour of a process that cannot draw.
    // Attaching twice is a bug, and says so.
    void attach_image_module(ImageModule& module);

    // The attached lane, or null. The image lane's doors (serve/image_chat_hook.h) are its only readers,
    // and a handler that holds the pointer asks them, never this class's member: an OFF build has the
    // doors, and has nothing behind them.
    [[nodiscard]] ImageModule* image_module() const noexcept { return image_; }

    // The route doors ImageModule::register_routes installs the three image routes through -- its routes,
    // and no other caller. `pattern` is an httplib route pattern in api_route_pattern's form, and the
    // handler runs on the accept thread exactly as a route registered in the server's own table does. The
    // server keeps no image entry in that table, which is the point: an upstream change to the routes
    // below never has to carry an image route, and none of these routes can be added twice by a lane.
    using RouteHandler = std::function<void(const httplib::Request&, httplib::Response&)>;
    void add_post_route(const std::string& pattern, RouteHandler handler);
    void add_get_route(const std::string& pattern, RouteHandler handler);

    // The request log the image lane's witness lines are written to, handed to the lane where it is built
    // (src/serve/image_startup.cpp). A picture a chat request asked for and a picture the route was posted
    // go through one door and land in one file, which is the only way an operator can answer "where is my
    // draw" from the log alone.
    [[nodiscard]] JsonlRequestLog& request_log() noexcept { return request_jsonl_; }

    // Returns once stop() or an Engine-wide failure (engine_failed()) ends the accept loop. True after a
    // stop() even when it came before listen() entered; false only when the socket could not listen.
    bool listen();
    // Whether listen() returned because the Engine failed: it then answers nothing but errors
    // until the process restarts, so the server stops instead of keeping a dead endpoint up.
    [[nodiscard]] bool engine_failed() const noexcept { return engine_failed_.load(); }
    // Closes the listening socket and stops the attached service's Engine, whose queued and
    // running requests then fail, so listen() returns within about one unit of Engine work.
    // Does not block; callable from any thread.
    void stop();

    [[nodiscard]] const std::string& public_model_id() const noexcept { return public_model_id_; }
    // The image resource's public id: the attached lane's answer, and empty on a server with no lane and on
    // a lane with no pipeline -- which is what makes /v1/models list the chat model alone and the capability
    // document report the image surface as absent. The lane owns the reading (the artifact's stem); this is
    // the door the server's own two readers go through.
    [[nodiscard]] std::string image_model_id() const;
    [[nodiscard]] const std::string& instance_id() const noexcept { return request_jsonl_.server_instance_id(); }

private:
    // A generation request from its submission to the Engine to its terminal record; it is listed in
    // live.active (live_requests_) until done() or failure(), or its destruction.
    class RequestLifecycle {
    public:
        RequestLifecycle(HttpServer& owner, RequestLogContext context);
        ~RequestLifecycle();
        RequestLifecycle(const RequestLifecycle&)            = delete;
        RequestLifecycle& operator=(const RequestLifecycle&) = delete;

        // A generation of a response that may run several has returned; a failure after it names it (CompletedGenerations).
        void generated(const GenerationOutcome& outcome);
        void done(const GenerationOutcome& outcome);
        void failure(const RequestFailure& failure);
        // A failure after the request's record (a terminal event or the transfer that did not reach the client):
        // recorded once, so a release after an earlier response failure does not count it again.
        void response_failure(const RequestFailure& failure);
        // The connection's release reported a transfer that did not complete: the request's failure while it has no
        // record, else a response failure (DR-345: the terminal chunk's write can fail after the record).
        void transport_failure(const RequestFailure& failure);

        [[nodiscard]] std::uint64_t request_id() const noexcept { return context_.id; }

    private:
        enum class State : std::uint8_t {
            Pending,
            Done,
            Error,
        };

        [[nodiscard]] bool claim(State terminal) noexcept;

        HttpServer* owner_ = nullptr;
        RequestLogContext context_;
        [[nodiscard]] CompletedGenerations completed() const;

        std::atomic<State> state_{State::Pending};
        std::atomic<bool> response_failed_{false};
        mutable std::mutex completed_mutex_; // the connection's release may report a failure from another thread
        CompletedGenerations completed_;
    };

    [[nodiscard]] std::shared_ptr<RequestLifecycle> begin_request(RequestLogContext context);

    void register_routes();
    // A --causal-scoring server generates nothing: its generation routes (chat completions, Responses, Messages,
    // decide) refuse with 501 generation_not_enabled before anything runs, as /v1/score refuses on a generation
    // server with scoring_not_enabled.
    void require_generation() const;
    void handle_chat_completions(const httplib::Request& req, httplib::Response& res);
    void handle_messages(const httplib::Request& req, httplib::Response& res);
    void handle_count_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_decide(const httplib::Request& req, httplib::Response& res);
    void handle_score(const httplib::Request& req, httplib::Response& res);
    void handle_responses(const httplib::Request& req, httplib::Response& res);
    void handle_response_input_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_response_get(const httplib::Request& req, httplib::Response& res);
    void handle_response_delete(const httplib::Request& req, httplib::Response& res);
    void handle_response_input_items(const httplib::Request& req, httplib::Response& res);
    void handle_response_cancel(const httplib::Request& req, httplib::Response& res);
    void handle_response_compact(const httplib::Request& req, httplib::Response& res);
    void handle_models(const httplib::Request& req, httplib::Response& res) const;
    void handle_model(const httplib::Request& req, httplib::Response& res) const;
    void handle_capabilities(const httplib::Request& req, httplib::Response& res) const;

    // Runs one recorder of a request's record; an exception from it is noted once on stderr and goes no
    // further (a failing log sink must not fail the request or skip the recorders after it).
    void run_recorder(const char* recorder, const std::function<void()>& step) noexcept;
    void record_request_start(const RequestLogContext& context);
    [[nodiscard]] infernix::GenerationSchedulingObserver
    scheduling_observer(std::uint64_t request_id, std::string http_request_id);
    [[nodiscard]] infernix::GenerationFirstTokenObserver first_token_observer();
    // The Engine's progress observations of request `request_id`, into live.active.
    [[nodiscard]] infernix::GenerationProgressObserver progress_observer(std::uint64_t request_id);
    void record_request_rejected(const RequestRejectionLogContext& context);
    void record_request_done(const RequestLogContext& context, const GenerationOutcome& outcome);
    void record_request_failure(const RequestLogContext& context, const RequestFailure& failure,
                                const CompletedGenerations& completed);
    void record_response_failure(std::uint64_t request_id, const RequestFailure& failure);
    void record_throughput(const ThroughputReport& report);
    [[nodiscard]] std::string metrics_json_body() const;
    void run_stats_reporter();
    void stop_stats_reporter();
    void run_engine_watch();
    void stop_engine_watch();

    GenerationBackend* service_ = nullptr;
    ServeOptions options_;
    std::string public_model_id_;
    infernix::ModelMetadata model_metadata_;
    // The artifact's entry file as the server loaded it (its name, size and modification time): /metrics' engine.artifact.
    std::string artifact_identity_;
    // /metrics' engine.serving (serving_settings_json), built when the service attaches.
    std::string serving_settings_;
    // Probed once through the attached service's prompt path (/v1/models chat_template_caps).
    ChatTemplateCaps chat_template_caps_;
    // /v1/decide answer labels, computed from the loaded tokenizer when the service attaches.
    std::vector<DecideLabel> decide_labels_;
    OpenAIResponsesStore openai_responses_store_;
    // The reasoning of the last 4,096 Chat Completions responses that had some, at most 64 MiB of it: with
    // --restore-reasoning to give it back, without it only which answers had reasoning, to count them.
    ReasoningStore reasoning_store_;
    OperationalLog operational_log_;
    JsonlRequestLog request_jsonl_;
    // The image lane, attached once by attach_image_module. The ONLY image state this class keeps: the
    // routes and the /health fields are the lane's, reached through image_module(). The tag's /health
    // carries the lane's fields through append_image_health_fields; the capability route the fork
    // carried (`/v1/capabilities`) is registered here, and publishes the lane's answer through
    // image_capabilities_of.
    ImageModule* image_ = nullptr;
    Metrics metrics_;
    RequestHistory metrics_json_history_;
    // The generation requests in flight (GET /metrics?format=json live.active).
    LiveRequests live_requests_;
    std::unique_ptr<ConsoleStatsPanel> console_stats_;
    httplib::Server server_;
    std::atomic<std::uint64_t> request_seq_{0};
    std::mutex recorder_mutex_;
    std::set<std::string> failed_recorders_;
    std::mutex stats_mutex_;
    std::condition_variable stats_cv_;
    std::thread stats_thread_;
    bool stats_stopping_ = false;
    std::mutex watch_mutex_;
    std::condition_variable watch_cv_;
    std::thread watch_thread_;
    bool watch_stopping_ = false;
    std::atomic<bool> engine_failed_{false};
    std::atomic<bool> stop_requested_{false};
};

} // namespace infernix::serve

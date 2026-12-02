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
#include "serve/openai_images.h" // OpenAIImagesRequest and RequestJson: the image route's own types
#include "serve/request_log.h"
#include "serve/serve_options.h"

#include <httplib.h>

#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <memory>
#include <string>
#include <string_view>
#include <thread>

namespace infernix::serve {

class ImageGenerationService;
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
// left untouched.
httplib::Server::HandlerResponse handle_unrendered_http_error(const ServeOptions& options,
                                                              const httplib::Request& request,
                                                              httplib::Response& response);

[[nodiscard]] bool matches_bearer_credential(std::string_view authorization,
                                             std::string_view api_key) noexcept;

// GET /v1/capabilities: what this process actually serves. The OpenAI model object has no capability
// field, so a client that needs to know whether an image route exists (and under which id) asks here.
// This is a documented Infernix extension, not an OpenAI or Anthropic object; clients are free to
// ignore it. `image_model_id` is empty when the image pipeline is not attached, which reports the
// image surface as absent rather than as an endpoint that always answers 503.
// `constants` is the selected family's advertised contract, and it is what the image blocks publish
// their limits from -- the document has no image number of its own. It is threaded in from the caller
// that owns the family (HttpServer, from the attached image service), never chosen here: a caller with
// no image lane passes an id that is empty, and then no block reads a number at all.
[[nodiscard]] std::string make_capabilities_json(
    const ServeOptions& options, std::string_view chat_model_id, std::string_view image_model_id,
    const infernix::image::FamilyConstants& constants);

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
void write_image_not_configured(httplib::Response& res, std::string_view route,
                                JsonlRequestLog& log);

// Anthropic SDKs append /v1/<endpoint> to their base URL, so a client given the OpenAI-style base
// URL that already ends in /v1 requests /v1/v1/<endpoint>. Every API route also answers there:
// api_route_pattern("/messages") matches /v1/messages and /v1/v1/messages without adding a capture
// group, and canonical_api_path maps the doubled form back to the /v1/<endpoint> it names.
[[nodiscard]] std::string api_route_pattern(std::string_view endpoint);
[[nodiscard]] std::string_view canonical_api_path(std::string_view path) noexcept;

class HttpServer {
public:
    // `panel` is the console panel for the session statistics; it is drawn only when enabled by
    // the options and supported by the terminal, and may be null.
    HttpServer(ServeOptions options, std::shared_ptr<spdlog::logger> logger,
               std::shared_ptr<product::TerminalPanel> panel = nullptr);

    // Reserves the configured address before model loading. The service is attached only after its
    // Engine is ready, then listen() enters the blocking accept loop on the already-bound socket.
    bool bind();
    void attach(GenerationService& service);
    // The synchronous image route serves 503 image_generation_not_configured until this is called
    // (serve started without --image-artifact, or the pipeline is still incomplete). The attached
    // service is also where this server's advertised image limits come from: it was built with the
    // selected family's contract, and attach_images is the one moment that contract is known.
    void attach_images(ImageGenerationService& images);

    // The contract attach_images took in with the service: the selected family's advertised limits, as
    // /v1/capabilities publishes them and as the chat tool's schema quotes them to the model. A server
    // that attached no image service has no family, so this is an all-zero contract -- which nothing
    // reads, because with no image model every block that quotes a limit is the null block -- and no
    // family is ever chosen on a server's behalf.
    [[nodiscard]] const infernix::image::FamilyConstants& family_constants() const noexcept {
        static const infernix::image::FamilyConstants k_no_family{};
        return family_constants_ != nullptr ? *family_constants_ : k_no_family;
    }
    // Returns once stop() or an Engine-wide failure (engine_failed()) ends the accept loop.
    bool listen();
    // Whether listen() returned because the Engine failed: it then answers nothing but errors
    // until the process restarts, so the server stops instead of keeping a dead endpoint up.
    [[nodiscard]] bool engine_failed() const noexcept { return engine_failed_.load(); }
    // Closes the listening socket and stops the attached service's Engine, whose queued and
    // running requests then fail, so listen() returns within about one unit of Engine work.
    // Does not block; callable from any thread.
    void stop();

    [[nodiscard]] const std::string& public_model_id() const noexcept { return public_model_id_; }
    // The image resource's public id, or empty while no image pipeline is attached.
    [[nodiscard]] std::string image_model_id() const;

private:
    class RequestLifecycle {
    public:
        RequestLifecycle(HttpServer& owner, RequestLogContext context);

        void done(const GenerationOutcome& outcome);
        void failure(const RequestFailure& failure);
        void response_failure(const RequestFailure& failure);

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
        std::atomic<State> state_{State::Pending};
    };

    [[nodiscard]] std::shared_ptr<RequestLifecycle> begin_request(RequestLogContext context);

    void register_routes();
    void handle_chat_completions(const httplib::Request& req, httplib::Response& res);
    void handle_images_generations(const httplib::Request& req, httplib::Response& res);
    // POST /v1/images/edits: the same request as generations, and the one rule that a reference is
    // required. Accepts application/json and multipart/form-data.
    void handle_images_edits(const httplib::Request& req, httplib::Response& res);
    // The two image routes, which differ only in require_reference -- everything else (parse order,
    // the model gate, the 503 until attach_images, the response) is shared by construction.
    void handle_images(const httplib::Request& req, httplib::Response& res, bool require_reference);
    // THE door to a picture, and the one place one is written down. Both callers come through it -- the
    // images route, and the hidden chat tool each protocol runs through its own generator -- so a draw
    // is recorded exactly once whoever paid for it, and the line says which door it came in by. Before
    // this existed an operator could not look up a refused draw at all: the request log recorded chat
    // generations only, so the client's model was the only witness left, and it invented a cause.
    // Throws whatever the service threw, after recording it: this is a witness, not a gatekeeper.
    [[nodiscard]] RequestJson run_image_job(const OpenAIImagesRequest& request,
                                            std::string_view artifact_url_base,
                                            std::string_view source, std::string_view protocol,
                                            std::string correlation = {});
    void handle_messages(const httplib::Request& req, httplib::Response& res);
    void handle_count_tokens(const httplib::Request& req, httplib::Response& res);
    void handle_decide(const httplib::Request& req, httplib::Response& res);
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
    void handle_image_artifact(const httplib::Request& req, httplib::Response& res) const;

    void record_request_start(const RequestLogContext& context);
    [[nodiscard]] infernix::GenerationSchedulingObserver
    scheduling_observer(std::uint64_t request_id, std::string http_request_id);
    [[nodiscard]] infernix::GenerationFirstTokenObserver first_token_observer();
    void record_request_rejected(const RequestRejectionLogContext& context);
    void record_request_done(const RequestLogContext& context, const GenerationOutcome& outcome);
    void record_request_failure(const RequestLogContext& context, const RequestFailure& failure);
    void record_response_failure(std::uint64_t request_id, const RequestFailure& failure);
    void record_throughput(const ThroughputReport& report);
    [[nodiscard]] std::string metrics_json_body() const;
    void run_stats_reporter();
    void stop_stats_reporter();
    void run_engine_watch();
    void stop_engine_watch();

    GenerationService* service_ = nullptr;
    ImageGenerationService* images_ = nullptr;
    // The attached service's family contract, set by attach_images from the service that owns it. A
    // pointer to a member of that service, which outlives the server's routes by construction: the lane
    // is attached once at startup and the service is never destroyed under a running server.
    const infernix::image::FamilyConstants* family_constants_ = nullptr;
    ServeOptions options_;
    std::string public_model_id_;
    infernix::ModelMetadata model_metadata_;
    // Probed once through the attached service's prompt path (/v1/models chat_template_caps).
    ChatTemplateCaps chat_template_caps_;
    // /v1/decide answer labels, computed from the loaded tokenizer when the service attaches.
    std::vector<DecideLabel> decide_labels_;
    OpenAIResponsesStore openai_responses_store_;
    // --restore-tool-reasoning: the last 4,096 tool-calling Chat Completions responses' reasoning, at most
    // 64 MiB of it.
    ReasoningStore reasoning_store_{4096, 64U << 20};
    OperationalLog operational_log_;
    JsonlRequestLog request_jsonl_;
    Metrics metrics_;
    RequestHistory metrics_json_history_;
    std::unique_ptr<ConsoleStatsPanel> console_stats_;
    httplib::Server server_;
    std::atomic<std::uint64_t> request_seq_{0};
    std::mutex stats_mutex_;
    std::condition_variable stats_cv_;
    std::thread stats_thread_;
    bool stats_stopping_ = false;
    std::mutex watch_mutex_;
    std::condition_variable watch_cv_;
    std::thread watch_thread_;
    bool watch_stopping_ = false;
    std::atomic<bool> engine_failed_{false};
};

} // namespace infernix::serve

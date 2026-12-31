// The image lane's whole footprint on the HTTP server, qualified as one object: the routes it registers,
// the 503 a process with no pipeline answers with, the busy fields /health carries, the model id /v1/models
// lists, the blocks /v1/capabilities publishes, the tool a chat request is offered, the rounds a chat answer
// wants, and the URL the answer has to quote. Every one of those is a claim the server makes about pictures,
// and none of them is the server's to make: they belong to the lane, which attaches once through
// ImageModule. This suite is the contract of that one attach point.
// IMAGE_MODULE_TEST: PASS
#include "image/serve/image_module.h"

#include "image/fake_family.h"
#include "infernix/image/family.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/image_generation_service.h"
#include "serve/image_job_store.h"
#include "serve/openai_images.h"
#include "serve/request_json.h"
#include "serve/request_log.h"
#include "serve/serve_options.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <regex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace infernix::serve;
using Json = nlohmann::json;

int failures = 0;

// The suite's own counter, the shape every host suite in this tree uses: it prints the claim and returns
// what it cost, so a case reads as `failures += check(...)` and the verdict line is one sum. The sum is the
// rule -- a printed claim that is never added up is a case that cannot fail, and the suite's PASS would not
// know. nodiscard is what makes writing one without the sum visible: MSVC answers a bare check() with
// warning C4834 (measured against this tree's flags), and every call site in this file is counted, so the
// warning has nothing left to fire on.
[[nodiscard]] int check(bool ok, const std::string& what) {
    std::cout << (ok ? "ok: " : "FAIL: ") << what << '\n' << std::flush;
    return ok ? 0 : 1;
}

// The contract the module's whole surface is measured against: the shipped family's own fields, read from
// the family that ships them. The advertised document, the injected schema and the route's parser all quote
// this one object, so a module that published a number of its own stops matching here.
[[nodiscard]] const infernix::image::FamilyConstants& family() {
    return infernix::image::qwen_image_2_1_family().constants;
}

// The options of a process that was given a picture artifact. The artifact path is the deployment's own
// shape: the advertised image model id is that file's stem, so the id this suite expects is read off it.
constexpr std::string_view kArtifact = "models/Qwen-Image-2.1-FP8-v5.infernix";

[[nodiscard]] ServeOptions lane_options(bool configured) {
    ServeOptions options;
    options.enable_vision = true;
    if (configured) {
        options.image_artifact_path      = std::string(kArtifact);
        options.image_text_processor_path = "models/processor";
    }
    return options;
}

// The yield the service is built with. Nothing in this suite draws: every case that reaches the service
// refuses at prepare (below), which is before the card is asked for anything. The runner is non-null
// because that is what a configured pipeline is: ImageGenerationService::is_configured() reads it, and the
// module's advertised id reads is_configured(), so an absent runner is the no-pipeline state, not a
// configured one with a stub.
class StubRunner final : public ImageInterludeRunner {
public:
    [[nodiscard]] bool supports_interlude() const noexcept override { return true; }
    [[nodiscard]] bool is_available() const noexcept override { return true; }
    [[nodiscard]] Fit probe(std::uint64_t, std::uint64_t) override {
        return Fit{.fits = true, .freed_bytes_expected = 1ULL << 30};
    }
    std::uint64_t run(std::uint64_t, std::uint64_t,
                      const std::function<bool(const infernix::ImageInterludeContext&)>&,
                      std::uint64_t) override {
        return 0;
    }
};

// One request's picture call, in the shape the model answers with: the round detector reads the call's
// name, and the rounds hand its arguments to the route's own parser.
[[nodiscard]] GenerationOutcome image_call_outcome(std::string arguments) {
    GenerationOutcome outcome;
    outcome.text          = "let me draw that";
    outcome.finish_reason = infernix::FinishReason::StopToken;
    outcome.tool_calls.push_back(infernix::GeneratedToolCall{
        .name           = std::string(kChatImageToolName),
        .arguments_json = std::move(arguments),
    });
    return outcome;
}

[[nodiscard]] GenerationOutcome prose_outcome(std::string text) {
    GenerationOutcome outcome;
    outcome.text          = std::move(text);
    outcome.finish_reason = infernix::FinishReason::StopToken;
    return outcome;
}

// The captures a path handler is handed: the router matches the path against the pattern it registered and
// leaves the result in `req.matches`, which the artifact route reads the id from (matches[1]). Called
// directly, the case has to run the same match itself, over the very pattern
// ImageModule::register_routes registers the route under.
void give_route_captures(httplib::Request& request) {
    static const std::regex kArtifactPattern(api_route_pattern(R"(/images/([^/]+))"));
    std::regex_match(request.path, request.matches, kArtifactPattern);
}

[[nodiscard]] httplib::Request json_request(std::string path, std::string body) {
    httplib::Request request;
    request.path                 = std::move(path);
    request.body                 = std::move(body);
    request.method = "POST";
    request.set_header("Content-Type", "application/json");
    return request;
}

// A request log the case can read back. The file is wiped BEFORE the log opens it: a log left in the
// temp directory by an earlier run would otherwise sit at the front of the file this case reads, and the
// case would be judging records it did not write. The file is closed by the scope's end, and Windows
// refuses a remove while a handle is open, so the caller deletes it after the scope.
[[nodiscard]] std::filesystem::path fresh_log_path(const std::string& name) {
    const std::filesystem::path path = std::filesystem::temp_directory_path() / name;
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
    return path;
}

class ScopedLog {
public:
    explicit ScopedLog(std::string name)
        : path_(fresh_log_path(name)), log_(path_.string()) {}
    ~ScopedLog() {
        std::error_code ignored;
        std::filesystem::remove(path_, ignored);
    }
    ScopedLog(const ScopedLog&)            = delete;
    ScopedLog& operator=(const ScopedLog&) = delete;

    [[nodiscard]] JsonlRequestLog& log() { return log_; }
    [[nodiscard]] std::string first_line() const {
        std::ifstream lines(path_);
        std::string line;
        std::getline(lines, line);
        return line;
    }
    // The record a case just wrote. The log is append-only, so the newest line is the one the case caused,
    // whatever the cases before it in the same function left behind.
    [[nodiscard]] std::string last_line() const {
        std::ifstream lines(path_);
        std::string line;
        std::string newest;
        while (std::getline(lines, line)) {
            if (!line.empty()) { newest = line; }
        }
        return newest;
    }

private:
    std::filesystem::path path_;
    JsonlRequestLog log_;
};

// The module over a pipeline that answers from the fake family, refusing every prepare with the family's
// own words before it asks a seam anything: the route's witness record, the refusal mapping and the
// attempt records are the lane's, and all of them are reached without a card, an artifact or a device.
class ConfiguredLane {
public:
    explicit ConfiguredLane(const ServeOptions& options, JsonlRequestLog& log)
        : store_(64, 256ULL << 20),
          service_(ImageGenerationService::Dependencies{
              std::make_unique<StubRunner>(), store_, fake_family::family(), nullptr, nullptr}),
          module_(service_, options, log) {
        fake_family::state().seams.prepare        = &fake_family::default_prepare;
        fake_family::state().seams.refuse_prepare = infernix::image::PreparedJobFailure{
            infernix::image::PrepareRefusal::PromptTooLong, "the lane refused this canvas"};
    }

    [[nodiscard]] ImageModule& module() { return module_; }
    [[nodiscard]] ImageJobStore& store() { return store_; }
    // The service behind the lane, for the case that has to put a real job inside it: the busy fields
    // /health reports are the service's, and a case that only asks the module cannot open one.
    [[nodiscard]] ImageGenerationService& service() { return service_; }

private:
    ImageJobStore store_;
    ImageGenerationService service_;
    ImageModule module_;
};

// The lane's /health fields as the socket's reader received them, through the routes the server registers
// itself. The two lane-shape cases below used to call ImageModule::append_health_fields directly, which is
// the lane's own door and not the server's: the fields reach a client only via
// append_image_health_fields (src/serve/image_chat_hook.cpp:91), called from the /health handler
// (src/serve/http_server.cpp:627), and a handler that stopped asking its attached lane left a direct call
// green with the fields gone from the answer a supervisor reads. Defined below, where WireServer is.
void check_health_fields_on_the_wire(ImageModule& module, const ServeOptions& options,
                                     const std::string& label, bool expect_fields);

// The lane's own answer for a process with NO pipeline: the routes exist and refuse, the document says
// there is no image model, /health promises no busy fields, and no chat request is offered a tool.
void test_the_lane_without_a_pipeline() {
    ScopedLog log("infernix_task4_module_no_pipeline.jsonl");
    const ServeOptions options = lane_options(/*configured=*/false);
    ImageModule module(options, log.log());

    failures += check(!module.draws_pictures() && module.advertised_model_id().empty(),
                      "a process with no pipeline draws nothing and advertises no image model");

    GenerationRequest request;
    module.decorate_chat_request(request);
    failures += check(request.tools.empty(), "a chat request is offered no image tool");
    failures += check(!module.wants_image_round(image_call_outcome(R"({"prompt":"a"})")),
                      "an answer made of the server's own image calls owes no round to a lane that has no pipeline");

    check_health_fields_on_the_wire(module, options,
                                    "/health promises no picture queue this process does not have",
                                    /*expect_fields=*/false);

    const ImageCapabilities capabilities = module.capabilities_block();
    failures += check(capabilities.lane_present && capabilities.model_id.empty() &&
                          capabilities.image_generation.is_null() && capabilities.image_edit.is_null(),
                      "the document reports the image surface as absent, not as an endpoint that always 503s");
    const Json document = Json::parse(
        make_capabilities_json(options, "chat-model", capabilities));
    failures += check(document.contains("image_generation") && document.at("image_generation").is_null() &&
                          document.contains("image_edit") && document.at("image_edit").is_null() &&
                          document.at("endpoints").at("images_generations") == "/v1/images/generations" &&
                          document.at("endpoints").at("images_edits") == "/v1/images/edits",
                      "the plain document carries the two null blocks and names the two routes it has");

    // The route's FIRST answer, before the body is parsed: the documented 503, on every body, and the
    // operator's record of it. This is the advertised runtime contract of a serve started without
    // --image-artifact, and the module is what answers it now.
    // Each route is called the way register_routes installs it: the edits handler is the one with
    // require_reference, and that flag -- not the path -- is what names the route in the record.
    for (const auto& [route, require_reference] :
         std::vector<std::pair<const char*, bool>>{{"/v1/images/generations", false},
                                                   {"/v1/images/edits", true}}) {
        httplib::Request request  = json_request(route, R"({"model":"nope","prompt":"a","size":"0x0"})");
        httplib::Response response;
        module.handle_images(request, response, require_reference, "chat-model");
        const Json answer = Json::parse(response.body, nullptr, false);
        failures += check(response.status == 503 && !answer.is_discarded() &&
                              answer.at("error").at("code") == "image_generation_not_configured" &&
                              answer.at("error").at("message") ==
                                  "the image pipeline is not configured",
                          std::string(route) +
                              " answers the documented 503 to any body: no parse, no model gate, no crash");
    }
    // The newest line is the edits route's own record (the loop above wrote the generations one first):
    // each route witnesses its own refusal under its own name, and neither is a copy of the other.
    const Json record = Json::parse(log.last_line(), nullptr, false);
    failures += check(!record.is_discarded() && record.at("source") == "images_route" &&
                          record.at("protocol") == "/v1/images/edits" &&
                          record.at("outcome") == "not_configured" &&
                          record.at("stage") == "configured" &&
                          record.at("error").at("code") == "image_generation_not_configured" &&
                          record.at("error").at("status") == 503 &&
                          record.at("model").get<std::string>().empty(),
                      "the record of the unconfigured refusal names the route and no request facts, because "
                      "no parser ran to settle any");
    const Json first_record = Json::parse(log.first_line(), nullptr, false);
    failures += check(!first_record.is_discarded() &&
                          first_record.at("protocol") == "/v1/images/generations" &&
                          first_record.at("outcome") == "not_configured",
                      "the generations route wrote its own record, before the edits route wrote its");

    HttpServer server(options, nullptr);
    failures += check(module.register_routes(server).empty(),
                      "registering the routes of a lane with no pipeline advertises no model id");
}

// The lane over a configured pipeline: the four sites that used to sit in the server's own file, answered
// by the module, and the route's parse refusals recorded the way the operator reads them.
void test_the_lane_with_a_pipeline() {
    ScopedLog log("infernix_task4_module_configured.jsonl");
    const ServeOptions options  = lane_options(/*configured=*/true);
    ConfiguredLane lane(options, log.log());
    ImageModule& module = lane.module();

    failures += check(module.draws_pictures() &&
                          module.advertised_model_id() == "Qwen-Image-2.1-FP8-v5",
                      "the advertised image model id is the artifact's own name");

    GenerationRequest request;
    module.decorate_chat_request(request);
    failures += check(request.tools.size() == 1 && request.tools[0].name == kChatImageToolName &&
                          request.tools[0].input_schema_json.find(
                              std::to_string(family().joint_max_tokens)) != std::string::npos,
                      "every chat request is offered the tool, sized against the family's ceiling");

    GenerationRequest pinned;
    pinned.tool_choice.mode = ToolChoiceMode::None;
    module.decorate_chat_request(pinned);
    failures += check(pinned.tools.empty(), "a client that switched tools off is not given the hidden one");

    failures += check(!module.wants_image_round(prose_outcome("in words")),
                      "an answer in prose is not a picture round");
    failures += check(module.wants_image_round(image_call_outcome(R"({"prompt":"a"})")),
                      "an answer made of nothing but the server's own image calls is one");

    check_health_fields_on_the_wire(
        module, options,
        "/health carries the two busy fields a supervisor needs to tell a draw from a hang",
        /*expect_fields=*/true);

    failures += check(module.progress_note().empty() && module.watch_progress() == nullptr,
                      "with no job in flight the stream has nothing to say and the watchdog nothing to measure");

    const ImageCapabilities capabilities = module.capabilities_block();
    // The numbers are read out of the document as the integers the contract holds them in: a json == int
    // comparison is an overload set the compiler will not resolve for a uint32_t, and the point of the
    // check is the value, not the type dance.
    const auto number = [](const Json& node) { return node.get<std::uint64_t>(); };
    failures += check(capabilities.lane_present &&
                          capabilities.model_id == "Qwen-Image-2.1-FP8-v5" &&
                          number(capabilities.image_generation.at("dimensions").at("min")) ==
                              family().minimum_dimension &&
                          number(capabilities.image_generation.at("dimensions").at("max")) ==
                              family().maximum_dimension &&
                          number(capabilities.image_generation.at("steps").at("max")) ==
                              family().maximum_steps &&
                          number(capabilities.image_generation.at("canvas").at("joint_sequence")
                                         .at("ceiling_tokens")) == family().joint_max_tokens &&
                          capabilities.image_generation.at("chat_tool").get<std::string>() ==
                              std::string(kChatImageToolName) &&
                          number(capabilities.image_edit.at("reference_max")) ==
                              family().maximum_references,
                      "the document publishes the family's limits and the id the routes take");
    // The enhancer field is the deployment's, read off the options the lane was built with.
    failures += check(capabilities.image_edit.at("prompt_enhancer").at("available") == false &&
                          capabilities.image_edit.at("prompt_enhancer").at("model") ==
                              std::string(family().prompt_enhancer_model),
                      "the prompt enhancer block reports the deployment and names the family's rewriter");

    // The route's own refusals, recorded because a refusal the operator cannot look up is the one the
    // user asks about: a canvas the parser will not take leaves no trace at all.
    httplib::Request bad_size =
        json_request("/v1/images/generations",
                     R"({"model":"Qwen-Image-2.1-FP8-v5","prompt":"a","size":"500x500"})");
    httplib::Response refused;
    module.handle_images(bad_size, refused, /*require_reference=*/false, "chat-model");
    failures += check(refused.status == 400 &&
                          Json::parse(refused.body).at("error").at("code") == "image_size_invalid",
                      "the route's parser refuses a canvas off the family's grid, with the family's grid");
    const Json parse_record = Json::parse(log.first_line(), nullptr, false);
    failures += check(!parse_record.is_discarded() && parse_record.at("source") == "images_route" &&
                          parse_record.at("stage") == "parse" &&
                          parse_record.at("outcome") == "refused" &&
                          parse_record.at("error").at("code") == "image_size_invalid",
                      "the parse refusal is written to the operator's log with the route's own code");

    httplib::Request wrong_model =
        json_request("/v1/images/generations", R"({"model":"somebody-else","prompt":"a"})");
    httplib::Response unknown;
    module.handle_images(wrong_model, unknown, /*require_reference=*/false, "chat-model");
    // The shipped contract, docs/serving.md's --any-model-name row: a name this process is not is 404
    // model_not_found -- the same answer the chat routes give, from the same validator.
    failures += check(unknown.status == 404 &&
                          Json::parse(unknown.body).at("error").at("code") == "model_not_found",
                      "the model gate takes the image resource's own id and the chat id, and no other");

    httplib::Request good =
        json_request("/v1/images/generations",
                     R"({"model":"Qwen-Image-2.1-FP8-v5","prompt":"a","size":"1024x1024","steps":30})");
    httplib::Response drawn;
    module.handle_images(good, drawn, /*require_reference=*/false, "chat-model");
    const Json witness = Json::parse(log.last_line(), nullptr, false);
    failures += check(drawn.status == 400 &&
                          Json::parse(drawn.body).at("error").at("code") == "image_prompt_too_long" &&
                          !witness.is_discarded() && witness.at("source") == "images_route" &&
                          witness.at("stage") == "service" &&
                          witness.at("model") == "Qwen-Image-2.1-FP8-v5" &&
                          witness.at("params").at("size") == "1024x1024" &&
                          witness.at("params").at("steps") == 30,
                      "a draw the service refused is witnessed with the request the parser settled, the "
                      "lane's code and the status the client was given");

    // GET /v1/images/<id>: the picture file this server wrote, and nothing else.
    std::error_code ignored;
    std::filesystem::create_directories("images", ignored);
    const std::string picture = "img-1000-1";
    {
        std::ofstream file(std::filesystem::path("images") / (picture + ".png"),
                           std::ios::binary | std::ios::trunc);
        file << "png-bytes";
    }
    httplib::Request file_request;
    file_request.path   = "/v1/images/" + picture;
    give_route_captures(file_request);
    httplib::Response file_response;
    module.handle_image_artifact(file_request, file_response);
    // The served picture is the bytes, the picture's own type and the no-store a client must honor; the
    // 200 belongs to the router, which writes it when a handler returns a body, so the handler's own
    // answer is "no error status set" -- a refusal here and below sets its status itself.
    failures += check((file_response.status == -1 || file_response.status == 200) &&
                          file_response.body == "png-bytes" &&
                          file_response.get_header_value("Content-Type") == "image/png" &&
                          file_response.get_header_value("Cache-Control") == "no-store",
                      "the artifact route serves the picture this server drew, uncached");
    httplib::Request missing;
    missing.path   = "/v1/images/img-2000-9";
    give_route_captures(missing);
    httplib::Response missing_response;
    module.handle_image_artifact(missing, missing_response);
    failures += check(missing_response.status == 404 &&
                          Json::parse(missing_response.body).at("error").at("code") == "image_not_found",
                      "a name with no picture and no job is the 404 that says polling it will not help");
    std::filesystem::remove(std::filesystem::path("images") / (picture + ".png"), ignored);

    // The answer must carry the picture: any URL it does not quote is appended, and one it already
    // quotes is not written twice.
    ChatImageRounds rounds;
    rounds.urls = {"http://127.0.0.1:8888/v1/images/img-1000-1"};
    // The suffix is the markdown the three protocols all render: the URL, as an image, once. An answer
    // that already carries the URL is left exactly as it is -- no second copy of the picture.
    const std::string url = rounds.urls.front();
    failures += check(module.missing_url_suffix("here it is", rounds) ==
                          "\n\n![generated image](" + url + ")" &&
                          module.missing_url_suffix("here: the picture at " + url, rounds).empty(),
                      "the answer is given the URL it left out, once");

    HttpServer server(options, nullptr);
    failures += check(module.register_routes(server) == "Qwen-Image-2.1-FP8-v5",
                      "one register_routes call installs the lane and returns the id the server advertises");
}

// The rounds are the handler's call, and the lane's work: the module runs the pictures through the route's
// own parser and returns one answer that carries every URL, with one attempt record per call.
void test_the_rounds_run_through_the_module() {
    ScopedLog log("infernix_task4_module_rounds.jsonl");
    const ServeOptions options  = lane_options(/*configured=*/true);
    ConfiguredLane lane(options, log.log());

    GenerationRequest request;
    request.messages.push_back(ChatTurn{.role = infernix::ChatRole::User});
    ChatImageRounds rounds = lane.module().run_image_rounds(
        request, image_call_outcome(R"({"prompt":"a cat","size":"1024x1024"})"),
        [] { return prose_outcome("the cat is done"); },
        "http://127.0.0.1:8888/v1/images/", "openai_chat", "42");

    // One round: the call ran, the lane refused the draw (so no picture and no URL), the attempt was
    // recorded, and the client's answer is EVERYTHING the request said -- the round's own words plus the
    // next answer's, in the order they came, because a streaming client may have seen the first already.
    failures += check(rounds.rounds == 1 && rounds.generations == 0 && rounds.urls.empty() &&
                          rounds.attempts.size() == 1 &&
                          rounds.answer.text == "let me draw thatthe cat is done",
                      "the round ran, the refused draw is recorded, and the answer is the next one");
    failures += check(!rounds.attempts[0].outcome.empty() &&
                          rounds.attempts[0].tool_call_id == "infernix_img_0" &&
                          rounds.attempts[0].size == "1024x1024" &&
                          rounds.attempts[0].canvas_set,
                      "the attempt is the route's own reading of the call, not the model's words");
    const Json record = Json::parse(log.first_line(), nullptr, false);
    failures += check(!record.is_discarded() && record.at("source") == "chat_tool" &&
                          record.at("protocol") == "openai_chat" && record.at("correlation") == "42",
                      "a picture a chat request asked for is witnessed under the chat door, on the "
                      "protocol that asked, with the request's own correlation id");
}

// An operator's question DURING a draw is "what is on the device right now", and the file answered it only
// after the fact: every image_job row is written on a terminal path (openai_images_http.cpp:231, :243, :251),
// so a serve that dies mid-draw leaves no record of the canvas it was drawing. Measured 2026-12-31 on the
// 11:16 crash: the crashing instance had no image_job row at all, and the ask was unrecoverable. A row at the
// start makes the in-flight draw readable while it runs, and the terminal row stays its twin: same record,
// same ask, and the fields only an ending can fill (outcome, stage, code, duration_ms, job_id).
void test_a_draw_in_flight_leaves_a_start_row() {
    ScopedLog log("infernix_task_start_row.jsonl");
    const ServeOptions options = lane_options(/*configured=*/true);
    ConfiguredLane lane(options, log.log());

    // Parked inside the family's prepare, past the route's parser and past the service's busy guard: the
    // shape a real draw has for the whole seconds the pipeline holds it.
    std::mutex mutex;
    std::condition_variable condition;
    bool parked   = false;
    bool released = false;
    fake_family::state().seams.prepare =
        [&](const infernix::image::PreparedJobRequest&)
        -> std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> {
        std::unique_lock lock(mutex);
        parked = true;
        condition.notify_all();
        condition.wait(lock, [&] { return released; });
        return std::unexpected(infernix::image::PreparedJobFailure{
            infernix::image::PrepareRefusal::PromptTooLong, "the lane refused this canvas"});
    };

    httplib::Response drawn;
    std::thread worker([&] {
        const httplib::Request request = json_request(
            "/v1/images/generations",
            R"({"model":"Qwen-Image-2.1-FP8-v5","prompt":"a lighthouse at dusk","size":"1024x1024","steps":30})");
        lane.module().handle_images(request, drawn, /*require_reference=*/false, "chat-model");
    });

    Json started;
    {
        std::unique_lock lock(mutex);
        const bool in_flight = condition.wait_for(lock, std::chrono::seconds(10), [&] { return parked; });
        lock.unlock();
        started = Json::parse(in_flight ? log.last_line() : std::string(), nullptr, false);
        released = true;
    }
    condition.notify_all();
    worker.join();
    fake_family::state().seams.prepare = &fake_family::default_prepare;

    // No duration_ms, no job_id, no error half: the row testifies to an ask the server accepted, and to
    // nothing about an ending it has not seen.
    failures += check(!started.is_discarded() && started.at("event") == "image_job" &&
                          started.at("outcome") == "started" &&
                          started.at("source") == "images_route" &&
                          started.at("model") == "Qwen-Image-2.1-FP8-v5" &&
                          started.at("params").at("size") == "1024x1024" &&
                          started.at("params").at("steps") == 30 &&
                          !started.contains("duration_ms") && !started.contains("job_id") &&
                          !started.contains("error") && !started.contains("stage"),
                      "a draw the pipeline is holding is in the file before it ends, with the ask it was given");

    const Json terminal = Json::parse(log.last_line(), nullptr, false);
    failures += check(drawn.status == 400 && !terminal.is_discarded() &&
                          terminal.at("outcome") == "refused" && terminal.at("stage") == "service" &&
                          terminal.at("params").at("size") == "1024x1024",
                      "and the draw's own row still closes it, with the same ask in it");
}

// The chat model behind the server, in the one shape a keepalive needs: available, and silent about
// everything else. Its bodies are copied from the loopback harness (tests/http_loopback_harness.h),
// which this suite cannot include: the harness pulls <spdlog/logger.h>, and this target does not carry
// spdlog's include directory (measured: C1083 on harness line 9 when it was included). The harness's own
// contract is that a test supplies run(), and the one case here that reaches generation is the image
// lane's, which is driven through the service, never through this backend.
class HealthBackend final : public GenerationBackend {
public:
    [[nodiscard]] const infernix::EngineOptions& engine_options() const override { return engine_options_; }

    [[nodiscard]] infernix::LoadSummary load_summary() const override {
        infernix::LoadSummary summary;
        summary.model_name = "chat-model";
        return summary;
    }

    [[nodiscard]] infernix::ModelMetadata model_metadata() const override { return {}; }

    [[nodiscard]] infernix::MemorySummary memory_summary() const override { return {}; }

    [[nodiscard]] infernix::RuntimeStats runtime_stats() const override { return {}; }

    void reset_execution_maxima() noexcept override {}

    [[nodiscard]] bool is_available() const override { return true; }

    [[nodiscard]] bool has_failed() const override { return false; }

    [[nodiscard]] infernix::ModelSamplingDefaults sampling_defaults() const override { return {}; }

    [[nodiscard]] std::vector<infernix::TokenId> tokenize_text(std::string_view) const override { return {}; }

    [[nodiscard]] PreparedRequest prepare(const GenerationRequest&, GenerationConsumerMode,
                                         infernix::GenerationObservationOptions,
                                         std::function<bool()>) const override {
        PreparedRequest prepared;
        prepared.prompt_tokens = 8;
        return prepared;
    }

    [[nodiscard]] PreparedRequest prepare_continuation(const GenerationRequest&, GenerationConsumerMode,
                                                      infernix::GenerationObservationOptions,
                                                      std::function<bool()>) const override {
        throw std::logic_error("the keepalive never continues a generation");
    }

    GenerationOutcome run(PreparedRequest&, const StreamSink*, std::function<bool()>) override {
        throw std::logic_error("the keepalive never asks the model to generate");
    }

    [[nodiscard]] int count_prompt_tokens(const GenerationRequest&, std::function<bool()>) const override {
        return 8;
    }

    bool admit(PreparedRequest&, std::function<bool()>,
               std::chrono::steady_clock::time_point) const override {
        return true;
    }

    void stop() noexcept override {}

private:
    infernix::EngineOptions engine_options_;
};

// A server on a real loopback socket: the routes the server registers itself, a backend that answers, and
// a client that asks over TCP. The lane is attached before start(), so no handler thread ever reads the
// attachment while it is being made -- the same order src/serve/image_startup.cpp uses, and the reason the
// /health handler can read `image_` with no lock.
class WireServer {
public:
    struct HealthAnswer {
        int status = 0;
        Json body  = Json();
    };

    explicit WireServer(const ServeOptions& options) : port_(reserve_loopback_port()) {
        ServeOptions served            = options;
        served.host                    = "127.0.0.1";
        served.port                    = port_;
        served.log_stats_interval_ms   = 0;
        served.log_stats_panel         = false;
        // The nullptr logger is the one this file already builds its two plain servers with: the server
        // keeps the pointer and writes nothing when it is empty.
        server_ = std::make_unique<HttpServer>(served, nullptr);
        if (port_ <= 0 || !server_->bind()) {
            throw std::runtime_error("the test server could not bind a loopback port");
        }
        server_->attach(backend_);
        client_ = std::make_unique<httplib::Client>("127.0.0.1", port_);
        client_->set_connection_timeout(std::chrono::seconds(10));
        client_->set_read_timeout(std::chrono::seconds(10));
    }

    ~WireServer() {
        server_->stop();
        if (listener_.joinable()) { listener_.join(); }
    }
    WireServer(const WireServer&)            = delete;
    WireServer& operator=(const WireServer&) = delete;

    void attach_lane(ImageModule& module) { server_->attach_image_module(module); }
    void start() { listener_ = std::thread([this] { (void)server_->listen(); }); }

    // GET /health, as the socket's reader received it. A connection that never answered is the case's own
    // failure and not a state of the lane, so it is reported as a zero status the checks below refuse.
    [[nodiscard]] HealthAnswer health() const {
        const auto response = client_->Get("/health");
        if (!response) { return HealthAnswer{}; }
        return HealthAnswer{response->status, Json::parse(response->body, nullptr, false)};
    }

private:
    [[nodiscard]] static int reserve_loopback_port() {
        httplib::Server probe;
        const int port = probe.bind_to_any_port("127.0.0.1");
        probe.stop();
        return port;
    }

    HealthBackend backend_;
    int port_ = 0;
    std::unique_ptr<HttpServer> server_;
    std::thread listener_;
    std::unique_ptr<httplib::Client> client_;
};

// One draw, parked. The service's busy guard is taken before the family is asked to prepare anything, so a
// job stopped inside prepare is a job the lane counts as in flight with the card untouched -- and the seams
// this suite leaves unset stay untouched. The seam's answer after the release is the refusal
// ConfiguredLane always gives, so the parked draw ends where every other draw in this suite ends.
[[nodiscard]] WireServer::HealthAnswer health_while_a_picture_is_in_flight(ConfiguredLane& lane,
                                                                          WireServer& server) {
    std::mutex mutex;
    std::condition_variable condition;
    bool parked = false;
    bool released = false;
    fake_family::state().seams.prepare =
        [&](const infernix::image::PreparedJobRequest&)
        -> std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> {
        std::unique_lock lock(mutex);
        parked = true;
        condition.notify_all();
        condition.wait(lock, [&] { return released; });
        return std::unexpected(infernix::image::PreparedJobFailure{
            infernix::image::PrepareRefusal::PromptTooLong, "the lane refused this canvas"});
    };

    std::thread drawing([&] {
        OpenAIImagesRequest request;
        request.prompt = "a lighthouse at dusk";
        request.width  = 64;
        request.height = 64;
        request.steps  = 2;
        try {
            (void)lane.service().generate(request, 7000);
        } catch (const std::exception&) {
            // The refusal the seam answers with: this case reads what the wire said while the draw was
            // parked, not what the draw ended as.
        }
    });

    WireServer::HealthAnswer answer;
    {
        std::unique_lock lock(mutex);
        if (condition.wait_for(lock, std::chrono::seconds(10), [&] { return parked; })) {
            // The gate is dropped for the read: the draw is parked ON that mutex, and the handler thread
            // has to reach the service underneath it.
            lock.unlock();
            answer = server.health();
            lock.lock();
        }
        released = true;
    }
    condition.notify_all();
    drawing.join();
    fake_family::state().seams.prepare = &fake_family::default_prepare;
    return answer;
}

void check_health_fields_on_the_wire(ImageModule& module, const ServeOptions& options,
                                     const std::string& label, bool expect_fields) {
    // The lane is attached before start(), the order src/serve/image_module.cpp's own startup uses, so no
    // handler thread reads the attachment while it is being made.
    WireServer server(options);
    server.attach_lane(module);
    server.start();
    const WireServer::HealthAnswer answer = server.health();
    const bool answered = answer.status == 200 && !answer.body.is_discarded() &&
                          answer.body.contains("status") && answer.body.at("status") == "ok";
    const bool fields = !answer.body.is_discarded() && answer.body.contains("image_jobs");
    failures += check(answered && fields == expect_fields,
                      label + " (status " + std::to_string(answer.status) + ", image_jobs present " +
                          (fields ? "yes" : "no") + ")");
    if (!expect_fields || !answered) { return; }
    failures += check(answer.body.at("image_jobs").at("in_flight") == 0 &&
                          answer.body.at("image_jobs").at("oldest_age_seconds") == 0,
                      label + ", at zero while nothing draws");
}

// The busy fields on the wire. The two lane-shape cases above used to call the lane's door directly, which
// is the lane's contract and not the server's: a /health handler that never asks its attached lane leaves
// them green with the fields gone from the response a supervisor reads -- exactly what the port shipped
// when the tag's six-line handler survived and the fork's did not. They now go through
// check_health_fields_on_the_wire, the same path as these cases. These cases are the keepalive itself: a
// GET on a real socket, through the routes the server registers, over the three states the field has.
void test_the_health_fields_on_the_wire() {
    ScopedLog log("infernix_task17f1_health_wire.jsonl");
    const ServeOptions options = lane_options(/*configured=*/true);

    {
        WireServer server(options);
        server.start();
        const WireServer::HealthAnswer answer = server.health();
        failures += check(answer.status == 200 && !answer.body.is_discarded() &&
                              answer.body.at("status") == "ok" && !answer.body.contains("image_jobs"),
                          "a server with no lane attached answers the keepalive as it always did, and promises "
                          "no picture queue it does not have");
    }

    {
        const ServeOptions unconfigured = lane_options(/*configured=*/false);
        ImageModule module(unconfigured, log.log());
        WireServer server(options);
        server.attach_lane(module);
        server.start();
        const WireServer::HealthAnswer answer = server.health();
        failures += check(answer.status == 200 && !answer.body.is_discarded() &&
                              !answer.body.contains("image_jobs"),
                          "the attached lane of a process with no pipeline writes no fields to /health, so a "
                          "zero nobody can tell from an answer is never published");
    }

    {
        ConfiguredLane lane(options, log.log());
        WireServer server(options);
        server.attach_lane(lane.module());
        server.start();

        const WireServer::HealthAnswer idle = server.health();
        failures += check(idle.status == 200 && !idle.body.is_discarded() &&
                              idle.body.contains("image_jobs") &&
                              idle.body.at("image_jobs").at("in_flight") == 0 &&
                              idle.body.at("image_jobs").at("oldest_age_seconds") == 0,
                          "the wire carries the two busy fields of the attached lane, at zero while nothing draws");

        const WireServer::HealthAnswer busy = health_while_a_picture_is_in_flight(lane, server);
        failures += check(busy.status == 200 && !busy.body.is_discarded() &&
                              busy.body.at("status") == "ok" &&
                              busy.body.at("image_jobs").at("in_flight") == 1 &&
                              busy.body.at("image_jobs").at("oldest_age_seconds") == 0,
                          "a draw in flight is on the wire as a busy lane while the chat model keeps answering, "
                          "which is the one signal that keeps a supervisor off a two-minute picture");
    }
}

} // namespace

int main() {
    test_the_lane_without_a_pipeline();
    test_the_lane_with_a_pipeline();
    test_the_rounds_run_through_the_module();
    test_a_draw_in_flight_leaves_a_start_row();
    test_the_health_fields_on_the_wire();

    std::cout << (failures == 0 ? "IMAGE_MODULE_TEST: PASS" : "IMAGE_MODULE_TEST: FAIL") << " ("
              << (failures == 0 ? "all" : std::to_string(failures) + " failed") << ")\n";
    return failures == 0 ? 0 : 1;
}

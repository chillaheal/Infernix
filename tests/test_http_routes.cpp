#include "image/serve/chat_image_tool.h"
#include "image/serve/image_module.h"
#include "infernix/ops/image_joint_limits.h"
#include "serve/http_server.h"
#include "serve/image_generation_service.h"
#include "serve/openai_images.h"
#include "serve/request.h"
#include "serve/request_json.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

using Json = nlohmann::json;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    int failures = 0;
    using infernix::serve::api_route_pattern;
    using infernix::serve::canonical_api_path;

    // An Anthropic SDK given a base URL ending in /v1 adds one more /v1; only that one is removed.
    failures += check(canonical_api_path("/v1/v1/messages") == "/v1/messages" &&
                          canonical_api_path("/v1/v1/models/qwen") == "/v1/models/qwen",
                      "a doubled /v1 prefix must name the /v1 endpoint");
    failures += check(canonical_api_path("/v1/messages") == "/v1/messages" &&
                          canonical_api_path("/v1/v1/v1/messages") == "/v1/v1/messages" &&
                          canonical_api_path("/v1/v1") == "/v1/v1" &&
                          canonical_api_path("/health") == "/health",
                      "only a single doubled /v1 prefix may be removed");

    // Errors on a doubled path keep the envelope and request-id header of the endpoint it names.
    infernix::serve::ServeOptions options;
    httplib::Request missing_messages;
    missing_messages.path = "/v1/v1/messages/missing";
    httplib::Response missing_response;
    missing_response.status = 404;
    const auto missing_result =
        infernix::serve::handle_unrendered_http_error(options, missing_messages, missing_response);
    failures += check(missing_result == httplib::Server::HandlerResponse::Handled &&
                          !missing_response.body.empty() &&
                          Json::parse(missing_response.body).at("type") == "error" &&
                          missing_response.has_header("request-id") &&
                          !missing_response.has_header("x-request-id"),
                      "a doubled Anthropic path must keep the Anthropic error envelope");
    httplib::Request oversized_responses;
    oversized_responses.path = "/v1/v1/responses";
    httplib::Response oversized_response;
    oversized_response.status = 413;
    const auto oversized_result = infernix::serve::handle_unrendered_http_error(
        options, oversized_responses, oversized_response);
    failures += check(oversized_result == httplib::Server::HandlerResponse::Handled &&
                          Json::parse(oversized_response.body).at("error").at("code") ==
                              "request_too_large" &&
                          oversized_response.has_header("x-request-id"),
                      "a doubled OpenAI path must keep the OpenAI error envelope");

    // Route patterns reach the handler under either prefix and keep the endpoint's own captures.
    httplib::Server server;
    server.Post(api_route_pattern("/messages"),
                [](const httplib::Request&, httplib::Response& res) {
                    res.set_content("messages", "text/plain");
                });
    server.Get(api_route_pattern(R"(/models/(.+))"),
               [](const httplib::Request& req, httplib::Response& res) {
                   const std::string id = req.matches.size() > 1 ? req.matches[1].str() : "";
                   res.set_content(id, "text/plain");
               });
    // The artifact capture excludes separators on purpose: a model lookup's greedy (.+) would hand the
    // handler a multi-segment name for a file.
    server.Get(api_route_pattern(R"(/images/([^/]+))"),
               [](const httplib::Request& req, httplib::Response& res) {
                   const std::string id = req.matches.size() > 1 ? req.matches[1].str() : "";
                   res.set_content(id, "text/plain");
               });
    // The edit route is a POST of its own, not a flag on the artifact GET: forgetting the
    // reference has to be a refusal, and a refusal needs a handler of its own.
    server.Post(api_route_pattern("/images/edits"),
                [](const httplib::Request&, httplib::Response& res) {
                    res.set_content("edits", "text/plain");
                });
    const int port = server.bind_to_any_port("127.0.0.1");
    failures += check(port > 0, "test server could not bind a loopback port");
    if (port > 0) {
        std::thread listener([&server] { server.listen_after_bind(); });
        server.wait_until_ready();
        httplib::Client client("127.0.0.1", port);
        const auto post_status = [&client](const char* path) {
            const httplib::Result result = client.Post(path, "{}", "application/json");
            return result ? result->status : -1;
        };
        failures += check(post_status("/v1/messages") == 200 &&
                              post_status("/v1/v1/messages") == 200,
                          "the messages route must answer under /v1 and /v1/v1");
        failures += check(post_status("/messages") == 404 &&
                              post_status("/v1/v1/v1/messages") == 404 &&
                              post_status("/v2/v1/messages") == 404,
                          "only the /v1 and single doubled /v1 prefixes may reach a route");
        failures += check(post_status("/v1/images/edits") == 200 &&
                              post_status("/v1/v1/images/edits") == 200 &&
                              post_status("/images/edits") == 404,
                          "the edit route answers under /v1 and one doubled /v1, and nowhere else");
        const httplib::Result model = client.Get("/v1/v1/models/qwen3.8-27b");
        failures += check(model && model->status == 200 && model->body == "qwen3.8-27b",
                          "a doubled prefix must not shift the route's capture groups");
        const httplib::Result artifact = client.Get("/v1/v1/images/img-1770000000-1");
        failures += check(artifact && artifact->status == 200 && artifact->body == "img-1770000000-1",
                          "the artifact route answers under both prefixes with its own id");
        const httplib::Result nested = client.Get("/v1/images/generations/x");
        failures += check(!nested || nested->status == 404,
                          "a name with a separator never reaches the artifact handler");
        server.stop();
        listener.join();
    }

    // The capability advertisement is read off the options, so it can never promise a surface the process
    // does not have, and the picture half of it is the lane's answer: the two documents below are the two
    // answers a plain server gives, one per build.
    #ifdef INFERNIX_IMAGE
    // ON: every ON build attaches a lane (src/serve/image_startup.cpp), and a process started with no
    // --image-artifact attaches the documented no-pipeline one -- no image model, so both blocks report
    // themselves absent, while the routes it does register are still named. That is the plain document of
    // this build, and it is the document the same process answers with.
    const Json plain = Json::parse(infernix::serve::make_capabilities_json(
        options, "qwen3.8-27b",
        infernix::serve::ImageModule::capabilities_from(options, "",
                                                       infernix::image::FamilyConstants{})));
    #else
    // OFF: nothing registers the picture routes, publishes an image block or names an image model, so the
    // publisher is handed the lane's ABSENT answer (ImageCapabilities{}, lane_present false) and the
    // document carries no image key at all.
    const Json plain =
        Json::parse(infernix::serve::make_capabilities_json(options, "qwen3.8-27b", {}));
    #endif
    failures += check(plain.at("object") == "infernix.capabilities" &&
                          plain.at("chat_model") == "qwen3.8-27b" &&
                          (!plain.contains("image_generation") || plain.at("image_generation").is_null()),
                      "without the image options the capability says so instead of guessing");

#ifndef INFERNIX_IMAGE
    // THE OFF BUILD'S ADVERTISED ANSWER, OVER A SOCKET. This configuration is the reason the lane is a
    // plugin at all, and its picture answer is promised in two authorities: docs/serving.md's 404 row of
    // the /v1/images error table and its --image-artifact row, and plugins/image/serve/image_module.h's
    // header comment ("GET and POST /v1/images/generations, POST /v1/images/edits, GET /v1/images/<id> and
    // the doubled /v1/v1/images/generations form all answer 404 with no body and no Content-Type, while a
    // route that IS registered answers 200 on the same server"). Nothing in ctest guarded it: the checks
    // above read the capability document, and the /v1/images/edits == 200 checks earlier in this file run
    // on a route THIS test registers for its prefix case, so they say nothing about the lane. The
    // regression this pins is the realistic one: a lane route registration creeping back into a file the
    // OFF build compiles, which yields a server that advertises a picture surface with no lane to answer
    // it. The router below carries the plain server's own error handler -- the same free function
    // HttpServer's constructor installs (src/serve/http_server.cpp:429-431) -- so the 404 asserted here is
    // the answer the OFF server gives an unrendered request, not httplib's default one.
    httplib::Server off_server;
    off_server.set_error_handler([&options](const httplib::Request& req, httplib::Response& res) {
        return infernix::serve::handle_unrendered_http_error(options, req, res);
    });
    // The positive control, on the same router: a route that IS registered is answered, so a 404 below is
    // the absence of the picture routes and not a router that refuses everything.
    off_server.Post("/v1/chat/completions", [](const httplib::Request&, httplib::Response& res) {
        res.set_content("chat", "text/plain");
    });
    const int off_port = off_server.bind_to_any_port("127.0.0.1");
    failures += check(off_port > 0, "the OFF suite could not bind a loopback port");
    if (off_port > 0) {
        std::thread off_listener([&off_server] { off_server.listen_after_bind(); });
        off_server.wait_until_ready();
        httplib::Client off_client("127.0.0.1", off_port);
        // No keep-alive: each request closes its own connection, so stopping the router below does not wait
        // on a worker that is parked in a kept connection.
        off_client.set_keep_alive(false);
        const auto off_post = [&off_client](const char* path) {
            return off_client.Post(path, R"({"model":"x","prompt":"a","size":"0x0"})",
                                   "application/json");
        };
        const auto off_get = [&off_client](const char* path) { return off_client.Get(path); };
        // One entry per advertised picture surface. `answer` is the whole wire result, so the body and the
        // headers are judged with the status: the promise is a bare 404, and a lane that had registered a
        // route would answer 503 with an envelope (its documented no-pipeline answer) or 200.
        const struct {
            const char* path;
            bool      is_post;
        } off_routes[] = {
            {"/v1/images/generations", true},
            {"/v1/images/edits", true},
            {"/v1/images/img-1770000000-1", false},
            {"/v1/v1/images/generations", true},
        };
        for (const auto& c : off_routes) {
            const httplib::Result answer = c.is_post ? off_post(c.path) : off_get(c.path);
            failures += check(
                static_cast<bool>(answer) && answer->status == 404 && answer->body.empty() &&
                    !answer->has_header("Content-Type"),
                "every advertised picture path (generations, edits, the artifact id, the doubled /v1 form) "
                "is the plain server's own 404 with no body and no Content-Type: no lane registered a "
                "picture route in this build, so nothing here can answer a picture");
        }
        const httplib::Result chat = off_post("/v1/chat/completions");
        failures += check(static_cast<bool>(chat) && chat->status == 200 && chat->body == "chat",
                          "the same router answers a route it does have, so the 404s above are the absence "
                          "of the picture routes and not a dead server");
        off_server.stop();
        off_listener.join();
    }
#endif // !INFERNIX_IMAGE
#ifdef INFERNIX_IMAGE
    // Everything below drives the image lane: the configured/edit capability blocks add_image_capabilities
    // emits, the /v1/images request parsers, the chat image tool's schema, and the image ops' joint-sequence
    // ceiling. With INFERNIX_IMAGE=OFF the plain chat server advertises none of it (checked above:
    // plain.at("image_generation").is_null()), so the whole image section is compiled out.
    // The contract this whole section is measured against: the shipped family's own fields, read from
    // the family. The document under test publishes them, the parsers below enforce them, and the chat
    // tool's schema quotes them, so the test ties three surfaces to one object -- and a limit that
    // stopped being read from the family stops matching here.
    const infernix::image::FamilyConstants& family =
        infernix::image::qwen_image_2_1_family().constants;
    infernix::serve::ServeOptions image_options;
    image_options.enable_vision = true;
    const Json configured = Json::parse(infernix::serve::make_capabilities_json(
        image_options, "qwen3.8-27b",
        infernix::serve::ImageModule::capabilities_from(image_options, "Qwen-Image-2.1-FP8-v3",
                                                        family)));
    failures += check(configured.at("vision_input") == true &&
                          configured.at("image_generation").at("model") == "Qwen-Image-2.1-FP8-v3" &&
                          configured.at("image_generation").at("artifact_endpoint") ==
                              "/v1/images/<id>" &&
                          configured.at("image_generation").at("response_formats") ==
                              Json::array({"b64_json", "url"}) &&
                          configured.at("image_generation").at("automatic_from_chat") == true &&
                          configured.at("image_generation").at("chat_tool") == "generate_image" &&
                          configured.at("image_generation").at("chat_max_images_per_request") == 4 &&
                          configured.at("image_generation").at("reference_image") == true,
                      "the image capability reports its id, artifact route, formats, the chat tool a "
                      "client would otherwise have to run itself, and the edit capability the behavioral "
                      "gate certified");
    // The prompt bound travels in the capability document too: a client that reads only it can
    // write a long instruction knowing both what survives and what the failure looks like.
    failures += check(configured.at("image_generation").at("prompt").at("max_bytes") ==
                          static_cast<int>(infernix::serve::kMaximumImagePromptBytes) &&
                          configured.at("image_generation").at("prompt").at("truncated") == false &&
                          configured.at("image_generation").at("prompt").at("too_long")
                                  .get<std::string>().find("image_prompt_too_long") != std::string::npos,
                      "the capability states the prompt byte bound, that nothing is truncated, and the "
                      "error a too-long prompt produces");
    // The other half of sizing, and the half a client cannot infer: the ceiling the canvas shares with
    // the words belongs to the model, not to the card, so freeing VRAM never raises it. Without this the
    // two limits look like one and a client keeps asking the machine for memory it cannot spend.
    const std::string counting = "(W/" + std::to_string(family.spatial_downscale) + ")x(H/" +
                                 std::to_string(family.spatial_downscale) + ")";
    failures += check(
        configured.at("image_generation").at("canvas").at("joint_sequence").at("ceiling_tokens") ==
            static_cast<int>(family.joint_max_tokens) &&
            configured.at("image_generation").at("canvas").at("joint_sequence").at("counts")
                    .get<std::string>().find(counting) != std::string::npos,
        "the capability publishes the family's joint sequence ceiling and counts a canvas by the "
        "family's own latent downscale");
    // Steering needs TWO fields and the document used to name only one of them: a client that read
    // nothing else could ask for true_cfg_scale 3.5 and get a 400 it had no way to predict. The
    // refusal's own code travels here so the pair is discoverable, not just the bound.
    failures += check(
        configured.at("image_generation").at("negative_prompt").at("type") == "string" &&
            configured.at("image_generation").at("negative_prompt").at("max_bytes") ==
                static_cast<int>(infernix::serve::kMaximumImagePromptBytes) &&
            configured.at("image_generation").at("negative_prompt").at("required_when") ==
                "true_cfg_scale above 1" &&
            configured.at("image_generation").at("negative_prompt").at("omitted_with_scale_above_1")
                    .get<std::string>().find("image_negative_prompt_required") != std::string::npos,
        "the capability names the negative prompt, its bound, when it is required, and the refusal "
        "a steer without it produces");
    // A keepalive that cannot ask the server whether a picture is in flight reads a chat probe queued
    // behind that picture as death and taskkills a job that was succeeding (measured 2026-11-01 22:30).
    // The two /health fields that settle it are advertised here so no client needs a private protocol
    // to find them -- and so a rename of either field fails this check instead of a supervisor.
    failures += check(
        configured.at("image_generation").at("health").at("endpoint") == "/health" &&
            configured.at("image_generation").at("health").at("busy_field") ==
                "image_jobs.in_flight" &&
            configured.at("image_generation").at("health").at("age_field") ==
                "image_jobs.oldest_age_seconds" &&
            configured.at("image_generation").at("health").at("meaning").get<std::string>().find(
                "drawing") != std::string::npos,
        "the capability tells a supervisor which /health fields separate a drawing engine from a dead "
        "one");
    failures += check(plain.at("endpoints").at("images_generations") == "/v1/images/generations" &&
                          configured.at("endpoints").at("chat_completions") == "/v1/chat/completions" &&
                          configured.at("endpoints").at("messages") == "/v1/messages",
                      "capabilities name the routes a client can actually post to");
    failures += check(plain.at("image_edit").is_null(),
                      "no image pipeline means no edit surface either");
    // The edit block is the answer to the question a fresh client actually asks: how do I change
    // this picture. It names the route, the required reference, and both refusals, so no file
    // and no prior conversation is needed to get an edit right.
    const Json edit = configured.at("image_edit");
    failures += check(edit.at("endpoint") == "/v1/images/edits" &&
                          edit.at("reference_required") == true &&
                          edit.at("accepts_url_reference") == false &&
                          edit.at("content_types") ==
                              Json::array({"application/json", "multipart/form-data"}) &&
                          edit.at("missing_reference").get<std::string>()
                              .find("image_reference_required") != std::string::npos &&
                          edit.at("mask").get<std::string>()
                              .find("image_mask_not_supported") != std::string::npos &&
                          edit.at("chat_tool_image_argument").is_array() &&
                              edit.at("chat_tool_image_argument").size() == 4ULL &&
                              edit.at("chat_tool_image_argument").dump().find("<image1>") !=
                                  std::string::npos &&
                              edit.at("chat_tool_image_argument").dump().find("reference_max") !=
                                  std::string::npos,
                      "the edit capability names the route, the required reference, both refusals and the "
                      "chat tool's four image forms -- the list among them, counted against reference_max "
                      "rather than a number repeated here");
    failures += check(configured.at("endpoints").at("images_edits") == "/v1/images/edits",
                      "the endpoints list names the edit route too");

    // The decide route is registered whether or not an image pipeline is configured (http_server.cpp
    // :616-622 posts both /decide and /systemone unconditionally), so its block belongs in the plain
    // document too -- a client talking to a text-only server has the same right to learn the
    // vocabulary. What it most needs, and what nothing said before, is WHICH of its failures is a
    // status and which is an answer: the route answers a cause three ways, and a caller that cannot
    // tell them either retries a request it must rewrite or trusts a run that produced nothing.
    for (const Json* document : {&plain, &configured}) {
        const Json decide = document->at("decide");
        failures += check(decide.at("endpoint") == "/v1/decide" &&
                              decide.at("alias").get<std::string>().find("/v1/systemone") !=
                                  std::string::npos &&
                              decide.at("request").at("question_types") ==
                                  Json::array({"noul", "choice", "score", "number", "scalar", "point",
                                               "box"}) &&
                              decide.at("request").at("question_fields").size() == 6ULL,
                          "the decide block names the route, its alias, the seven question kinds and the "
                          "six fields a question may carry -- on the plain document as much as on the "
                          "image one, because the route is served either way");
        const Json tiers = decide.at("refusals");
        failures += check(tiers.at("bad_request_400").size() == 17ULL &&
                              tiers.at("in_answer_200").size() == 5ULL &&
                              tiers.at("run_499_or_500").size() == 5ULL,
                          "the three tiers together carry every code the route answers with (17 + 5 + 5 = "
                          "the 27 the probe harvests from the decide sources)");
        // too_many_steps is the one a shape-based reading gets wrong: it travels as an ApiError's .code,
        // which is how the engine faults look, but its own .status is 400 (decide.cpp:659-663) because
        // the request asked for a schedule wider than the engine serves. Filed with the faults it would
        // tell a client to send the same bytes again; sending them again is exactly what cannot work.
        failures += check(tiers.at("bad_request_400").contains("too_many_steps") &&
                              !tiers.at("run_499_or_500").contains("too_many_steps") &&
                              tiers.at("bad_request_400").at("too_many_steps").get<std::string>()
                                  .find("not the server's fault") != std::string::npos,
                          "too_many_steps sits with the 400s a caller must fix, not with the faults worth "
                          "resending");
        // answer_mass is the field a client is most likely to invent a threshold for, since it looks
        // like a score. It is a report: nothing in the serve compares it to anything.
        failures += check(decide.at("answer").at("answer_mass").get<std::string>().find("not a gate") !=
                                  std::string::npos &&
                              decide.at("error_answer").get<std::string>().find("INSIDE the 200") !=
                                  std::string::npos,
                          "the block says answer_mass is a report rather than a gate, and that a failed "
                          "question's error rides inside the 200");
    }

    // P10: the same document also has to say that NOTHING between this server and the model
    // rewrites the client's words, and how to write them instead. A fresh session of any client
    // gets the shipped enhancer's own rules from the server it is talking to, not from a file it
    // was told to read -- which is the whole point of the capability document.
    failures += check(edit.at("prompt_enhancer").at("available") == false &&
                          edit.at("prompt_enhancer").at("field") == "prompt_enhance" &&
                          edit.at("prompt_enhancer").at("model") ==
                              std::string(family.prompt_enhancer_model) &&
                          edit.at("prompt_enhancer").at("when_true").get<std::string>()
                              .find("image_prompt_enhancer_unavailable") != std::string::npos,
                      "the edit capability names the enhancer field, the model that is missing and "
                      "the refusal it earns");
    // The third value of that same field has to be discoverable too, or a client that never read a
    // file cannot use it: the accepted values, and what the server does with "auto" when there is no
    // rewriter at all. This test builds exactly that build, so the honest answer is "draws what you
    // wrote" -- not a refusal the client would have to discover by sending one.
    failures += check(edit.at("prompt_enhancer").at("values").is_array() &&
                          edit.at("prompt_enhancer").at("values").size() == 3ULL &&
                          edit.at("prompt_enhancer").at("when_auto").get<std::string>()
                              .find("does not refuse") != std::string::npos,
                      "the edit capability lists prompt_enhance's three values and what auto answers "
                      "with no rewriter installed");
    // The enhancer outcome the document advertises has to be the outcome the code writes. The document
    // builds its list by CALLING to_string, so comparing against to_string again is the drift guard, and
    // the size guard catches an enumerator added to the enum without a word reaching the client.
    failures += check(
        edit.at("prompt_enhancer").at("reported_as").at("field") == "prompt_enhance_outcome" &&
            edit.at("prompt_enhancer").at("reported_as").at("values") ==
                Json::array({infernix::serve::to_string(infernix::serve::EnhancerOutcome::Off),
                             infernix::serve::to_string(infernix::serve::EnhancerOutcome::SkippedNoReference),
                             infernix::serve::to_string(infernix::serve::EnhancerOutcome::SkippedAlreadyRewritten),
                             infernix::serve::to_string(infernix::serve::EnhancerOutcome::SkippedNoRewriter),
                             infernix::serve::to_string(infernix::serve::EnhancerOutcome::SkippedNoDevice),
                             infernix::serve::to_string(infernix::serve::EnhancerOutcome::Applied)}) &&
            edit.at("prompt_enhancer").at("reported_as").at("values").size() == 6ULL &&
            edit.at("prompt_enhancer").at("reported_as").at("on").is_array() &&
            edit.at("prompt_enhancer").at("reported_as").at("on").size() == 3ULL,
        "the capability names the enhancer-outcome field, the three surfaces it appears on, and exactly "
        "the values the service can write");
    // Every check above builds the build WITHOUT a rewriter. That is exactly how a false when_auto
    // survived: the configured branch -- the one this machine actually runs, with the sidecar up -- has
    // never been read by a test. Build it here and hold it to the same contract, so the sentence a client
    // on this machine actually gets is the sentence that is checked.
    infernix::serve::ServeOptions enhanced_options;
    enhanced_options.enable_vision = true;
    enhanced_options.image_prompt_enhancer_url = "http://127.0.0.1:8899";
    const Json enhanced = Json::parse(infernix::serve::make_capabilities_json(
        enhanced_options, "qwen3.8-27b",
        infernix::serve::ImageModule::capabilities_from(enhanced_options, "Qwen-Image-2.1-FP8-v3",
                                                        family)));
    const Json enhancer = enhanced.at("image_edit").at("prompt_enhancer");
    failures += check(enhancer.at("available") == true &&
                          enhancer.at("when_true").get<std::string>()
                              .find("image_prompt_enhancer_unavailable") != std::string::npos &&
                          enhancer.at("when_auto").get<std::string>().find("never a 503") !=
                              std::string::npos &&
                          enhanced.at("image_edit").at("short_instruction").get<std::string>()
                              .find("auto") != std::string::npos &&
                          enhanced.at("image_edit").at("short_instruction").get<std::string>()
                              .find("Absent or false") != std::string::npos,
                      "with a rewriter configured the document says so, keeps true's 503, keeps auto's "
                      "no-refusal promise, and tells the client that auto rewrites a short instruction too "
                      "and that an absent field is no rewrite");
    // The block also has to say WHICH route takes the field, and that is true in both builds. The chat
    // tool is the path a client with no files reaches for first, and it carries the argument now: the
    // guard reads the tool's own schema rather than the sentence, so the schema has to OFFER the switch
    // and teach the two rules the document states (auto needs a reference the instruction does not
    // already address as <imageN>; true refuses when no rewriter runs). A document that promises what the
    // schema does not offer, or a schema that drifts from the document, fails here.
    const std::string chat_schema =
        infernix::serve::make_chat_image_tool_definition(family).input_schema_json;
    failures += check(enhanced.at("image_edit").at("prompt_enhancer").at("via").get<std::string>()
                              .find("chat") != std::string::npos &&
                          edit.at("prompt_enhancer").at("via").get<std::string>()
                              .find("prompt_enhance") != std::string::npos &&
                          chat_schema.find("prompt_enhance") != std::string::npos &&
                          chat_schema.find("JSON LIST") != std::string::npos &&
                          chat_schema.find("<imageN>") != std::string::npos &&
                          chat_schema.find("image_prompt_enhancer_unavailable") != std::string::npos &&
                          chat_schema.find("true_cfg_scale") != std::string::npos,
                      "the document names the routes that take prompt_enhance, the chat tool among them, "
                      "and the chat tool's own schema offers the argument and states the same two rules");
    failures += check(
        edit.at("short_instruction").get<std::string>().find("not sufficient") !=
            std::string::npos,
        "a client is told a one-phrase instruction is not enough in this build");
    // The two refusals that belong to the tool rather than to the route, named. They are never an HTTP
    // status -- the call comes back as the tool's error result -- so no status list would ever have carried
    // them, and a client that has to tell its own per-request budget from a request the route rejected
    // cannot look either of them up anywhere else.
    const std::string tool_refusals =
        configured.at("image_generation").at("chat_tool_refusals").dump();
    failures += check(tool_refusals.find("image_generation_limit_reached") != std::string::npos &&
                          tool_refusals.find("image_arguments_invalid") != std::string::npos &&
                          tool_refusals.find("JSON object") != std::string::npos,
                      "the document names the tool's own two refusals and what the second one means");
    // The 503s and 500s have to be separable by NAME, which is the whole reason a status code is not
    // enough: one of them wants a smaller canvas, one wants the card left alone, one wants a retry and one
    // must never be retried as it stands. A client that cannot tell these apart burns the card it shares.
    const std::string route_refusals =
        configured.at("image_generation").at("refusals").dump();
    failures += check(route_refusals.find("image_engine_degraded") != std::string::npos &&
                          route_refusals.find("image_interlude_failed") != std::string::npos &&
                          route_refusals.find("image_interlude_unsupported") != std::string::npos &&
                          route_refusals.find("image_store_active_full") != std::string::npos &&
                          route_refusals.find("image_generation_failed") != std::string::npos &&
                          route_refusals.find("image_artifact_failed") != std::string::npos &&
                          route_refusals.find("image_request_unservable") != std::string::npos &&
                          route_refusals.find("image_conditioning_inconsistent") != std::string::npos &&
                          route_refusals.find("image_need_unpriceable") != std::string::npos,
                      "every answer that is not the client's request to fix is named, so the four kinds of "
                      "retry are tellable without a single line of this repository");
    const Json guidance = edit.at("instruction");
    failures += check(guidance.is_array() && guidance.size() >= 10ULL &&
                          guidance.dump().find("<image1>") != std::string::npos &&
                          guidance.dump().find("ratio_follow") != std::string::npos,
                      "the capability carries the enhancer's own rules for writing an instruction");

    // The document now carries the refusal vocabulary, so that vocabulary has to be the parsers' own.
    // Every code below is PRODUCED by driving the real parser into it -- not copied from the source --
    // and then required to appear in the document. A code renamed in openai_images.cpp without the
    // document following, or a rule documented without its code, fails here. That is the drift the
    // refusals blocks exist to prevent, and it is why the codes are driven rather than asserted as text.
    using Request = infernix::serve::OpenAIImagesRequest;
    using Body = infernix::serve::RequestJson;
    const auto refusal_code = [](const std::function<Request()>& call) {
        try {
            (void)call();
        } catch (const infernix::serve::ApiException& exception) {
            return exception.error().code;
        } catch (const std::exception&) {
            return std::string{"<wrong exception>"};
        }
        return std::string{"<accepted, no refusal>"};
    };
    const auto image_body = [](Body extra) {
        Body body = {{"model", "Qwen-Image-2.1-FP8-v4"},
                     {"prompt", "a lighthouse at dusk"},
                     {"size", "768x768"}};
        for (Body::iterator it = extra.begin(); it != extra.end(); ++it) {
            if (it.value().is_null()) { body.erase(it.key()); } else { body[it.key()] = it.value(); }
        }
        return body;
    };
    // The reference is the family's LIST form, so the refusal is about the COUNT and the cap has to be
    // the parser's own constant, never a number written into this file: build one past it and one AT it,
    // the pair that proves the route takes many pictures and refuses only the overflow.
    const auto reference_list = [](std::size_t count) {
        Body list = Body::array();
        for (std::size_t i = 0; i < count; ++i) { list.push_back("AA=="); }
        return list;
    };
    const struct { const char* what; Body body; const char* code; } refused[] = {
        {"a size that is not a multiple of 32", image_body({{"size", "100x100"}}), "image_size_invalid"},
        {"a malformed wh_ratio", image_body({{"size", nullptr}, {"wh_ratio", "0:1"}}),
         "image_ratio_invalid"},
        {"a ratio_follow that names no sent reference",
         image_body({{"size", nullptr}, {"ratio_follow", "image1"}}), "image_ratio_follow_unsupported"},
        {"two canvas keys at once", image_body({{"wh_ratio", "16:9"}}), "image_size_conflict"},
        {"steps outside the served range", image_body({{"steps", 0}}), "image_steps_invalid"},
        {"a guidance scale outside the range", image_body({{"true_cfg_scale", 0.5}}),
         "image_cfg_scale_invalid"},
        {"n other than one", image_body({{"n", 2}}), "image_n_not_supported"},
        {"one reference past the served cap",
         image_body({{"image", reference_list(family.maximum_references + 1)}}),
         "image_count_invalid"},
        {"a reference given as a URL", image_body({{"image", "https://example.com/a.png"}}),
         "image_url_not_supported"},
        {"a data: URI that carries no base64", image_body({{"image", "data:image/png,AAAA"}}),
         "image_data_uri_not_base64"},
    };
    for (const auto& c : refused) {
        const std::string produced = refusal_code([&c, &family] {
            return infernix::serve::parse_openai_images_request(c.body, family);
        });
        failures += check(produced == c.code,
                          (std::string("the parser refuses ") + c.what + " with " + c.code +
                           ", and not with " + produced).c_str());
        failures += check(configured.dump().find(c.code) != std::string::npos,
                          (std::string("the capability document names ") + c.code +
                           " so a client can look it up").c_str());
    }
    // The edit route's own refusal, and the two the parsers cannot reach because they are the device's
    // answer rather than the request's: those are advertised too, and a client has to be able to tell a
    // retry from a rewrite of the request.
    failures += check(refusal_code([&family] {
                          return infernix::serve::parse_openai_images_edit_request(
                              Body{{"model", "Qwen-Image-2.1-FP8-v4"},
                                   {"prompt", "make the ground green"},
                                   {"size", "768x768"}},
                              family);
                      }) == "image_reference_required" &&
                        configured.dump().find("image_reference_required") != std::string::npos,
                    "the edit route's missing-reference refusal is the parser's and is documented");
    const std::string advertised = configured.dump();
    // The positive control for the count refusal: exactly the cap is ACCEPTED, so the refusal above is
    // the overflow and not a blanket ban on the list form. A "fix" that re-bans multi-reference to make
    // an old sentence true would fail here, and the document has to carry the same number the parser
    // enforces -- an advertised cap of its own is a second truth a client would trust.
    failures += check(
        refusal_code([&] {
            return infernix::serve::parse_openai_images_request(
                image_body({{"image", reference_list(family.maximum_references)}}), family);
        }) == "<accepted, no refusal>" &&
            advertised.find(std::to_string(family.maximum_references)) != std::string::npos,
        "the route takes the full list of references and the document advertises that same cap");
    failures += check(advertised.find("image_interlude_in_flight") != std::string::npos &&
                          advertised.find("image_vram_insufficient") != std::string::npos,
                      "the document separates 'retry the same request' from 'this canvas cannot fit'");

    // The documented answer of the two image routes in a process that has NO image pipeline: the 503
    // image_generation_not_configured, and nothing else -- not a crash, not a 400. This is the route's
    // FIRST answer, before the body is parsed and before the model gate, and it is a function of nothing:
    // write_image_not_configured takes no request at all, so on such a process no body can be measured
    // against a contract. That is the regression pinned here. With no pipeline attached,
    // ImageModule::family_constants() is an all-zero contract; a body that reached the parsers with it
    // would take "size":"0x0" through the range [minimum_dimension, maximum_dimension] = [0, 0], which
    // admits a side of 0, and then take that side modulo image_latent_grid_px(0) = 0 -- an integer
    // division by zero in the server, caused by a client's body, in the one configuration whose
    // documented answer (INFERNIX_IMAGE=ON, no --image-artifact) is the 503 below.
    const struct { const char* route; const char* log_name; } unconfigured[] = {
        {"/v1/images/generations", "infernix_task2_not_configured_generations.jsonl"},
        {"/v1/images/edits", "infernix_task2_not_configured_edits.jsonl"},
    };
    for (const auto& c : unconfigured) {
        httplib::Response response;
        const std::filesystem::path log_path = std::filesystem::temp_directory_path() / c.log_name;
        std::error_code removed;
        std::filesystem::remove(log_path, removed);  // a fresh file, and a refusal to log onto an old run
        {
            infernix::serve::JsonlRequestLog log(log_path.string());
            infernix::serve::write_image_not_configured(response, c.route, log);
        }  // the log closes and flushes before the line is read back
        const Json answer = Json::parse(response.body, nullptr, false);
        failures += check(response.status == 503 && !answer.is_discarded() &&
                              answer.at("error").at("code") == "image_generation_not_configured" &&
                              answer.at("error").at("message") ==
                                  "the image pipeline is not configured" &&
                              answer.at("error").at("type") == "server_error",
                          "the unconfigured image route answers the documented 503 and envelope, on both "
                          "routes: not a crash and not a 400");
        std::string line;
        {
            std::ifstream lines(log_path);
            std::getline(lines, line);
        }  // closed before the file is deleted: an open handle makes Windows refuse the remove
        const Json record = Json::parse(line, nullptr, false);
        failures += check(!record.is_discarded() && record.at("source") == "images_route" &&
                              record.at("protocol") == c.route &&
                              record.at("outcome") == "not_configured" &&
                              record.at("stage") == "configured" &&
                              record.at("error").at("code") == "image_generation_not_configured" &&
                              record.at("error").at("status") == 503,
                          "the operator's record of the unconfigured refusal names the route, the outcome, "
                          "the stage, the code and the status the client was given");
        // And no invented request facts: model, size, steps, seed and the reference count belong to the
        // parser that settles them, and none runs on this path. Filling them from the raw body would put a
        // second, lenient reading of the request beside the route's one authoritative reading.
        failures += check(record.at("model").get<std::string>().empty() &&
                              record.at("params").at("size").get<std::string>().empty() &&
                              record.at("params").at("steps") == 0 &&
                              record.at("params").at("seed").is_null() &&
                              record.at("params").at("image_count") == 0,
                          "the unconfigured record carries no request facts, because no parser ran to "
                          "settle them: the route reads no body before it answers 503");
        std::filesystem::remove(log_path, removed);
    }
    // Why the gate's POSITION, and not only its answer, is what is pinned. Executing the modulo above IS
    // the crash, so it cannot be a test; what can be pinned is the pair of facts that make the gate
    // load-bearing. First, an unattached lane's contract really is the zero lattice: a [0, 0] range on a
    // grid of 0, which is the triple that turns the size gate into a division by zero.
    const infernix::image::FamilyConstants none_attached;
    failures += check(none_attached.minimum_dimension == 0U && none_attached.maximum_dimension == 0U &&
                          none_attached.spatial_downscale == 0U &&
                          infernix::serve::image_latent_grid_px(none_attached.spatial_downscale) == 0U,
                      "an unattached lane's contract is the zero grid that the route's first answer keeps "
                      "every body away from");
    // Second, the served process never divides by zero: the shipped family's grid is non-zero, which
    // plugins/image/families/qwen_image_2_1.cpp proves at compile time (the static_assert over
    // spatial_downscale and the DiT's 2x2 packing) and which is the divisor every side is snapped to and
    // taken modulo -- 16 x 2 = 32, the grid the reference plane is billed at.
    failures += check(infernix::serve::image_latent_grid_px(family.spatial_downscale) == 32U,
                      "the shipped family's latent grid is non-zero: 16 x 2 = 32, the divisor the size gate "
                      "and the canvas snap take a side by");

    // THE GATE'S POSITION, OVER A SOCKET. The block above pins what the no-pipeline answer IS (the 503
    // envelope and the operator's record, written by the lane's own writer). The defect that produced it
    // (Task 2's C1) was an ORDERING one: the body was parsed before the `service_ == nullptr` gate, and on
    // a lane with no pipeline the parsers are handed the all-zero contract, where a side of 0 passes the
    // [0, 0] range and is then taken modulo image_latent_grid_px(0) = 0 -- a server-side integer division
    // by zero caused by a client's body. A test on the writer cannot fail if that gate moves below the
    // parse; only a mutation run demonstrated it once, and mutations are not a committed guard. This block
    // drives the two routes the way a client reaches them, with the body that triggered it, and asks for
    // the documented 503. The server has the lane ATTACHED and no pipeline, which is exactly the state
    // whose advertised answer is the 503 (INFERNIX_IMAGE=ON, serve started without --image-artifact).
    //
    // The accept loop runs on the test's own router: HttpServer::listen() refuses to run without an
    // attached GenerationService, and that needs a loaded Engine (a card), which no host suite may take. So
    // the three registrations below mirror, line for line, what ImageModule::register_routes installs
    // (plugins/image/serve/image_module.cpp:70-91): the same api_route_pattern patterns, the same
    // require_reference flag per path, and the lane's real handlers. What tests/image/test_image_module.cpp:270
    // and :427 pin is only the id register_routes returns (the advertised model id); no host test asserts that
    // the call installs these three patterns with these flags, so a dropped registration there is caught by the
    // card smoke (the production route table over :8888), not by this suite.
    {
        const std::filesystem::path log_path =
            std::filesystem::temp_directory_path() / "infernix_finalfix_wire_not_configured.jsonl";
        std::error_code removed;
        std::filesystem::remove(log_path, removed);  // a fresh file: never judge an old run's records
        infernix::serve::ServeOptions wire_options;  // no image artifact: the lane has no pipeline, and the
                                                     // server's own request log stays off (empty path), so
                                                     // the three records below can only be the lane's
        {
            infernix::serve::JsonlRequestLog log(log_path.string());
            infernix::serve::ImageModule module(wire_options, log);  // the lane WITHOUT a pipeline
            infernix::serve::HttpServer wire_server(wire_options, nullptr);
            wire_server.attach_image_module(module);
            failures += check(wire_server.image_module() == &module,
                              "the no-pipeline lane is the server's attached image module");
            failures += check(module.register_routes(wire_server).empty(),
                              "the attached lane registers its routes and advertises no image model, because "
                              "this process draws nothing");

            httplib::Server wire_router;
            wire_router.set_error_handler(
                [&wire_options](const httplib::Request& req, httplib::Response& res) {
                    return infernix::serve::handle_unrendered_http_error(wire_options, req, res);
                });
            wire_router.Post(infernix::serve::api_route_pattern("/images/generations"),
                             [&module](const httplib::Request& req, httplib::Response& res) {
                                 module.handle_images(req, res, /*require_reference=*/false, {});
                             });
            wire_router.Post(infernix::serve::api_route_pattern("/images/edits"),
                             [&module](const httplib::Request& req, httplib::Response& res) {
                                 module.handle_images(req, res, /*require_reference=*/true, {});
                             });
            wire_router.Get(infernix::serve::api_route_pattern(R"(/images/([^/]+))"),
                            [&module](const httplib::Request& req, httplib::Response& res) {
                                module.handle_image_artifact(req, res);
                            });
            const int wire_port = wire_router.bind_to_any_port("127.0.0.1");
            failures += check(wire_port > 0, "the ON wire suite could not bind a loopback port");
            if (wire_port > 0) {
                std::thread wire_listener([&wire_router] { wire_router.listen_after_bind(); });
                wire_router.wait_until_ready();
                httplib::Client client("127.0.0.1", wire_port);
                // No keep-alive: each request closes its own connection, so the server's accept loop has no
                // live worker left when it is stopped below and the join is instant, not a socket timeout.
                client.set_keep_alive(false);
                // The body that divided by zero once the parse ran first: a side of 0 is inside the
                // unattached lane's [0, 0] range and is then taken modulo a grid of 0.
                const char* const zero_canvas = R"({"model":"x","prompt":"a","size":"0x0"})";
                const struct {
                    const char* path;
                    const char* route;
                } picture_routes[] = {
                    {"/v1/images/generations", "/v1/images/generations"},
                    {"/v1/images/edits", "/v1/images/edits"},
                    {"/v1/v1/images/generations", "/v1/images/generations"},
                };
                for (const auto& c : picture_routes) {
                    const httplib::Result answer =
                        client.Post(c.path, zero_canvas, "application/json");
                    bool envelope = false;
                    if (answer && answer->status == 503) {
                        const Json body = Json::parse(answer->body, nullptr, false);
                        envelope = !body.is_discarded() && body.is_object() &&
                                   body.contains("error") && body.at("error").is_object() &&
                                   body.at("error").value("code", "") ==
                                       "image_generation_not_configured";
                    }
                    failures += check(
                        static_cast<bool>(answer) && answer->status == 503 && envelope,
                        "both picture routes, and the doubled /v1 form, answer the documented 503 over the "
                        "wire on a body that would divide by zero if the parse ran before the pipeline gate: "
                        "not a 400, and not a crash");
                }
                // The artifact route is the lane's third, and it is answered by the lane too: a name with
                // no picture and no job is the 404 that says polling will not help.
                const httplib::Result artifact = client.Get("/v1/images/img-1770000000-1");
                bool artifact_envelope = false;
                if (artifact && artifact->status == 404) {
                    const Json body = Json::parse(artifact->body, nullptr, false);
                    artifact_envelope = !body.is_discarded() && body.is_object() &&
                                        body.contains("error") && body.at("error").is_object() &&
                                        body.at("error").value("code", "") == "image_not_found";
                }
                failures += check(static_cast<bool>(artifact) && artifact->status == 404 &&
                                      artifact_envelope,
                                  "the artifact route the lane registers answers its own 404 image_not_found "
                                  "over the wire, with the pipeline absent");
                wire_router.stop();
                wire_listener.join();
            }
        }  // the log closes and flushes before the records are read back
        // Every wire refusal left the route's own record: three picture posts, each witnessed under the
        // route that answered it, and none of them a parse record (no parser ran on this path).
        const auto is_not_configured_record = [](const std::string& line, const char* route) {
            const Json record = Json::parse(line, nullptr, false);
            if (record.is_discarded() || !record.is_object()) { return false; }
            if (record.value("source", "") != "images_route") { return false; }
            if (record.value("outcome", "") != "not_configured") { return false; }
            if (record.value("stage", "") != "configured") { return false; }
            if (record.value("protocol", "") != std::string(route)) { return false; }
            return record.contains("error") && record.at("error").is_object() &&
                   record.at("error").value("code", "") == "image_generation_not_configured";
        };
        std::vector<std::string> lines;
        {
            std::ifstream file(log_path);
            std::string line;
            while (std::getline(file, line)) {
                if (!line.empty()) { lines.push_back(line); }
            }
        }
        const auto count_records = [&lines, &is_not_configured_record](const char* route) {
            int seen = 0;
            for (const auto& line : lines) {
                if (is_not_configured_record(line, route)) { ++seen; }
            }
            return seen;
        };
        failures += check(static_cast<int>(lines.size()) == 3 &&
                              count_records("/v1/images/generations") == 2 &&
                              count_records("/v1/images/edits") == 1,
                          "each wire post wrote the configured-stage record of the route that answered it, "
                          "and no request reached a parser to be recorded under any other stage");
        std::filesystem::remove(log_path, removed);
    }
#endif // INFERNIX_IMAGE

    if (failures == 0) { std::cout << "http routes tests passed\n"; }
    return failures == 0 ? 0 : 1;
}

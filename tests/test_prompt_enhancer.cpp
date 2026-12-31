// The prompt enhancer's contract, host-side: what an answer from Qwen/Qwen-Image-2.1-PE-I2I must look
// like before the route trusts it, what the client says when the sidecar is not there, and when serve
// may treat the card as its own again after a rewrite. No GPU, no worker process -- the rules under
// test are the shipped system prompt's own (image-edit/refs/q21_system_prompt_edit.txt:185-192), the
// refusal the route owes a client that asked for a rewriter this deployment does not have, and the
// handover the next image job depends on (src/serve/prompt_enhancer.cpp, unload()).

#include "infernix/image/family.h"
#include "serve/openai_images.h"
#include "serve/prompt_enhancer.h"
#include "serve/request.h"
#include "serve/request_json.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using Json = infernix::serve::RequestJson;
using namespace infernix::serve;

constexpr std::chrono::milliseconds kTinyTimeout{50};

// The rewriter's name is the selected family's (FamilyConstants::prompt_enhancer_model): serve reads it
// from the contract and hands it in at construction, and the 503 a client gets when no sidecar is
// running quotes it, so the name in this suite is that field and not a string this file adopts. A family
// that ships no rewriter is the second case, and the refusal for it says something different.
const infernix::image::FamilyConstants& qwen_constants() {
    return infernix::image::qwen_image_2_1_family().constants;
}

int check(bool condition, const std::string& label) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << label << '\n';
    return 1;
}

template <typename Function>
ApiError api_error(Function&& function) {
    try {
        function();
    } catch (const ApiException& exception) { return exception.error(); }
    return ApiError{.status = 0, .message = "no exception"};
}

// One well-formed edit answer: the three shipped fields, the canvas following the first reference.
Json good_answer() {
    return Json{{"rewritten_prompt", "Replace the sky with a warm sunset. Keep everything else."},
                {"wh_ratio", ""},
                {"ratio_follow", "<image1>"},
                {"thinking", "the picture is a landscape under a grey sky"},
                {"parse_ok", true}};
}

// The code every rejection must carry: a bad answer is the server's failure, not the client's.
bool is_bad_answer(const ApiError& error) {
    return error.status == 500 && error.code == "image_prompt_enhancer_bad_answer" &&
           error.param == "prompt_enhance";
}

// The error one answer earns, or status 0 when it passes. The answer itself is consumed on the way
// through: a contract check that threw away what it validated could not tell a passing answer from a
// call that never ran.
ApiError answer_error(const Json& reply, const std::size_t references) {
    return api_error([&] {
        const EnhancerAnswer answer = validate_enhancer_answer(reply, references);
        return answer.rewritten_prompt.size();
    });
}

bool accepted(const Json& reply, const std::size_t references) {
    return answer_error(reply, references).status == 0;
}

int test_accepts_a_well_formed_edit_answer() {
    int failures = 0;
    const auto answer = validate_enhancer_answer(good_answer(), 2);
    failures += check(answer.rewritten_prompt ==
                          "Replace the sky with a warm sunset. Keep everything else.",
                      "the instruction is what the model said");
    failures += check(answer.wh_ratio.empty() && answer.ratio_follow == "<image1>",
                      "ratio_follow carries the canvas");
    failures += check(answer.thinking == "the picture is a landscape under a grey sky",
                      "the thinking block travels with the answer");
    // A bare `new_tokens == 0` cannot fail: the field defaults to 0, the answer above names no count, and
    // a validator that never read the field at all answered the same 0. The 0 is only a statement about
    // an absent field next to a count that IS read, so the same check hands the validator an answer that
    // names one and requires that number back.
    Json counted    = good_answer();
    counted["new_tokens"] = 4213;
    const auto with_count = validate_enhancer_answer(counted, 2);
    failures += check(answer.new_tokens == 0 && with_count.new_tokens == 4213,
                      "an answer that names no token count says so with 0, and one that names a count "
                      "comes back with that number (got " +
                          std::to_string(answer.new_tokens) + " and " +
                          std::to_string(with_count.new_tokens) + ")");

    // Whitespace padding is the same answer.
    Json padded = good_answer();
    padded["rewritten_prompt"] = "  Smooth the water.  ";
    padded["ratio_follow"]     = " <image2> ";
    const auto trimmed         = validate_enhancer_answer(padded, 2);
    failures += check(trimmed.rewritten_prompt == "Smooth the water.", "padding is not content");
    failures += check(trimmed.ratio_follow == "<image2>", "the tag keeps its meaning");
    return failures;
}

int test_rejects_a_malformed_answer() {
    int failures = 0;
    const auto refused = [](const Json& reply, const std::size_t references,
                            const std::string& label) {
        return check(is_bad_answer(answer_error(reply, references)), label);
    };
    const auto mutate = [](const char* field, Json value) {
        Json reply = good_answer();
        reply[field] = std::move(value);
        return reply;
    };

    Json unparsed     = good_answer();
    unparsed["parse_ok"] = false;
    failures += refused(unparsed, 2, "an answer that did not parse is not a rewrite");
    failures += refused(mutate("rewritten_prompt", ""), 2, "an empty instruction cannot condition a DiT");
    failures += refused(mutate("rewritten_prompt", Json("   ")), 2, "whitespace is not an instruction");
    failures += refused(mutate("rewritten_prompt", "one sentence.\nanother sentence."), 2,
                        "the contract is one paragraph");
    failures += refused(mutate("rewritten_prompt", "Redraw it at 1024x1024 pixels."), 2,
                        "a resolution inside the instruction belongs in wh_ratio");
    failures += refused(mutate("rewritten_prompt", "Make it 16:9 wider."), 2,
                        "an aspect inside the instruction belongs in wh_ratio");
    failures += refused(mutate("rewritten_prompt", "Keep the aspect ratio of the scene."), 2,
                        "the words for a ratio are as good as the number");
    failures += refused(mutate("rewritten_prompt", std::string(8001, 'a')), 2,
                        "an instruction past the bound is not honoured");
    failures += refused(mutate("wh_ratio", Json("16:9")), 2,
                        "wh_ratio and ratio_follow are mutually exclusive");
    failures += refused(mutate("wh_ratio", Json("16/9")), 2, "wh_ratio must be the W:H form");
    failures += refused(mutate("ratio_follow", Json("image1")), 2,
                        "a tag needs the <imageN> shape the engine renders");
    failures += refused(mutate("ratio_follow", Json("<image3>")), 2,
                        "a canvas must be a picture the request actually carries");
    failures += refused(mutate("rewritten_prompt", Json(7)), 2, "the instruction is a string");

    Json missing = good_answer();
    missing.erase("wh_ratio");
    failures += refused(missing, 2, "a missing field is a missing field");
    Json not_an_object = Json("text");
    failures += refused(not_an_object, 2, "the answer is an object");
    return failures;
}

int test_the_canvas_answer_is_checked_against_what_the_request_carries() {
    int failures = 0;
    // An edit whose answer names neither channel is still servable: the route follows the request's own
    // reference (openai_images.h resolve_canvas_geometry), which is the same canvas ratio_follow would
    // have named -- so neither-empty is accepted for an edit. For text-to-image nothing else decides the
    // shape, and an answer with neither channel would have named no canvas at all: there it is refused.
    Json neither = good_answer();
    neither["ratio_follow"] = "";
    failures += check(accepted(neither, 1),
                      "an edit may leave the canvas to the reference it carried");
    failures += check(!accepted(neither, 0),
                      "a text-to-image answer with no canvas named nothing");

    // The tag is bounded by the reference COUNT, not by any guess about which picture was meant.
    Json follow = good_answer();
    follow["ratio_follow"] = "<image4>";
    failures += check(accepted(follow, 4),
                      "<image4> is the fourth reference when there are four");
    failures += check(!accepted(follow, 3),
                      "and is refused when there are three");
    return failures;
}

int test_says_so_when_there_is_no_enhancer() {
    int failures = 0;
    const PromptEnhancer none_of_it("", kTinyTimeout, qwen_constants().prompt_enhancer_model);
    failures += check(!none_of_it.configured(), "an empty URL is not a configuration");
    failures += check(!none_of_it.healthy(), "nothing answers an empty URL");
    const auto refused = api_error([&] {
        const EnhancerAnswer answer =
            none_of_it.rewrite("make it an owl", {"aGVsbG8="}, 42ULL, 1);
        return answer.rewritten_prompt.size();
    });
    failures += check(refused.status == 503 && refused.code == "image_prompt_enhancer_unavailable" &&
                          refused.param == "prompt_enhance",
                      "an unconfigured enhancer is the documented 503, not a silent pass-through");
    failures += check(refused.message.find(std::string(qwen_constants().prompt_enhancer_model)) !=
                          std::string::npos,
                      "the refusal names the model the client asked for, quoting the family's field");
    failures += check(refused.message.find("capabilities") != std::string::npos,
                      "and points at the document that tells it what to write instead");

    // The other half of the field: a family that ships NO rewriter gets the same 503 with no model to go
    // and fetch, because naming one would send the client looking for a checkpoint this family has none
    // of. The empty contract string is what makes that sentence disappear.
    const auto no_model = api_error([&] {
        const PromptEnhancer nothing_to_start("", kTinyTimeout, "");
        return nothing_to_start.rewrite("make it an owl", {}, 42ULL, 1).rewritten_prompt.size();
    });
    failures += check(no_model.status == 503 &&
                          no_model.code == "image_prompt_enhancer_unavailable" &&
                          no_model.message.find(
                              std::string(qwen_constants().prompt_enhancer_model)) ==
                              std::string::npos &&
                          no_model.message.find("the family's is") == std::string::npos,
                      "a family with no prompt enhancer is told it has none, naming no model");
    return failures;
}

int test_a_configured_but_silent_sidecar_is_still_the_documented_503() {
    int failures = 0;
    // Port 1 answers nothing on this machine: the state is "configured, not running", which a client
    // must be able to tell from "not configured" only by the message, not by a different contract.
    const PromptEnhancer silent("127.0.0.1:1", kTinyTimeout, qwen_constants().prompt_enhancer_model);
    failures += check(silent.configured(), "a URL is a configuration");
    failures += check(!silent.healthy(), "and silence is not health");
    const auto refused = api_error([&] { silent.load(); });
    failures += check(refused.status == 503 && refused.code == "image_prompt_enhancer_unavailable",
                      "load on a silent sidecar is the 503");
    failures += check(refused.message.find("pe_worker.py") != std::string::npos,
                      "the message names the thing to start");
    // Unload travels the same road as load: a sidecar that is not there is the documented 503 that
    // the route's Releaser swallows, not a hang and not a different contract.
    const auto silent_unload = api_error([&] { silent.unload(); });
    failures += check(silent_unload.status == 503 &&
                          silent_unload.code == "image_prompt_enhancer_unavailable",
                      "unload on a silent sidecar is the 503, not a wait");
    return failures;
}

// The release the picture is promised. A rewrite leaves ~12 GiB of the card inside the WORKER's CUDA
// context, and the only thing that takes those bytes back is the context dying -- so the /unload reply
// can precede the release, and serve's next act is the picture's own admission, which measures what
// the driver has free. Measured 2026-11-29: the rewrite ran, /unload answered ok, and the edit was
// refused with "the image job needs 4752 MiB; the model can yield 5312 MiB with 0 MiB already free".
// What these cases pin is WHEN serve stops treating the card as its own: not on the reply, on the
// bytes.
//
// The fake speaks the same wire the real client speaks (httplib is the library on both ends), and the
// numbers are the worker's own /unload and /health fields. What it was ASKED is counted, because the
// claim under test is about how long serve asks.
class FakeSidecar {
public:
    FakeSidecar(const std::int64_t unload_reserved, const std::int64_t unload_allocated,
                const std::int64_t health_reserved, const int gone_after_health_polls)
        : unload_reserved_(unload_reserved), unload_allocated_(unload_allocated),
          health_reserved_(health_reserved), gone_after_(gone_after_health_polls) {
        server_.Post("/unload", [this](const httplib::Request&, httplib::Response& response) {
            ++unload_hits_;
            response.set_content(Json{{"ok", true},
                                       {"loaded", false},
                                       {"was_loaded", true},
                                       {"reserved_mib", unload_reserved_},
                                       {"allocated_mib", unload_allocated_}}
                                     .dump(), "application/json");
        });
        server_.Get("/health", [this](const httplib::Request&, httplib::Response& response) {
            const int hit = ++health_hits_;
            // Strictly greater: the poll that FINDS the respawn is itself a poll the release had to
            // wait for, so a case that says "gone after 5" must be polled at least six times.
            const std::int64_t reserved =
                (gone_after_ > 0 && hit > gone_after_) ? -1 : health_reserved_;
            response.set_content(Json{{"ok", true},
                                       {"state", "unloaded"},
                                       {"loaded", false},
                                       {"reserved_mib", reserved}}
                                     .dump(), "application/json");
        });
        port_ = server_.bind_to_any_port("127.0.0.1");
        if (port_ > 0) {
            listener_ = std::thread([this] { server_.listen_after_bind(); });
            server_.wait_until_ready();
        }
    }

    ~FakeSidecar() {
        if (port_ > 0) {
            server_.stop();
            if (listener_.joinable()) { listener_.join(); }
        }
    }

    [[nodiscard]] bool up() const noexcept { return port_ > 0; }
    [[nodiscard]] std::string url() const { return "127.0.0.1:" + std::to_string(port_); }
    [[nodiscard]] int health_hits() const { return health_hits_.load(); }
    [[nodiscard]] int unload_hits() const { return unload_hits_.load(); }

private:
    httplib::Server server_;
    std::thread listener_;
    std::atomic<int> health_hits_{0};
    std::atomic<int> unload_hits_{0};
    std::int64_t unload_reserved_ = 0;
    std::int64_t unload_allocated_ = 0;
    std::int64_t health_reserved_ = 0;
    int gone_after_ = 0;
    int port_ = 0;
};

constexpr std::int64_t kStuckReservedMiB = 12000;        // what a rewrite leaves on the card
constexpr std::int64_t kLiveMiB = 4700;                  // and cannot collect: the lm_head family
constexpr std::chrono::milliseconds kEnhancerTimeout{5000};

int test_the_release_that_landed_needs_no_waiting() {
    int failures = 0;
    const FakeSidecar sidecar(/* /unload says */ 12, /* allocated */ 0,
                              /* /health says */ 12, /* respawn */ 0);
    failures += check(sidecar.up(), "the fake sidecar could not bind a loopback port");
    if (!sidecar.up()) { return failures; }
    const PromptEnhancer enhancer(sidecar.url(), kEnhancerTimeout, qwen_constants().prompt_enhancer_model);
    const auto started = std::chrono::steady_clock::now();
    enhancer.unload();
    const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    failures += check(sidecar.unload_hits() == 1, "the release is asked for once");
    failures += check(sidecar.health_hits() == 0,
                      "a sidecar that says the card is back is not polled");
    failures += check(took < std::chrono::seconds(1), "and serve does not wait on it");
    return failures;
}

int test_serve_waits_for_the_respawn_that_actually_returns_the_card() {
    int failures = 0;
    // The measured case: /unload answers ok while 12 GiB stays reserved, and the worker's respawn
    // takes the bytes with its context -- which is what the next image job needs.
    const FakeSidecar sidecar(kStuckReservedMiB, kLiveMiB, kStuckReservedMiB, /* gone after */ 5);
    failures += check(sidecar.up(), "the fake sidecar could not bind a loopback port");
    if (!sidecar.up()) { return failures; }
    const PromptEnhancer enhancer(sidecar.url(), kEnhancerTimeout, qwen_constants().prompt_enhancer_model);
    const auto started = std::chrono::steady_clock::now();
    enhancer.unload();
    const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    failures += check(sidecar.health_hits() >= 6,
                      "an ok that still reports the card spoken for is not the end of the release");
    failures += check(took >= std::chrono::milliseconds(300),
                      "serve waited for the bytes rather than reading the first poll as done");
    failures += check(took < std::chrono::seconds(5),
                      "and it went on as soon as they came back");
    return failures;
}

int test_a_sidecar_that_keeps_the_card_does_not_pin_serve() {
    int failures = 0;
    const FakeSidecar sidecar(kStuckReservedMiB, kLiveMiB, kStuckReservedMiB, /* never */ 0);
    failures += check(sidecar.up(), "the fake sidecar could not bind a loopback port");
    if (!sidecar.up()) { return failures; }
    const PromptEnhancer enhancer(sidecar.url(), kEnhancerTimeout, qwen_constants().prompt_enhancer_model);
    const auto started = std::chrono::steady_clock::now();
    enhancer.unload();                                        // must come back on its own
    const auto took = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
    // The picture's own net over the DELIVERED bytes is what refuses a job this leaves short, so the
    // wait is an attempt, not a gate -- and an attempt has to end. Costs this suite its 15 s; that is
    // the bound it is pinning.
    failures += check(took >= std::chrono::milliseconds(300), "it polled instead of giving up");
    failures += check(took < std::chrono::seconds(25),
                      "a wedged sidecar is waited on for a bounded time, not forever");
    failures += check(sidecar.health_hits() >= 50, "the bound was spent polling, not sleeping");
    return failures;
}

int test_a_malformed_enhancer_url_is_refused_not_guessed() {
    int failures = 0;
    for (const char* url : {"127.0.0.1", "127.0.0.1:8899/extra", "127.0.0.1:notaport",
                            "127.0.0.1:0"}) {
        const PromptEnhancer misconfigured(url, kTinyTimeout, qwen_constants().prompt_enhancer_model);
        const auto error = api_error([&] { misconfigured.load(); });
        failures += check(error.status == 503 &&
                              error.code == "image_prompt_enhancer_unavailable",
                          std::string("a URL that is not host:port is refused: ") + url);
    }
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_accepts_a_well_formed_edit_answer();
    failures += test_rejects_a_malformed_answer();
    failures += test_the_canvas_answer_is_checked_against_what_the_request_carries();
    failures += test_says_so_when_there_is_no_enhancer();
    failures += test_a_configured_but_silent_sidecar_is_still_the_documented_503();
    failures += test_the_release_that_landed_needs_no_waiting();
    failures += test_serve_waits_for_the_respawn_that_actually_returns_the_card();
    failures += test_a_sidecar_that_keeps_the_card_does_not_pin_serve();
    failures += test_a_malformed_enhancer_url_is_refused_not_guessed();
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "ok\n";
    return 0;
}

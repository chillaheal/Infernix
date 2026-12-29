#include "serve/prompt_enhancer.h"

#include "serve/openai_images.h"
#include "serve/request_json.h"

#include <httplib.h>

#include <cctype>
#include <chrono>
#include <cstdint>
#include <exception>
#include <limits>
#include <thread>
#include <utility>

namespace infernix::serve {
namespace {

constexpr std::string_view kBadAnswerCode     = "image_prompt_enhancer_bad_answer";
constexpr std::string_view kUnavailableCode   = "image_prompt_enhancer_unavailable";
constexpr std::string_view kFailedCode        = "image_prompt_enhancer_failed";
constexpr std::string_view kFieldParam        = "prompt_enhance";
constexpr std::size_t kMaxRewrittenPrompt     = 8000;
constexpr std::chrono::milliseconds kHealthBound{2000};

// The reservation the sidecar's own release loop is satisfied with -- pe_worker.py
// RELEASE_FLOOR_MIB, mirrored here because serve has to stop waiting somewhere and the worker's floor
// is the only honest number to stop at. See PromptEnhancer::unload() for why it waits at all.
constexpr std::int64_t kEnhancerReleaseFloorMiB = 256;
constexpr std::chrono::milliseconds kReleasePoll{100};
// Bounded on purpose: watch_parent() acts on a respawn up to its 5 s tick plus a 1 s drain after
// /unload answered, so the honest cover is a few seconds, not forever. A sidecar wedged past this
// leaves the route exactly where it was before -- the picture's own net over the DELIVERED bytes is
// what refuses, and the worker's idle timer stays the last backstop.
constexpr std::chrono::milliseconds kReleaseWaitBound{15000};

[[noreturn]] void bad_answer(const std::string& reason) {
    throw ApiException{ApiError{500, "server_error",
                                "the prompt enhancer answered outside its contract: " + reason,
                                std::string(kFieldParam), std::string(kBadAnswerCode)}};
}

[[noreturn]] void enhancer_unavailable(const std::string& reason) {
    throw ApiException{ApiError{503, "server_error", reason, std::string(kFieldParam),
                                std::string(kUnavailableCode)}};
}

bool is_space(char character) noexcept {
    return character == ' ' || character == '\t' || character == '\v' || character == '\f';
}

// True when the text spells a size or an aspect: a digit run, a separator, another digit run
// ("1024x1024", "16:9", "1024 x 1024"), or one of the words that only appear when somebody is
// talking about the canvas instead of the picture. The shipped system prompt forbids both
// (refs/q21_system_prompt_edit.txt:188: no resolution or ratio in rewritten_prompt -- size travels
// only in wh_ratio / ratio_follow), and an instruction that carries its own size is the one case
// where the two channels can disagree with the canvas this route already decided on.
bool names_size_or_ratio(const std::string& text) {
    static constexpr std::string_view words[] = {"aspect ratio", "resolution", "pixels",
                                                 "portrait orientation", "landscape orientation"};
    std::string lowered;
    lowered.reserve(text.size());
    for (const char character : text) {
        lowered.push_back(
            static_cast<char>(std::tolower(static_cast<unsigned char>(character))));
    }
    for (const auto word : words) {
        if (lowered.find(word) != std::string::npos) { return true; }
    }
    std::size_t index = 0;
    while (index < text.size()) {
        if (!std::isdigit(static_cast<unsigned char>(text[index]))) {
            ++index;
            continue;
        }
        std::size_t run = index;
        while (run < text.size() && std::isdigit(static_cast<unsigned char>(text[run]))) { ++run; }
        std::size_t probe = run;
        while (probe < text.size() && is_space(text[probe])) { ++probe; }
        if (probe < text.size() && (text[probe] == 'x' || text[probe] == 'X' ||
                                    text[probe] == ':' || text[probe] == '*')) {
            ++probe;
            while (probe < text.size() && is_space(text[probe])) { ++probe; }
            if (probe < text.size() && std::isdigit(static_cast<unsigned char>(text[probe]))) {
                return true;
            }
        }
        index = run;
    }
    return false;
}

[[nodiscard]] std::string string_field(const RequestJson& record, const char* name,
                                       const std::string& field) {
    if (!record.contains(field)) { bad_answer(std::string("the answer has no ") + name); }
    const auto& value = record.at(field);
    if (!value.is_string()) { bad_answer(std::string("the answer's ") + name + " is not a string"); }
    return value.get<std::string>();
}

} // namespace

EnhancerAnswer validate_enhancer_answer(const RequestJson& reply,
                                        const std::size_t reference_count) {
    if (!reply.is_object()) { bad_answer("the answer is not a JSON object"); }
    if (reply.contains("parse_ok")) {
        const auto& flag = reply.at("parse_ok");
        if (!flag.is_boolean()) { bad_answer("parse_ok is not a boolean"); }
        if (!flag.get<bool>()) {
            bad_answer("its answer did not parse as the expected JSON object");
        }
    }

    EnhancerAnswer answer;
    answer.rewritten_prompt = string_field(reply, "rewritten_prompt", "rewritten_prompt");
    answer.wh_ratio         = string_field(reply, "wh_ratio", "wh_ratio");
    answer.ratio_follow     = string_field(reply, "ratio_follow", "ratio_follow");
    if (reply.contains("thinking")) {
        const auto& thinking = reply.at("thinking");
        if (!thinking.is_string()) { bad_answer("thinking is not a string"); }
        answer.thinking = thinking.get<std::string>();
    }
    if (reply.contains("new_tokens")) {
        const auto& tokens = reply.at("new_tokens");
        if (!tokens.is_number_integer()) { bad_answer("new_tokens is not an integer"); }
        answer.new_tokens = tokens.get<std::int64_t>();
    }

    // Trim: a model that pads its answer with whitespace said the same thing.
    const auto trim = [](std::string& text) {
        const auto first = text.find_first_not_of(" \t\r\n\v\f");
        if (first == std::string::npos) {
            text.clear();
            return;
        }
        const auto last = text.find_last_not_of(" \t\r\n\v\f");
        text = text.substr(first, last - first + 1);
    };
    trim(answer.rewritten_prompt);
    trim(answer.wh_ratio);
    trim(answer.ratio_follow);

    if (answer.rewritten_prompt.empty()) { bad_answer("rewritten_prompt is empty"); }
    if (answer.rewritten_prompt.size() > kMaxRewrittenPrompt) {
        bad_answer("rewritten_prompt is longer than " + std::to_string(kMaxRewrittenPrompt) +
                   " characters");
    }
    // One paragraph: the contract is a single block of prose (refs/q21_system_prompt_edit.txt:185-192).
    if (answer.rewritten_prompt.find('\n') != std::string::npos ||
        answer.rewritten_prompt.find('\r') != std::string::npos) {
        bad_answer("rewritten_prompt spans more than one paragraph");
    }
    if (names_size_or_ratio(answer.rewritten_prompt)) {
        bad_answer("rewritten_prompt carries a resolution or an aspect ratio, which belong only in "
                   "wh_ratio or ratio_follow");
    }

    const bool has_ratio  = !answer.wh_ratio.empty();
    const bool has_follow = !answer.ratio_follow.empty();
    if (has_ratio && has_follow) {
        bad_answer("both wh_ratio and ratio_follow were answered; exactly one may carry a value");
    }
    if (!has_ratio && !has_follow && reference_count == 0) {
        // Text-to-image has no picture to follow, so an answer with neither names no canvas at all.
        bad_answer("neither wh_ratio nor ratio_follow was answered");
    }
    if (has_ratio) {
        try {
            (void)parse_image_aspect_ratio(answer.wh_ratio);
        } catch (const ApiException& exception) {
            bad_answer("wh_ratio is not a usable \"W:H\" aspect (" + exception.error().message + ")");
        }
    }
    if (has_follow) {
        std::size_t index = 0;
        if (!parse_image_reference_tag(answer.ratio_follow, reference_count, index)) {
            bad_answer("ratio_follow does not name one of the " + std::to_string(reference_count) +
                       " references as <imageN>");
        }
    }
    return answer;
}

PromptEnhancer::PromptEnhancer(std::string base_url, const std::chrono::milliseconds timeout,
                               std::string_view prompt_enhancer_model)
    : base_url_(std::move(base_url)),
      timeout_(timeout),
      prompt_enhancer_model_(prompt_enhancer_model) {}

namespace {
// Split "http://host:port" (or a bare "host:port") into the two parts httplib::Client wants. A URL
// with a path, a query or a second colon is a misconfigured flag, not something to guess about.
struct Endpoint {
    std::string host;
    int port = 0;
};

[[nodiscard]] Endpoint split_endpoint(const std::string& base_url) {
    std::string value = base_url;
    if (const auto scheme = value.find("://"); scheme != std::string::npos) {
        value = value.substr(scheme + 3);
    }
    if (value.find('/') != std::string::npos) {
        enhancer_unavailable("the configured prompt enhancer URL must be a host:port with no path");
    }
    const auto colon = value.rfind(':');
    if (colon == std::string::npos) {
        enhancer_unavailable("the configured prompt enhancer URL must name a port");
    }
    Endpoint endpoint;
    endpoint.host = value.substr(0, colon);
    const std::string port = value.substr(colon + 1);
    // At most five digits before converting: a longer run is out of any port's range, and stoll would
    // say so with an exception type the route has no mapping for.
    if (endpoint.host.empty() || port.empty() || port.size() > 5 ||
        port.find_first_not_of("0123456789") != std::string::npos) {
        enhancer_unavailable("the configured prompt enhancer URL is not host:port");
    }
    const long long number = std::stoll(port);
    if (number <= 0 || number > 65535) {
        enhancer_unavailable("the configured prompt enhancer URL names a port outside 1-65535");
    }
    endpoint.port = static_cast<int>(number);
    return endpoint;
}

// The one place a sidecar's silence becomes an ApiError. httplib hands back an empty Result for a
// refused or timed-out connection, which is "not started"/"wrong port" to an operator and reads that
// way here; a reply with a body is the worker's own words.
[[nodiscard]] RequestJson call(httplib::Client& client, const Endpoint& endpoint,
                               const std::string& path, const RequestJson& body,
                               const std::string& what) {
    const auto result = client.Post(path, body.is_null() ? "{}" : body.dump(), "application/json");
    if (!result) {
        enhancer_unavailable(what + " is not answering at " + endpoint.host + ":" +
                             std::to_string(endpoint.port) + " (" +
                             httplib::to_string(result.error()) + "); start "
                             "tools/prompt_enhancer/pe_worker.py or send the request without "
                             "prompt_enhance");
    }
    if (result->status < 200 || result->status >= 300) {
        std::string detail;
        try {
            const auto parsed = RequestJson::parse(result->body);
            if (parsed.is_object() && parsed.contains("error") && parsed.at("error").is_string()) {
                detail = ": " + parsed.at("error").get<std::string>();
            }
        } catch (const std::exception&) { /* the body is not the worker's JSON; keep the status */ }
        throw ApiException{ApiError{500, "server_error",
                                    what + " answered HTTP " + std::to_string(result->status) +
                                        detail,
                                    std::string(kFieldParam), std::string(kFailedCode)}};
    }
    try {
        return RequestJson::parse(result->body);
    } catch (const std::exception&) {
        throw ApiException{ApiError{500, "server_error", what + " answered something that is not JSON",
                                    std::string(kFieldParam), std::string(kFailedCode)}};
    }
}

// Reads one number out of the worker's own words, or `absent` when the field is missing or is not a
// number. The worker answers these fields with -1 when it has no CUDA context to measure, which is
// exactly the caller's "holds nothing", so a missing field and a negative one must not be confused
// with a crash.
[[nodiscard]] std::int64_t number_or(const RequestJson& reply, const char* field,
                                     const std::int64_t absent) {
    try {
        if (!reply.is_object() || !reply.contains(field) || !reply.at(field).is_number()) {
            return absent;
        }
        return reply.at(field).get<std::int64_t>();
    } catch (const std::exception&) {
        return absent;
    }
}

// What the sidecar's own /health says this process still has on the card: torch.cuda.memory_reserved()
// -- the bytes nothing but its CUDA context can hand back. A sidecar that is not there to ask, a body
// that is not JSON and a worker that never imported torch (which is what a respawned process answers)
// are all zero here, because to serve they all mean the same thing: this process holds nothing the
// picture cannot have.
[[nodiscard]] std::int64_t reserved_by_the_sidecar(const std::string& base_url,
                                                   const std::chrono::milliseconds bound) {
    try {
        const Endpoint endpoint = split_endpoint(base_url);
        httplib::Client client(endpoint.host, endpoint.port);
        client.set_connection_timeout(bound);
        client.set_read_timeout(bound);
        const auto result = client.Get("/health");
        if (!result || result->status < 200 || result->status >= 300) { return 0; }
        const auto reply = RequestJson::parse(result->body);
        return number_or(reply, "reserved_mib", 0);
    } catch (const std::exception&) {
        return 0;                                          // silence is a card with nothing on it
    }
}
} // namespace

bool PromptEnhancer::healthy() const {
    if (!configured()) { return false; }
    try {
        const Endpoint endpoint = split_endpoint(base_url_);
        httplib::Client client(endpoint.host, endpoint.port);
        const auto bound = timeout_ < kHealthBound ? timeout_ : kHealthBound;
        client.set_connection_timeout(bound);
        client.set_read_timeout(bound);
        const auto result = client.Get("/health");
        if (!result || result->status != 200) { return false; }
        const auto reply = RequestJson::parse(result->body);
        return reply.is_object() && reply.contains("ok") && reply.at("ok").is_boolean() &&
               reply.at("ok").get<bool>();
    } catch (const std::exception&) {
        return false;
    }
}

RequestJson PromptEnhancer::post(const char* path, const RequestJson& body) const {
    if (!configured()) {
        // The model named here is the selected family's, carried in at construction -- the same name
        // /v1/capabilities publishes for this process, so the refusal and the document cannot point at
        // two rewriters. A family that ships none is told it has none, in the same words that say what
        // to do about it.
        std::string message = "this build has no prompt enhancer configured";
        if (!prompt_enhancer_model_.empty()) {
            message += "; the family's is " + prompt_enhancer_model_;
        }
        message += ", and in its absence the client writes the instruction itself (see GET "
                   "/v1/capabilities image_edit.instruction)";
        enhancer_unavailable(std::move(message));
    }
    const Endpoint endpoint = split_endpoint(base_url_);
    httplib::Client client(endpoint.host, endpoint.port);
    client.set_connection_timeout(timeout_);
    client.set_read_timeout(timeout_);
    return call(client, endpoint, path, body,
                "the prompt enhancer at " + base_url_);
}

void PromptEnhancer::load() const {
    (void)post("/load", RequestJson::object());
}

// Do not return from this until the card is actually back.
//
// The rewriter is a separate process (tools/prompt_enhancer/pe_worker.py), and the only thing that
// takes its bytes off the card is its CUDA context dying. /unload is its best effort: it drops the
// model, undoes the patches, collects twice, empties its cache and -- when a block still survives --
// sets _respawn and lets watch_parent() replace the process image AFTER the answer has gone out
// (pe_worker.py:735-779, :1136-1163). So the reply that says "ok, loaded: false" can precede the
// release by up to its 5 s tick plus a 1 s drain.
//
// Serving the picture immediately after that reply is what made this fail. Measured 2026-11-29 on the
// RTX 5090 with the quantized rewriter: the rewrite ran (~7 min), /unload answered ok, and the
// picture's own admission refused with "the image job needs 4752 MiB; the model can yield 5312 MiB
// with 0 MiB already free" -- every one of those MiB accounted for by segments the sidecar's dying
// context still owned. The route's Releaser (image_generation_service.cpp:1113-1120) promises the
// card to the picture; a promise that is true only after the fact is the bug, not the gate.
//
// The worker tells serve when it is done (reserved_mib/allocated_mib in the /unload reply), so the
// normal case costs nothing extra; only a release that did not land turns into a bounded poll on
// /health, which a respawn answers as soon as the new image is up -- or by being gone, which is the
// same answer. Going past the bound is not a failure here: the picture's net over the DELIVERED bytes
// is the check that refuses, fail-closed, and the worker's idle timer remains the backstop.
void PromptEnhancer::unload() const {
    const auto reply = post("/unload", RequestJson::object());
    if (number_or(reply, "reserved_mib", std::numeric_limits<std::int64_t>::max()) <=
            kEnhancerReleaseFloorMiB &&
        number_or(reply, "allocated_mib", std::numeric_limits<std::int64_t>::max()) <=
            kEnhancerReleaseFloorMiB) {
        return;
    }
    const auto deadline = std::chrono::steady_clock::now() + kReleaseWaitBound;
    while (std::chrono::steady_clock::now() < deadline) {
        if (reserved_by_the_sidecar(base_url_, kHealthBound) <= kEnhancerReleaseFloorMiB) { return; }
        std::this_thread::sleep_for(kReleasePoll);
    }
}

EnhancerAnswer PromptEnhancer::rewrite(const std::string& prompt,
                                       const std::vector<std::string>& images_base64,
                                       const std::uint64_t seed,
                                       const std::size_t reference_count) const {
    RequestJson body = RequestJson::object();
    body["prompt"]   = prompt;
    body["images"]   = images_base64;
    body["seed"]     = seed;
    const auto reply = post("/rewrite", body);
    return validate_enhancer_answer(reply, reference_count);
}

} // namespace infernix::serve

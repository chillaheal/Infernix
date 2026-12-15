// Inkling 2's thinking-budget capacity room against its own capacity check, at the seam the Engine's Clamp leg uses
// (src/runtime/engine/engine_core.h): the leg takes from the output session the room a thinking budget needs past
// itself, sets the budget to effective_output - room, rebuilds the session and re-validates it at effective_output.
// The clamped budget therefore passes exactly when the room the leg takes is the room validate_generation_capacity
// asks, which is the family's own knowledge: the thinking block's two-token header (<|message_model|>
// <|content_thinking|>), which the budget does not count, the control and one post-close model token
// (thinking_close_tokens). A room that is not that leaves a Clamp-policy request that cannot be planned.
// (host only: the session is built from OutputSession::Settings with a synthetic tokenizer, no device, no artifact)

#include "models/inkling2/frontend/output_session.h"
#include "text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

namespace ink = infernix::models::inkling2;
using infernix::TokenId;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

bool throws(const std::function<void()>& body) {
    try {
        body();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

nlohmann::json added(int id, std::string content) {
    return nlohmann::json{{"id", id},
                          {"content", std::move(content)},
                          {"single_word", false},
                          {"lstrip", false},
                          {"rstrip", false},
                          {"normalized", false},
                          {"special", true}};
}

// The tokenizer the session's Settings needs: Inkling 2's block markers as added tokens. The capacity check reads the
// budget and the control's size alone, so the vocabulary is the smallest one the Tokenizer accepts.
std::shared_ptr<const infernix::text::Tokenizer> fixture_tokenizer() {
    static const nlohmann::json tokens = nlohmann::json::array(
        {added(100, "<|message_model|>"), added(101, "<|content_thinking|>"), added(102, "<|content_text|>"),
         added(103, "<|content_tool_error|>"), added(104, "<|content_invoke_tool_text|>"),
         added(105, "<|content_invoke_tool_json|>"), added(106, "<|end_message|>"),
         added(107, "<|content_model_end_sampling|>")});
    static const std::string tokenizer_json = nlohmann::json{
        {"model", {{"type", "BPE"}, {"vocab", {{"a", 0}, {"b", 1}, {"ab", 2}}}, {"merges", nlohmann::json::array()}}},
        {"added_tokens", tokens}}.dump();
    static const std::string tokenizer_config_json = [] {
        nlohmann::json decoder = nlohmann::json::object();
        for (const nlohmann::json& token : tokens) {
            nlohmann::json value = token;
            value.erase("id");
            decoder[std::to_string(token.at("id").get<int>())] = std::move(value);
        }
        return nlohmann::json{{"added_tokens_decoder", std::move(decoder)}}.dump();
    }();
    static const std::string generation_config_json = R"({"eos_token_id":107})";
    // The statics above outlive this, so the resources the Tokenizer reads from stay alive as long as it does.
    static const std::shared_ptr<const infernix::text::Tokenizer> instance =
        std::make_shared<const infernix::text::Tokenizer>(infernix::text::TokenizerResources{
            .tokenizer_json         = tokenizer_json,
            .tokenizer_config_json  = tokenizer_config_json,
            .generation_config_json = generation_config_json,
            .pipeline               = infernix::text::TokenizerPipeline::Inkling});
    return instance;
}

ink::OutputMarkers fixture_markers() {
    ink::OutputMarkers markers;
    markers.message_model = 100;
    markers.thinking      = 101;
    markers.content       = {102, 103, 104};
    markers.tool_call     = 105;
    markers.end_message   = 106;
    markers.end_of_turn   = 107;
    return markers;
}

// A session under a thinking budget, framed as the Frontend frames one: the control is the budget's text and then
// <|end_message|>, which the session's constructor requires as its last token.
ink::OutputSession budget_session(std::uint32_t budget, std::size_t control_tokens) {
    const ink::OutputMarkers markers = fixture_markers();
    std::vector<TokenId> control(control_tokens, 2);
    control.back()        = markers.end_message;
    ink::OutputSession::Settings settings;
    settings.tokenizer        = fixture_tokenizer();
    settings.markers          = markers;
    settings.policy.token_ids = {markers.end_of_turn};
    settings.thinking.budget  = budget;
    settings.thinking_control = std::make_shared<const std::vector<TokenId>>(std::move(control));
    return ink::OutputSession(std::move(settings));
}

// The room a budget needs past itself, as the Engine's Clamp leg takes it from the session.
std::uint32_t clamp_room(const ink::OutputSession& session) {
    return session.thinking_control_suffix_size() + 1U;
}

void clamp_case(std::uint32_t budget, std::size_t control_tokens) {
    const ink::OutputSession session = budget_session(budget, control_tokens);
    const std::string label          = "budget " + std::to_string(budget) + ", control " + std::to_string(control_tokens);
    const std::uint32_t room         = clamp_room(session);
    check(room == ink::thinking_close_tokens(control_tokens),
          "the room the Clamp leg takes is not the family's thinking_close_tokens: " + label);
    // The clamped budget is the largest one that fits: the capacity check accepts a budget with exactly its room past
    // it and refuses one token less.
    const std::uint32_t effective = budget + room;
    check(!throws([&] { session.validate_generation_capacity(effective); }),
          "the capacity check refused the budget plus the room the Clamp leg gives it: " + label);
    check(throws([&] { session.validate_generation_capacity(effective - 1U); }),
          "the capacity check accepted one token less than the room it asks: " + label);
    // The leg's own route: a session of the clamped budget validates at the capacity it was clamped for, and one of a
    // budget one token above it does not (that is the boundary the clamped value sits on).
    check(!throws([&] { budget_session(effective - room, control_tokens).validate_generation_capacity(effective); }),
          "the clamped budget did not pass the capacity check the leg re-validates: " + label);
    check(throws([&] {
              budget_session(effective - room + 1U, control_tokens).validate_generation_capacity(effective);
          }),
          "the capacity check accepted a budget one token above the clamped one: " + label);
}

} // namespace

int main() {
    try {
        // The canonical control with no --thinking-budget-message is <|end_message|> alone (the shape
        // test_frontend_real.cpp:321 measures on the real tokenizer): the room past a budget is the block's header,
        // the control and one model token, four positions.
        check(clamp_room(budget_session(1000U, 1U)) == 4U, "the bare control's room is not four positions");
        for (const std::size_t control_tokens : {1U, 2U, 5U}) {
            for (const std::uint32_t budget : {1U, 7U, 1000U}) {
                clamp_case(budget, control_tokens);
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: uncaught: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}

// The n-gram row gate's launch window on a gated round (the plain-decode and verify paths'
// GateRelease placement). The test-only fault (ProgramImpl::gate_launch_window_fault) rethrows
// once from inside run_decode / the verify round, right after the round's gated n-gram upload is
// enqueued. The round must fail with the injected error's class, publish the round's gate word
// (over zeroed rows, so the stream drains), and leave the Engine serving: a gate left unpublished
// spins to kPinnedGateTimeoutNs (120 s) and traps, whose sticky cudaErrorLaunchFailure ends every
// later request -- the crash the guard's placement prevents.
//
// Skips unless INFERNIX_QWEN4_ARTIFACT names a Qwen4Exp artifact (INFERNIX_QWEN4_NGRAM: its
// n-gram volume, default <artifact>.ngram).
//
//   infernix_qwen4_exp_gate_launch_window_real_test [--plain] [--mtp]
//   (default: both; --plain drives run_decode's window, --mtp drives the verify round's)

#include "models/qwen4_exp/program/program_impl.h"
#include "infernix/engine.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix::models::qwen4_exp::detail;

constexpr std::uint32_t kPrompt  = 512;
constexpr std::uint32_t kOutputs = 24;
constexpr const char* kFault     = "injected gate launch-window fault";

std::vector<infernix::TokenId> synthetic_tokens(std::size_t count, std::uint32_t seed) {
    std::vector<infernix::TokenId> tokens;
    tokens.reserve(count);
    std::uint32_t state = seed * 2654435761U + 1U;
    for (std::size_t i = 0; i < count; ++i) {
        state = state * 1664525U + 1013904223U;
        tokens.push_back(static_cast<infernix::TokenId>(1000U + (state >> 8U) % 30000U));
    }
    return tokens;
}

infernix::RequestOptions greedy(std::uint32_t outputs) {
    infernix::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.stop.include_model_defaults       = false;
    return options;
}

int check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    return ok ? 0 : 1;
}

// One mode's scenario: warm the graphs, throw from the launch window of a gated round, and show
// the Engine keeps serving afterwards (the gate published, the context intact).
int run_mode(const char* artifact, const char* ngram, bool mtp) {
    std::printf("== %s\n", mtp ? "MTP drafter (verify rounds)" : "plain decode");
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (ngram != nullptr && *ngram != '\0') { options.ngram_volume_path = ngram; }
    options.max_context     = 2048;
    options.kv_capacity     = infernix::KvCapacityPolicy::explicit_capacity(1024);
    options.prefill_chunk   = 512;
    options.max_concurrency = 1;
    if (mtp) {
        options.speculative.backend      = infernix::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 3;
    }
    infernix::Engine engine(options);

    // Warm-up: its rounds capture the graphs, so later rounds take the gated launch (a graph
    // ready, its rows read on the device).
    const auto warm_prompt = synthetic_tokens(kPrompt, 1U);
    const auto warm        = engine.generate(engine.prepare_tokens(warm_prompt), greedy(kOutputs));
    int failures           = 0;
    failures += check(warm.generated_token_ids.size() == kOutputs, "the warm-up run generates every token");
    failures += check(!engine.has_failed(), "the Engine serves after the warm-up");

    // The injected round: a fresh prompt (its rows are not cached, so the round is gated), and
    // enough outputs to reach a decode (plain) or verification (MTP) round after the prefill.
    const auto injected_prompt = synthetic_tokens(kPrompt, 2U);
    ProgramImpl::gate_launch_window_fault = std::make_exception_ptr(std::runtime_error(kFault));
    bool kept_class                       = false;
    try {
        engine.generate(engine.prepare_tokens(injected_prompt), greedy(kOutputs));
        std::printf("  FAIL the injected round did not throw\n");
        ++failures;
    } catch (const std::runtime_error& error) {
        kept_class = std::strcmp(error.what(), kFault) == 0;
        if (!kept_class) { std::printf("  FAIL the round failed as: %s\n", error.what()); }
    } catch (const std::exception& error) {
        std::printf("  FAIL the round failed as %s: %s\n", typeid(error).name(), error.what());
    }
    ProgramImpl::gate_launch_window_fault = nullptr; // the fault is consumed by the throw; belt and braces
    failures += check(kept_class, "the round fails as the injected error's class");
    failures += check(ProgramImpl::gate_launch_window_fault == nullptr, "the fault is consumed by the throw");

    // The gate published over zeroed rows: the enqueued kernel drained, the context survived, and
    // the Engine serves a fresh request to completion. An unpublished gate traps 120 s into its
    // spin, and the sticky launch failure ends this run.
    const auto recovery_prompt = synthetic_tokens(kPrompt, 3U);
    const auto recovery        = engine.generate(engine.prepare_tokens(recovery_prompt), greedy(kOutputs));
    failures += check(recovery.generated_token_ids.size() == kOutputs,
                      "a fresh request completes after the failed round (the gate published, no context loss)");
    failures += check(!engine.has_failed(), "the Engine is not failed after the failed round");
    return failures;
}

} // namespace

int main(int argc, char** argv) {
    const char* artifact = std::getenv("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: INFERNIX_QWEN4_ARTIFACT is not set\n");
        return 77;
    }
    const char* ngram = std::getenv("INFERNIX_QWEN4_NGRAM");
    bool plain = true, mtp = true;
    if (argc > 1) {
        plain = mtp = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--plain") { plain = true; }
            if (arg == "--mtp") { mtp = true; }
        }
    }
    if (!plain && !mtp) {
        std::fprintf(stderr, "no mode selected\n");
        return 1;
    }
    int failures = 0;
    if (plain) { failures += run_mode(artifact, ngram, /*mtp=*/false); }
    if (mtp) { failures += run_mode(artifact, ngram, /*mtp=*/true); }
    std::printf("%s\n", failures == 0 ? "gate launch window: PASS" : "gate launch window: FAIL");
    return failures == 0 ? 0 : 1;
}

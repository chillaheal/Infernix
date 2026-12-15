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
//   infernix_qwen4_exp_gate_launch_window_real_test --watchdog
//   (no flags: --plain --mtp together; --plain drives run_decode's window, --mtp drives the verify
//   round's, --watchdog stalls the host inside one window past the gate's bound; see run_watchdog.
//   --watchdog runs alone: it sets a switch the registry reads once per process, so a shared process
//   would run it against the default bound; main refuses the combination.)

#include "models/qwen4_exp/program/program_impl.h"
#include "runtime/contract/execution.h"
#include "infernix/engine.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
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
    // Construction is outside the scenario's own try/catch below: an Engine that throws here (an
    // unmet RAM or VRAM prerequisite on a busy machine) would escape main and abort the process
    // with no message, which is indistinguishable from the crash this test exists to catch.
    std::unique_ptr<infernix::Engine> engine;
    try {
        engine = std::make_unique<infernix::Engine>(options);
    } catch (const std::exception& error) {
        std::printf("  FAIL engine construction threw %s\n", error.what());
        return 1;
    }

    // Warm-up: its rounds capture the graphs, so later rounds take the gated launch (a graph
    // ready, its rows read on the device).
    const auto warm_prompt = synthetic_tokens(kPrompt, 1U);
    const auto warm        = engine->generate(engine->prepare_tokens(warm_prompt), greedy(kOutputs));
    int failures           = 0;
    failures += check(warm.generated_token_ids.size() == kOutputs, "the warm-up run generates every token");
    failures += check(!engine->has_failed(), "the Engine serves after the warm-up");

    // The injected round: a fresh prompt (its rows are not cached, so the round is gated), and
    // enough outputs to reach a decode (plain) or verification (MTP) round after the prefill.
    const auto injected_prompt = synthetic_tokens(kPrompt, 2U);
    // The recoverable class: a plain std::runtime_error from a round is the FATAL class
    // (runtime/contract/execution.h:12-18), so the Engine would fail, refuse the request below, and the
    // uncaught throw at main would abort the process.
    ProgramImpl::gate_launch_window_fault =
        std::make_exception_ptr(infernix::runtime::RecoverableExecutionError(kFault));
    bool kept_class                       = false;
    try {
        engine->generate(engine->prepare_tokens(injected_prompt), greedy(kOutputs));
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
    bool recovery_threw        = false;
    std::size_t recovery_tokens = 0;
    try {
        const auto recovery = engine->generate(engine->prepare_tokens(recovery_prompt), greedy(kOutputs));
        recovery_tokens     = recovery.generated_token_ids.size();
    } catch (const std::exception& error) {
        recovery_threw = true;
        std::printf("  the request after the failed round threw %s\n", error.what());
    }
    failures += check(!recovery_threw && recovery_tokens == kOutputs,
                      "a fresh request completes after the failed round (the gate published, no context loss)");
    failures += check(!engine->has_failed(), "the Engine is not failed after the failed round");
    return failures;
}

// The watchdog's contract: a host stall inside a gated round's launch window that outlasts the gate's
// bound must fail the request, not the CUDA context. INFERNIX_TMP_GATE_TIMEOUT_MS shortens the bound
// (the gate node's device-side deadline and the host watchdog's own), and
// ProgramImpl::gate_launch_window_stall_ns stands in the window once, at the same boundary the fault
// above rethrows from. Without the watchdog the node traps at the bound: the context is lost, every
// later CUDA call answers cudaErrorLaunchFailure and the process fastfails 0xc0000409 -- the serve
// crash. With it the round throws a RecoverableExecutionError, the Engine is not failed, and a fresh
// request completes.
int run_watchdog(const char* artifact, const char* ngram) {
    std::printf("== watchdog (host stall past the gate bound)\n");
#ifdef _WIN32
    _putenv_s("INFERNIX_TMP_GATE_TIMEOUT_MS", "2000");
#else
    setenv("INFERNIX_TMP_GATE_TIMEOUT_MS", "2000", 1);
#endif
    // The serve runs --log-level info, so a field stall is only findable after the fact if the
    // request's gate-window max is an info record: the debug detail never reaches the log.
    std::vector<std::string> info_diagnostics;
    // Read at construction, so the env is set before the Engine is built.
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (ngram != nullptr && *ngram != '\0') { options.ngram_volume_path = ngram; }
    options.max_context     = 2048;
    options.kv_capacity     = infernix::KvCapacityPolicy::explicit_capacity(1024);
    options.prefill_chunk   = 512;
    options.max_concurrency = 1;
    options.diagnostic_observer = infernix::DiagnosticObserver{
        .callback = [&info_diagnostics](const infernix::Diagnostic& diagnostic) {
            if (diagnostic.level == infernix::DiagnosticLevel::Info) {
                info_diagnostics.push_back(diagnostic.message);
            }
        }};
    std::unique_ptr<infernix::Engine> engine;
    try {
        engine = std::make_unique<infernix::Engine>(options);
    } catch (const std::exception& error) {
        std::printf("  FAIL engine construction threw %s\n", error.what());
        return 1;
    }

    const auto warm_prompt = synthetic_tokens(kPrompt, 1U);
    const auto warm        = engine->generate(engine->prepare_tokens(warm_prompt), greedy(kOutputs));
    int failures           = 0;
    failures += check(warm.generated_token_ids.size() == kOutputs, "the warm-up run generates every token");
    failures += check(!engine->has_failed(), "the Engine serves after the warm-up");

    // The stalled round: a fresh prompt (its rows are not cached, so the round is gated), a stall of
    // three times the bound inside the window.
    ProgramImpl::gate_launch_window_stall_ns = 6000ULL * 1000 * 1000;
    const auto stalled_prompt                = synthetic_tokens(kPrompt, 2U);
    bool kept_class                          = false;
    try {
        engine->generate(engine->prepare_tokens(stalled_prompt), greedy(kOutputs));
        std::printf("  FAIL the stalled round did not throw\n");
        ++failures;
    } catch (const std::runtime_error& error) {
        // The watchdog's own message: it names the stalled host publisher and the rows it published over.
        // "zeroed rows" is the watchdog path's signature -- the GateRelease destructor publishes over
        // zeroed rows silently, and the injected fault's text is the test's own string.
        const auto* recoverable = dynamic_cast<const infernix::runtime::RecoverableExecutionError*>(&error);
        kept_class              = recoverable != nullptr && std::strstr(error.what(), "zeroed rows") != nullptr;
        if (!kept_class) { std::printf("  FAIL the stalled round failed as: %s\n", error.what()); }
    } catch (const std::exception& error) {
        std::printf("  FAIL the stalled round failed as %s: %s\n", typeid(error).name(), error.what());
    }
    ProgramImpl::gate_launch_window_stall_ns = 0; // belt and braces: the stall is consumed by the sleep
    failures += check(kept_class, "the stalled round fails as the watchdog's recoverable error");
    failures += check(!engine->has_failed(), "the Engine is not failed by the stalled round");

    // The field's only trace: the request that stalled must report its own worst gate window at the
    // level the serve actually prints.
    bool window_named = false;
    for (const std::string& message : info_diagnostics) {
        if (message.find("host window max") != std::string::npos) { window_named = true; }
    }
    failures += check(window_named,
                      "the request's gate-window max is not published at info level");

    // The context survived: the same Engine serves a fresh request to completion. A trapped gate
    // reaches this call as cudaErrorLaunchFailure, which ends the process (the field crash).
    const auto recovery_prompt = synthetic_tokens(kPrompt, 3U);
    std::size_t recovery_tokens = 0;
    bool recovery_threw         = false;
    try {
        const auto recovery = engine->generate(engine->prepare_tokens(recovery_prompt), greedy(kOutputs));
        recovery_tokens     = recovery.generated_token_ids.size();
    } catch (const std::exception& error) {
        recovery_threw = true;
        std::printf("  the request after the stalled round threw %s\n", error.what());
    }
    failures += check(!recovery_threw && recovery_tokens == kOutputs,
                      "a fresh request completes after the stalled round (no context loss)");
    failures += check(!engine->has_failed(), "the Engine serves after the stalled round");
#ifdef _WIN32
    _putenv_s("INFERNIX_TMP_GATE_TIMEOUT_MS", "");
#else
    unsetenv("INFERNIX_TMP_GATE_TIMEOUT_MS");
#endif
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
    bool plain = true, mtp = true, watchdog = false; // --watchdog is never a default: see the guard below
    if (argc > 1) {
        plain = mtp = watchdog = false;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--plain") { plain = true; }
            if (arg == "--mtp") { mtp = true; }
            if (arg == "--watchdog") { watchdog = true; }
        }
    }
    if (!plain && !mtp && !watchdog) {
        std::fprintf(stderr, "no mode selected\n");
        return 1;
    }
    if (watchdog && (plain || mtp)) {
        // The watchdog scenario sets INFERNIX_TMP_GATE_TIMEOUT_MS, and the switch registry reads every
        // switch's raw value ONCE per process (core/temporary_switches.cpp:252-264: a function-local
        // static snapshot), so the value only reaches an Engine constructed before the switches were
        // resolved. Running the scenarios in one process leaves the watchdog's bound at its default
        // (120 s), the injected 6 s stall unbounded, and the scenario failing with messages that
        // describe the harness instead of the engine (observed 2026-12-04).
        std::fprintf(stderr, "--watchdog must run on its own: the gate bound is read once per process\n");
        return 1;
    }
    int failures = 0;
    if (plain) { failures += run_mode(artifact, ngram, /*mtp=*/false); }
    if (mtp) { failures += run_mode(artifact, ngram, /*mtp=*/true); }
    if (watchdog) { failures += run_watchdog(artifact, ngram); }
    std::printf("%s\n", failures == 0 ? "gate launch window: PASS" : "gate launch window: FAIL");
    return failures == 0 ? 0 : 1;
}

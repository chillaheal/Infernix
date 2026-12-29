// "the Engine made no progress for 120 s while holding requests": an interlude that preempts a request in
// Prefill must hand it back, not park it. The production symptom, from a real serve console (the ids there
// are one paused request, Request::id == 4; the state string prints one id per entry):
//
//   [warning] engine | no progress for 60 s while holding requests: no service turn; paused: 4; 0 queued
//   [error]   engine | the Engine made no progress for 120 s while holding requests: failed 1 running request(s); the Engine keeps serving
//   [error]   req#1 failed during generation | anthropic | HTTP 500 | internal error: the Engine made no progress for 120 s
//
// The state that has no exit: the image lane's interlude preempts a request that is in Prefill
// (preempt_for_interlude, src/runtime/engine/engine_core.h:2278-2300), which pauses it into paused_
// (engine_core.h:2140) WITHOUT taking scheduler pressure. The resume site needs a service-turn owner
// (engine_core.h:3608-3623), Scheduler::progress_owner() returns an owner only under pressure
// (src/runtime/engine/scheduler.h:426-429), and the only setter of pressure is Scheduler::require_progress
// (scheduler.h:433-443), reached only from reserve_resident_units, which walks slots_ -- with every lane
// empty pressure can never be taken, so the owner never exists. Fresh admission is gated on paused_ being
// empty (engine_core.h:3616). Only the 120 s no-progress heal empties it, and it fails the paused request
// with that HTTP 500. The contract this names is the service-turn rule (docs/maintainer/resource-scheduling-and-context-cache.md
// section 5.2): every admitted request, resident OR PAUSED, has a place in the service order and advances
// within a bounded number of turns. A paused request nobody can resume breaks that rule.
//
// The route, on the real Engine: a 20000-token prompt with prefill_chunk 512 keeps the request in Prefill
// long enough that the interlude's preempt finds it there (the test asserts prefilling_requests >= 1 in the
// published RuntimeStats before it closes the door, so a run that never entered Prefill is a failure here,
// not a silent pass). The job then keeps the submit door closed for a measured second, and the test certifies
// the resume: the preempted request COMPLETES, at its baseline ids and its full 300 tokens, within 30 s of the
// door reopening, RuntimeStats::no_progress_recoveries does not move, the watch publishes no no-progress
// warning, and a fresh request afterwards returns the tokens it returned before.
//
// WITHOUT the fix (the resume condition is only scheduler_.progress_owner()): the preempted request stays in
// paused_ with every lane empty and no owner. It returns nothing: the 30 s completion check goes FAIL, the
// thread then lands at ~120 s when the heal fires, with the error "the Engine made no progress for 120 s"
// (the HTTP 500 text above), RuntimeStats::no_progress_recoveries goes up by one, and the watch's warning
// ("no progress for %.0f s while holding requests: no service turn; paused: <id>; ...") is counted. The
// post-scenario checks (the recovery counter, the warning count, the fresh request) then fail as well. The
// red run costs about two minutes: it pays the heal's 120 s.
// WITH the fix (engine_core.h:2497-2509 and 3608-3623 admit the oldest paused request when the Engine holds
// nothing but paused requests): the request resumes on the worker's first cycle after the door reopens,
// Replay recomputes its prompt, it returns exactly its baseline ids inside the 30 s budget, the recovery
// counter and the warning count stay at zero, and the Engine keeps serving.
//
// Needs INFERNIX_QWEN4_ARTIFACT ([INFERNIX_QWEN4_NGRAM]); skips (77) without it; skips (77) with no CUDA
// device. A .cu for the cudaStream_t cast. Run under the blackout (server stopped): this test takes the card.
//
//   INFERNIX_QWEN4_ARTIFACT=part1.infernix [INFERNIX_QWEN4_NGRAM=..ngram] \
//   infernix_qwen4_exp_image_interlude_pause_resume_real_test

#include "infernix/engine.h"

#include "core/vram_budget.h"
#include "models/qwen4/program/program.h"
#include "runtime/expert_offload/vram_monitor.h"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr std::uint64_t kGiB = 1ULL << 30;

// The scenario's shape. The prompt is long and the prefill chunk small so that the request is still walking
// its prompt when the interlude closes the door: that is the only state whose preempt has no pressure behind
// it, which is the state with no exit. 300 output tokens is the family's usual size for a bounded generation.
constexpr std::size_t kPromptTokens = 20000;
constexpr std::uint32_t kPrefillChunk = 512;
constexpr std::uint32_t kOutputTokens = 300;
constexpr std::uint32_t kBaselineTokens = 200;

// How long the job holds the submit door closed, and the slack its measurement allows.
constexpr auto kJobHold = std::chrono::milliseconds(1000);

// The red/green budget. The built-in bounds are 30 s for the warning and 120 s for the heal
// (EngineCore::kNoProgressWarning, kNoProgressRecovery at engine_core.h:4019-4022); both are left at their
// built-in values here, so the red run pays the production heal. 30 s is well under it: a request that has to
// be failed at 120 s can never complete inside this budget, and a resumed one is decoding within a cycle.
constexpr int kCompletionBudgetMs = 30000;
constexpr auto kCompletionBudget  = std::chrono::milliseconds(kCompletionBudgetMs);

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s: %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) { ++failures; }
}

infernix::PromptInput story() {
    infernix::PromptInput input;
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back({.kind = infernix::MessagePartKind::Text,
                             .text = "Write a long story about a lighthouse keeper who befriends a seagull."});
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    return input;
}

infernix::RequestOptions greedy(std::uint32_t tokens) {
    infernix::RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = false;
    // The request must run to its requested length, not stop at a model default: "its expected token count
    // arrives" is the assertion, and an early EOS would satisfy a size check for a request that never decoded.
    request.stop.include_model_defaults       = false;
    return request;
}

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

// Small real device work on the interlude's stream: proves the stream is live while the door is closed.
void tiny_copy(void* image_stream) {
    const cudaStream_t stream = static_cast<cudaStream_t>(image_stream);
    float* device           = nullptr;
    float* pinned           = nullptr;
    bool   ok               = cudaMalloc(&device, sizeof(float)) == cudaSuccess
                          && cudaMallocHost(&pinned, sizeof(float)) == cudaSuccess;
    if (ok) {
        *pinned = 1.0F;
        ok      = cudaMemcpyAsync(device, pinned, sizeof(float), cudaMemcpyHostToDevice, stream) == cudaSuccess
               && cudaStreamSynchronize(stream) == cudaSuccess;
        if (ok) {
            *pinned = 0.0F;
            ok      = cudaMemcpy(pinned, device, sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess
                   && *pinned == 1.0F;
        }
    }
    if (device) { cudaFree(device); }
    if (pinned) { cudaFreeHost(pinned); }
    if (!ok) { throw std::runtime_error("the interlude stream did not carry a 4-byte copy"); }
}

struct LlmRun {
    std::thread thread;
    std::vector<infernix::TokenId> ids;
    std::string error;
    std::atomic<bool> done{false};
};

void start_llm_run(infernix::Engine& engine, LlmRun& run, std::vector<infernix::TokenId> prompt,
                   std::uint32_t tokens) {
    run.thread  = std::thread([&engine, &run, prompt = std::move(prompt), tokens] {
        try {
            run.ids = engine.generate(engine.prepare_tokens(prompt), greedy(tokens)).generated_token_ids;
        } catch (const std::exception& error) {
            run.error = error.what();
        }
        run.done.store(true);
    });
}

// True once the run returned or threw, within `limit`. A red scenario lands at the heal (120 s), so the
// caller joins afterwards: the wait is the assertion, the join is the cleanup.
bool wait_for_run(const LlmRun& run, std::chrono::milliseconds limit) {
    const auto until = std::chrono::steady_clock::now() + limit;
    while (!run.done.load()) {
        if (std::chrono::steady_clock::now() >= until) { return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return true;
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* qwen4 = std::getenv("INFERNIX_QWEN4_ARTIFACT");
    if (qwen4 == nullptr || std::string(qwen4).empty()) {
        std::printf("SKIP: set INFERNIX_QWEN4_ARTIFACT to the Qwen3.8-Flash-Next artifact whose Prefill the "
                    "interlude preempts\n");
        return 77;
    }
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::printf("NO_CUDA_DEVICE\n");
        std::printf("SKIP: no CUDA device; infernix_qwen4_exp_image_interlude_pause_resume_real_test needs a free card, so it skips.\n");
        return 77;
    }
    try {
        auto source = infernix::open_vram_budget_source(0);
        infernix::testing::set_vram_budget_source([&] { return source->query(); });
        infernix::runtime::expert_offload::testing::set_vram_grow_delay(3600.0);

        infernix::EngineOptions options;
        options.artifact_path         = qwen4;
        options.context_cache.enabled = false;
        options.enable_vision         = false;
        // The prompt (20000) plus its 300 output tokens, on the elastic pool the sibling interlude suites use.
        options.max_context           = 40960;
        options.kv_capacity           = infernix::KvCapacityPolicy::explicit_capacity(40960);
        options.kv_cache              = infernix::KvCacheStorage::Int8Group64;
        options.expert_ram_bytes      = 8 * kGiB;
        // A small chunk walks the prompt in 39 units: the Prefill window the preempt has to land inside.
        options.prefill_chunk         = kPrefillChunk;
        // One lane, the family's default (EngineOptions::max_concurrency): the state under test is every lane
        // slot null, which a single preempted request reaches by itself.
        // The watch's own lines, counted, so the red run names the stall it produced.
        std::atomic<int> no_progress_warnings{0};
        options.diagnostic_observer.callback = [&](const infernix::Diagnostic& diagnostic) {
            if (diagnostic.message.find("no progress for") != std::string::npos) { ++no_progress_warnings; }
        };
        if (const char* ngram = std::getenv("INFERNIX_QWEN4_NGRAM")) { options.ngram_volume_path = ngram; }

        infernix::Engine engine(options);
        check(engine.supports_image_interlude(), "the Engine offers the image interlude");
        check(infernix::models::qwen4::testing::has_image_yield_program(), "a Program is loaded to yield from");

        namespace state_ns = infernix::models::qwen4::testing;

        // The two references: the short chat request the Engine keeps serving at the end, and the long prompt
        // the preempted request must return token for token (greedy, so the comparison is exact).
        const auto baseline_story = engine.generate(engine.prepare(story()), greedy(kBaselineTokens)).generated_token_ids;
        check(baseline_story.size() == kBaselineTokens, "baseline generated " + std::to_string(kBaselineTokens) + " tokens");
        const std::vector<infernix::TokenId> long_prompt = synthetic_tokens(kPromptTokens, 41);
        const auto baseline_long = engine.generate(engine.prepare_tokens(long_prompt), greedy(kOutputTokens)).generated_token_ids;
        check(baseline_long.size() == kOutputTokens,
              "the long prompt's reference generated " + std::to_string(kOutputTokens) + " tokens");

        const std::uint64_t recoveries_before = engine.runtime_stats().no_progress_recoveries;

        // ---- the scenario: an interlude that preempts a Prefill, then the resume it must have ----
        std::printf("[pause/resume] preempt a Prefill, hold the door, demand the completion\n");
        LlmRun run;
        start_llm_run(engine, run, long_prompt, kOutputTokens);

        // The precondition, asserted rather than assumed: the request must be in Prefill when the door closes.
        // RuntimeStats publishes it from the worker (engine_metrics.inl's prefilling_requests); a walk of 39
        // chunks is wide enough to sample. No Prefill is no defect and no proof either, so it fails here.
        bool saw_prefill = false;
        for (int sample = 0; sample < 250 && !saw_prefill; ++sample) {
            if (engine.runtime_stats().prefilling_requests >= 1U) { saw_prefill = true; break; }
            if (run.done.load()) { break; } // it finished before the preempt could be aimed at it
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        check(saw_prefill, "the request was in Prefill when the interlude began (RuntimeStats prefilling_requests)");

        const int warnings_before = no_progress_warnings.load();
        bool   door_closed_in_job = false;
        bool   leased_in_job      = false;
        auto   job_wall           = std::chrono::milliseconds::zero();
        const std::uint64_t freed = engine.run_image_interlude(
            8 * kGiB, 0,
            [&](const infernix::ImageInterludeContext& ctx) -> bool {
                const auto started = std::chrono::steady_clock::now();
                check(ctx.freed_bytes > 0, "the yield freed " + std::to_string(ctx.freed_bytes >> 20) + " MiB");
                // The preempt is already committed here: the worker preempts to a yieldable point before it
                // acks the epoch, so the job runs with the Prefill lane in paused_ and every slot null. Print
                // the Engine's last published counters; while the door is held the worker runs no round body,
                // so these are the ones it published on the way into the preempt (diagnostic, not assertion).
                const auto held = engine.runtime_stats();
                std::printf("  counters at the yield: running %u, prefilling %u, paused %u, progress owner %llu\n",
                            held.running_requests, held.prefilling_requests, held.paused_requests,
                            static_cast<unsigned long long>(held.progress_owner_request_id));
                std::this_thread::sleep_for(kJobHold);
                door_closed_in_job = !state_ns::image_interlude_submit_open();
                leased_in_job      = state_ns::image_interlude_state() == 3; // Leased
                tiny_copy(ctx.image_stream);
                job_wall = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                                                 started);
                return true;
            });
        check(freed > 0, "run_image_interlude reports the freed bytes");
        check(door_closed_in_job, "the submit door was closed while the job ran");
        check(leased_in_job, "the Program was Leased while the job ran");
        check(job_wall >= std::chrono::milliseconds(900),
              "the job held the door for a measured " + std::to_string(job_wall.count()) + " ms");
        check(state_ns::image_interlude_state() == 0, "the Program returned to Running");
        check(state_ns::image_interlude_submit_open(), "the submit door reopened");

        // The fingerprint of the state the fix exits: the paused request, no resident, no owner. Sampled
        // because the worker republishes on its first cycle back; printed for the record, and the completion
        // below is the judgement (in the green build this window is one worker cycle, so it is not assertable).
        bool saw_paused_without_owner = false;
        for (int sample = 0; sample < 100; ++sample) {
            const auto after = engine.runtime_stats();
            if (after.paused_requests >= 1U && after.running_requests == 0U && after.prefilling_requests == 0U &&
                after.progress_owner_request_id == 0U) {
                saw_paused_without_owner = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        std::printf("  the state needing a resume (paused, no resident, no service-turn owner) was seen: %s\n",
                    saw_paused_without_owner ? "yes" : "no (the resume beat the first sample)");

        const auto release = std::chrono::steady_clock::now();
        const bool landed  = wait_for_run(run, kCompletionBudget);
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                                                   release);
        check(landed, "the preempted request completed within the " + std::to_string(kCompletionBudgetMs) +
                          "-ms budget (it took " + std::to_string(elapsed.count()) +
                          " ms after the door reopened; without the fix it is failed at the 120 s heal)");
        run.thread.join();
        check(run.error.empty(), "the preempted request returned without an error (error: '" + run.error + "')");
        check(run.ids.size() == kOutputTokens,
              "the preempted request produced its " + std::to_string(kOutputTokens) + " tokens (" +
                  std::to_string(run.ids.size()) + " arrived)");
        check(run.ids == baseline_long, "the preempted request produced the tokens it produces solo");

        check(engine.runtime_stats().no_progress_recoveries == recoveries_before,
              "the Engine's no-progress recovery counter did not move across the scenario (" +
                  std::to_string(recoveries_before) + " -> " + std::to_string(engine.runtime_stats().no_progress_recoveries) +
                  ")");
        check(no_progress_warnings.load() == warnings_before,
              "the no-progress watch published no warning across the scenario (counted " +
                  std::to_string(no_progress_warnings.load() - warnings_before) + ")");

        // ---- the Engine keeps serving: a fresh request returns what it returned before ----
        const auto after_story = engine.generate(engine.prepare(story()), greedy(kBaselineTokens)).generated_token_ids;
        check(after_story == baseline_story, "a fresh request after the interlude is undisturbed");
        check(engine.is_available(), "the Engine reports itself available");

        infernix::testing::set_vram_budget_source({});
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        try { infernix::models::qwen4::testing::end_image_quiesce(); } catch (...) {}
        return 1;
    }
    std::printf(failures == 0 ? "qwen4_exp interlude pause/resume certification passed\n"
                              : "FAIL: %d checks failed\n",
                failures);
    return failures == 0 ? 0 : 1;
}

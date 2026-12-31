// Host pin lease certification. A picture job's DiT block cache has to sit in page-locked host RAM: with a
// pageable source the copy stream's H2D goes through a driver-side bounce that cannot overlap the block's
// own compute, which on the deployed card is the difference between a 40 s and a 200 s denoise loop (measured:
// 195 of 1280 cache objects pageable, block uploads 204.8 s of a 231.3 s job). The bytes are the chat
// model's to give, because its offloaded expert tier claimed the adapter's page-lock budget at startup and
// leaves the lane a few hundred MiB. This test runs the production route (Engine::run_image_interlude, not
// the testing:: trio) with a job that names the bytes its cache needs, and certifies the four things the
// lease has to be:
//
//   1. the job is GRANTED page-locked bytes inside the interlude, and the tier is measurably smaller while
//      the loan is out (so the grant is the tier's own memory, not a number the lease invented);
//   2. the return is registered as a debt only once the loan is handed back, never while it is out;
//   3. the interlude pays that debt BEHIND THE CLOSED SUBMIT DOOR and leaves nothing owing, so chat resumes
//      at the page-locked expert capacity it had before the picture;
//   4. the chat is unharmed: the same request with the same seed generates the same tokens afterwards, and a
//      job that prices no cache is served by the same route with the tier untouched.
//
// Needs INFERNIX_QWEN4_ARTIFACT (the LLM whose tier lends); skips (77) without it and with no CUDA device,
// like the other real interlude tests. A .cu because the interlude seam hands the job a cudaStream_t.
//
//   INFERNIX_QWEN4_ARTIFACT=part1.infernix [INFERNIX_QWEN4_NGRAM=..ngram] \
//   infernix_qwen4_exp_image_interlude_hostpin_real_test

#include "infernix/engine.h"

#include "core/vram_budget.h"
#include "models/qwen4/program/program.h"
#include "runtime/expert_offload/vram_monitor.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

constexpr std::uint64_t kGiB = 1024ULL << 20;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s: %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) { ++failures; }
}

std::string mib(std::uint64_t bytes) { return std::to_string(bytes >> 20) + " MiB"; }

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
    return request;
}

// What one interlude delivered, read from inside the job: the seam's granted bytes and the tier's two
// numbers at the moment the job ran.
struct Observed {
    std::uint64_t freed = 0, granted = 0, pinned = 0, debt = 0;
};

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* qwen4 = std::getenv("INFERNIX_QWEN4_ARTIFACT");
    if (qwen4 == nullptr || std::string(qwen4).empty()) {
        std::printf("SKIP: set INFERNIX_QWEN4_ARTIFACT to the Qwen3.8-Flash-Next artifact whose expert tier "
                    "lends the page-locked host RAM\n");
        return 77;
    }
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
        std::printf("SKIP: no CUDA device; the lease is certified on the card whose page-lock budget the "
                    "expert tier claims.\n");
        return 77;
    }

    int result = 1;
    try {
        auto real = infernix::open_vram_budget_source(0);
        infernix::testing::set_vram_budget_source([&] { return real->query(); });
        // The RAM monitor's own growth is frozen for the whole run: the ONLY mover of the tier's pinned
        // bytes in this test is the lease, so every byte that came back has one witness and a byte that did
        // not is a failure this test can name.
        infernix::runtime::expert_offload::testing::set_vram_grow_delay(3600.0);

        infernix::EngineOptions options;
        options.artifact_path         = qwen4;
        options.context_cache.enabled = false;
        options.enable_vision         = false;
        options.max_context           = 4096;
        options.kv_capacity           = infernix::KvCapacityPolicy::explicit_capacity(4096);
        options.kv_cache              = infernix::KvCacheStorage::Int8Group64;
        // A tier with something to lend: the offload route, which is the deployment the lane competes with.
        options.expert_ram_bytes      = 8 * kGiB;
        if (const char* ngram = std::getenv("INFERNIX_QWEN4_NGRAM")) { options.ngram_volume_path = ngram; }

        infernix::Engine engine(options);
        check(engine.supports_image_interlude(), "the Engine offers the image interlude");
        check(infernix::models::qwen4::testing::has_image_yield_program(), "a Program is loaded to lend from");

        // Warm the tier before measuring it. A Program that never ran leaves its experts unpinned, and an
        // empty tier has nothing to give: the loan would be certified against zero, which is what a model
        // with no tier answers too.
        const auto baseline = engine.generate(engine.prepare(story()), greedy(200)).generated_token_ids;
        check(baseline.size() == 200, "baseline generated 200 tokens");
        const std::uint64_t pinned_before = infernix::models::qwen4::testing::host_pin_pinned_bytes();
        std::printf("expert tier pinned before the job: %s\n", mib(pinned_before).c_str());
        check(pinned_before > 0, "the expert tier holds page-locked host RAM to lend");

        // ---- the loan: a job that names the bytes its weight cache needs ----
        // The ask is the tier's OWN page-locked total, and the reason is the fixture: scarcity is what
        // this certification is about, and free page-lock room is a property of the machine, not of the
        // test. Ask for less than the machine already has and the lease pays out of that room, the tier
        // never moves, and the row below ("the tier gave up N MiB") fails on a roomy machine for a
        // reason that is not the lease's. Ask for the tier's whole total and the shortfall is the
        // tier's, down to its Options::min_slots floor: the grant is then necessarily partial, which is
        // the case that has to be reported honestly.
        const std::uint64_t asked = pinned_before;
        // The margin the interlude adds to the ask before it knocks on the tier's door
        // (src/models/qwen4/program/program.cpp's kHostPinMargin), so the grant can exceed the ask.
        constexpr std::uint64_t kHostPinMargin = 512ULL << 20;
        Observed during;
        const std::uint64_t freed = engine.run_image_interlude(
            1 * kGiB, 0,
            [&](const infernix::ImageInterludeContext& ctx) -> bool {
                during.freed   = ctx.freed_bytes;
                during.granted = ctx.host_pin_granted_bytes;
                // Read INSIDE the job, while the loan is out: the tier's size after the shrink and before
                // any return. This is the observation that makes the grant a fact and not a field write.
                during.pinned = infernix::models::qwen4::testing::host_pin_pinned_bytes();
                during.debt   = infernix::models::qwen4::testing::host_pin_debt_bytes();
                return true;
            },
            60000, asked);

        check(freed > 0, "the VRAM yield freed " + mib(freed) + " for the job");
        check(during.granted > 0, "the lease granted " + mib(during.granted) +
                                     " of page-locked host RAM to the job");
        check(during.granted <= asked + kHostPinMargin,
              "the grant never exceeds the ask plus the interlude's margin (" + mib(during.granted) + " of " +
                  mib(asked) + ")");
        check(during.pinned < pinned_before,
              "the tier gave up " + mib(pinned_before - during.pinned) + " while the job held the loan (" +
                  mib(pinned_before) + " -> " + mib(during.pinned) + ")");
        check(during.debt == 0, "no return is registered while the loan is still out");

        // ---- the return: paid behind the closed door, in chunks ----
        check(infernix::models::qwen4::testing::host_pin_debt_bytes() == 0,
              "the interlude left nothing owing when it reopened the door");
        const std::uint64_t pinned_after = infernix::models::qwen4::testing::host_pin_pinned_bytes();
        std::printf("expert tier pinned after the job: %s\n", mib(pinned_after).c_str());
        check(pinned_after >= pinned_before,
              "the chat resumes at the page-locked expert capacity it had before the picture (" +
                  mib(pinned_before) + " -> " + mib(during.pinned) + " -> " + mib(pinned_after) + ")");
        check(infernix::models::qwen4::testing::image_interlude_state() == 0,
              "the Program is Running again after the loan");
        check(infernix::models::qwen4::testing::image_interlude_submit_open(),
              "the submit door is open after the loan");

        // ---- a job that prices no cache: the same route, the tier untouched ----
        const std::uint64_t pinned_before_plain = infernix::models::qwen4::testing::host_pin_pinned_bytes();
        Observed plain;
        const std::uint64_t freed_plain = engine.run_image_interlude(
            1 * kGiB, 0,
            [&](const infernix::ImageInterludeContext& ctx) -> bool {
                plain.granted = ctx.host_pin_granted_bytes;
                plain.pinned  = infernix::models::qwen4::testing::host_pin_pinned_bytes();
                return true;
            },
            60000, 0);
        check(freed_plain > 0, "the zero-need job was served too (" + mib(freed_plain) + " freed)");
        check(plain.granted == 0, "a job that asked for nothing was granted nothing");
        check(plain.pinned == pinned_before_plain,
              "and the expert tier did not move for it (" + mib(pinned_before_plain) + ")");

        // ---- the chat gate: the loan must not cost the model a token ----
        const auto after = engine.generate(engine.prepare(story()), greedy(200)).generated_token_ids;
        check(after == baseline, "chat generation is bit-identical after the loan");

        infernix::testing::set_vram_budget_source({});
        result = failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        try { infernix::models::qwen4::testing::end_image_quiesce(); } catch (...) {}
        return 1;
    }
    std::printf(result == 0 ? "qwen4_exp host pin lease certification passed\n"
                            : "FAIL: %d checks failed\n",
                failures);
    return result;
}

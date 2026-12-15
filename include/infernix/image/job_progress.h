#pragma once

// The live progress state of one running picture job, on its own because it is the ONE progress record
// the lane has: the family's device step reports through it, the pipeline's step hook writes it, the
// streaming handlers' heartbeat ticker and the /v1/images/<id> route read it, and the serving layer's job
// store owns it. That is only safe while it is one type -- the units a watchdog measures must have one
// reading (see the adapter in infernix/image/job_helpers.h, which the serving route and the family both
// use), and a copy of this struct on either side is a second reading of the same numbers.
//
// It sits below job_types.h's model-layer includes on purpose: the serving layer's transport header names
// this record to the chat handlers, and a chat handler must not acquire the model layer's device-need
// header to report how far a picture got.

#include <atomic>
#include <chrono>
#include <cstdint>

namespace infernix::image {

// steady_clock::now() as nanoseconds since the epoch, the unit `last_progress` carries.
[[nodiscard]] inline long long progress_clock_now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// -1 percent until the pipeline reports its first step; then a monotone 0-100. The job thread is its only
// writer (the pipeline's step hook); the caller's watchdog is a lock-free reader that raises `stalled`.
// The family's execute adapter reports the pipeline's units through it, and the pipeline's loop throws at
// the next step boundary once a stall is set, which is the only point where unwinding is safe.
struct ImageJobProgress {
    std::atomic<int> percent{-1};
    // progress_clock_now(), re-stamped by every advance().
    std::atomic<long long> last_progress{progress_clock_now()};
    std::atomic<bool> stalled{false};
    // The gate on the watchdog: the span before the first DiT step is not a span whose silence means
    // a wedged draw (the job may be uploading weights), so the watchdog measures only from arm(),
    // which the pipeline calls as it enters the loop. Sticky in both directions.
    std::atomic<bool> armed{false};

    // Begins the monitored phase: stamps the clock and lets the watchdog measure this job.
    void arm(long long at_ns = progress_clock_now()) {
        last_progress.store(at_ns, std::memory_order_relaxed);
        armed.store(true, std::memory_order_relaxed);
    }

    // Records one step. False once the watchdog has flagged the job: the pipeline hook then throws
    // rather than continuing a wedged generation. An unchanged integer percent is still liveness, so
    // every step re-stamps the clock.
    bool advance(int pct, long long at_ns = progress_clock_now()) {
        percent.store(pct, std::memory_order_relaxed);
        last_progress.store(at_ns, std::memory_order_relaxed);
        return !stalled.load(std::memory_order_relaxed);
    }
};

} // namespace infernix::image

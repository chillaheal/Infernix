#pragma once

#include "core/device.h"
#include "infernix/types.h"
#include "infernix/image/yield_types.h" // ImageYieldProbe / ImageInterludeContext for the lease API
#include "runtime/engine/kv_capacity.h"

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace infernix::runtime {

// Single-owner execution core for offline causal scoring. It deliberately has no request queue,
// Scheduler, ResourceManager, continuation catalog, or batching policy.
template <class Instance>
class CausalScoreCore {
public:
    using ModelContract  = typename Instance::ModelContract;
    using PreparedPrompt = typename ModelContract::PreparedPrompt;

    // The same image-agnostic lease API EngineCore exposes, so engine.cpp dispatches the interlude over
    // every core of the std::variant by the same method names. Gated on the Program's door/preempt/drain
    // + interlude surface (not a model name): a CausalScoring qwen4_exp Engine qualifies and can yield to an
    // image job exactly as a generation Engine does; a qwen3_5 scoring core, which quiesces for chat but
    // exposes no interlude, does not. Each method guards its Program call with `if constexpr (kProgramInterlude)`
    // so the non-qualifying branch is discarded, letting a std::visit over the variant compile every core.
    static constexpr bool kProgramInterlude = requires(typename Instance::ModelContract::Program& program,
                                                       std::uint64_t bytes,
                                                       const std::function<bool(const ImageInterludeContext&)>& job) {
        program.submit_door_open();
        program.interlude_degraded();
        program.interlude_preempt_outstanding();
        program.interlude_preempt_epoch();
        program.signal_interlude_quiesced(bytes);
        program.interlude_yieldable();
        // The image-lease entry points. A chat Program that carries the door/preempt/drain surface for its
        // own quiesce (qwen3_5) is NOT image-capable: only a Program that also exposes the interlude qualifies.
        program.probe_image_yield(bytes, bytes);
        program.run_image_interlude(bytes, bytes, job, bytes);
    };
    [[nodiscard]] bool supports_image_interlude() const noexcept {
        return kProgramInterlude && static_cast<bool>(instance_.program);
    }
    std::uint64_t run_image_interlude(std::uint64_t target_bytes, std::uint64_t margin_bytes,
                                      const std::function<bool(const ImageInterludeContext&)>& job,
                                      std::uint64_t drain_deadline_ms) {
        if constexpr (kProgramInterlude) {
            if (!instance_.program) {
                throw std::logic_error("Engine: this model's Program supports no image interlude");
            }
            return instance_.program->run_image_interlude(target_bytes, margin_bytes, job, drain_deadline_ms);
        } else {
            (void)target_bytes;
            (void)margin_bytes;
            (void)job;
            (void)drain_deadline_ms;
            throw std::logic_error("Engine: this model's Program supports no image interlude");
        }
    }
    [[nodiscard]] ImageYieldProbe probe_image_yield(std::uint64_t target_bytes,
                                                    std::uint64_t margin_bytes) const {
        if constexpr (kProgramInterlude) {
            if (!instance_.program) {
                throw std::logic_error("Engine: this model's Program supports no image interlude");
            }
            return instance_.program->probe_image_yield(target_bytes, margin_bytes);
        } else {
            (void)target_bytes;
            (void)margin_bytes;
            throw std::logic_error("Engine: this model's Program supports no image interlude");
        }
    }

    CausalScoreCore(Instance& instance, DeviceContext& device)
        : instance_(instance), device_(device) {
        std::promise<void> startup;
        std::future<void> started = startup.get_future();
        worker_                   = std::thread([this, startup = std::move(startup)]() mutable {
            try {
                device_.bind_to_current_thread();
                startup.set_value();
            } catch (...) {
                startup.set_exception(std::current_exception());
                return;
            }
            worker_loop();
        });
        try {
            started.get();
        } catch (...) {
            if (worker_.joinable()) { worker_.join(); }
            throw;
        }
    }

    ~CausalScoreCore() noexcept {
        stop();
        if (worker_.joinable()) { worker_.join(); }
    }

    // Refuses new calls; a call already accepted still completes.
    void stop() noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
    }

    CausalScoreCore(const CausalScoreCore&)            = delete;
    CausalScoreCore& operator=(const CausalScoreCore&) = delete;

    [[nodiscard]] ScoreResult score(PreparedPrompt prompt, std::uint32_t first_target,
                                    ScoreOptions options) {
        // One synchronous public call owns the sole job slot until its result is delivered.
        std::scoped_lock call_lock(call_mutex_);
        auto job                        = std::make_unique<Job>();
        job->prompt                     = std::move(prompt);
        job->first_target               = first_target;
        job->options                    = std::move(options);
        std::future<ScoreResult> result = job->promise.get_future();
        {
            std::lock_guard queue_lock(queue_mutex_);
            if (stopping_) { throw std::runtime_error("causal scoring engine is stopping"); }
            if (job_ != nullptr) {
                throw std::logic_error("causal scoring core already has an in-flight job");
            }
            job_ = std::move(job);
        }
        queue_cv_.notify_one();
        return result.get();
    }

    [[nodiscard]] MemorySummary memory_summary() const {
        std::scoped_lock lock(execution_mutex_);
        MemorySummary out                      = instance_.program->memory_summary();
        const KvCapacityResolution& resolution = instance_.kv_capacity_resolution;
        out.kv_capacity_mode                   = resolution.mode;
        out.kv_capacity_page_groups            = resolution.main_page_groups;
        out.kv_capacity_max_page_groups        = resolution.maximum_main_page_groups;
        out.minimum_runtime_reservation_bytes  = resolution.minimum_runtime_reservation_bytes;
        out.kv_capacity_increment_bytes        = resolution.bytes_per_additional_main_page_group;
        out.runtime_reservation_bytes          = resolution.runtime_reservation_bytes;
        out.available_after_weights_bytes      = resolution.available_after_weights_bytes;
        out.available_after_startup_bytes      = resolution.available_after_startup_bytes;
        out.vram_headroom_bytes                = resolution.automatic_headroom_bytes;
        out.planned_slack_bytes                = resolution.planned_slack_bytes;
        return out;
    }

    [[nodiscard]] RuntimeStats runtime_stats() const noexcept { return {}; }

    [[nodiscard]] bool is_available() const {
        std::lock_guard lock(queue_mutex_);
        return !stopping_;
    }

    void reset_memory_peaks() noexcept {
        try {
            std::scoped_lock lock(execution_mutex_);
            instance_.program->reset_memory_peaks();
        } catch (...) {}
    }

private:
    struct Job {
        PreparedPrompt prompt;
        std::uint32_t first_target = 0;
        ScoreOptions options;
        std::promise<ScoreResult> promise;
    };

    void worker_loop() noexcept {
        for (;;) {
            std::unique_ptr<Job> job;
            {
                std::unique_lock lock(queue_mutex_);
                queue_cv_.wait(lock, [&] { return stopping_ || job_ != nullptr; });
                if (job_ == nullptr) {
                    if (stopping_) { return; }
                    continue;
                }
                job = std::move(job_);
            }
            try {
                ScoreResult result;
                {
                    std::scoped_lock lock(execution_mutex_);
                    result = instance_.program->causal_score(std::move(job->prompt),
                                                             job->first_target, job->options);
                }
                job->promise.set_value(std::move(result));
            } catch (...) {
                try {
                    job->promise.set_exception(std::current_exception());
                } catch (...) {}
            }
        }
    }

    Instance& instance_;
    DeviceContext& device_;
    mutable std::mutex execution_mutex_;
    std::mutex call_mutex_;
    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::unique_ptr<Job> job_;
    bool stopping_ = false;
    std::thread worker_;
};

} // namespace infernix::runtime

// The image interlude's yield / quiesce / rollback algorithm (WP-B).
//
// This body moved out of the chat Program's private header (src/models/qwen4_exp/program/program_impl.h)
// where it read residency_, plan_, pool_, kv_vmm_ and vram_mutex_ directly. It is compiled into the chat
// model runtime (infernix_model_runtime) because the device lease is the qwen4_exp Program's own VRAM
// machinery: it is built with the image lane OFF (INFERNIX_IMAGE=OFF) exactly as with it ON. The serving
// layer that drives a picture is the gated lane; the yield that frees its VRAM is chat-internal and stays.
//
// Every pool / residency / VRAM / worker access goes through infernix::image::ImageDeviceLease. The
// implementation of that interface is program_impl.h's nested DeviceLease -- the one place that still
// touches the private members. A port therefore re-anchors the interface (device_lease.h) and the one
// implementation, not this algorithm.

#include "infernix/image/device_lease.h"

#include <chrono>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>

#include "runtime/expert_offload/expert_residency.h"
#include "runtime/expert_offload/memory_plan.h"

namespace infernix::image {
namespace {

using runtime::expert_offload::ExpertResidency;
using runtime::expert_offload::ImageYieldRequest;
using runtime::expert_offload::plan_image_yield;

constexpr std::uint32_t kFramesFloor = 0; // the image may take every frame (the LLM is paused during a job)

// The one read of the caller's residency-eviction request. Every enumerator is named, so adding a value
// to ResidencyEviction is a compile warning here and the new value reaches the throwing arm below, not a
// silent free/keep. The KeepPool arm this function used to answer lived here for a caller the tree does
// not have (see the enum's comment in include/infernix/image/device_lease.h): with EvictPool the only
// value, a lease the chat is holding is always taken back, `req.lease_held` below is always false, and
// ImageYieldProbe::expert_pool_frozen_by_lease is never set from a caller in this tree. The throw under
// the switch is the only path for a value that is not a valid enumerator (a casted int); it is a hard
// stop, never a fallback that overfrees a kept pool.
[[nodiscard]] bool authorises_eviction(ResidencyEviction eviction) {
    switch (eviction) {
        case ResidencyEviction::EvictPool: return true;
        default:
            // Not a fallback that frees: a value outside the enum (a casted int) stops hard, it never
            // inherits an overfree. The real enumerator is named above, so this arm is unreachable in
            // normal code.
            throw std::logic_error("Qwen4Exp: unhandled ResidencyEviction request in the device lease");
    }
}

// Unwind a yield that threw after it had already moved pools. The image leased nothing, so this is
// release_from_yield's restore blocks run straight: remap + re-raise the KV limit, then resize the expert
// frames back to the count taken before the yield. The caller holds the VRAM lock and the state is still
// Quiesced (Leased is set only after a clean yield). The yield's own failure is what reaches the caller.
void rollback_failed_yield(ImageDeviceLease& lease, std::uint32_t frames_before, std::uint32_t kv_pages_before) {
    lease.synchronize_device();
    (void)lease.kv_restore_to(kv_pages_before);
    if (lease.frames() < frames_before) {
        (void)lease.resize_frames(frames_before);
    }
    lease.set_pool_now();
}

} // namespace

ImageYieldProbe probe_fit(ImageDeviceLease& lease, std::uint64_t target_bytes, std::uint64_t margin_bytes,
                          ResidencyEviction eviction) {
    ImageYieldProbe out;
    out.target_bytes = target_bytes;
    out.margin_bytes = margin_bytes;
    const auto vlock = lease.lock_vram();
    // ONE vram_->query() for both device numbers: the pre-refactor lease took a single VramSnapshot and
    // reused it, so the fit is judged against one consistent card reading (two separate queries could
    // straddle an OS budget change). device_free here is the NVML-capped figure (b821d961).
    const DeviceVramSnapshot vram = lease.device_vram_snapshot();
    out.device_free_bytes = vram.device_free;
    out.headroom_bytes    = vram.headroom;

    // The same request yield_for_image builds, so the two can never disagree about the pools.
    ImageYieldRequest req;
    req.pool_bytes   = lease.pool_bytes();
    req.frames       = lease.frames();
    req.frame_stride = lease.frame_bytes();
    req.frame_chunk  = ExpertResidency::kChunkBytes;
    req.frames_floor = kFramesFloor;
    req.kv_mapped    = lease.has_kv() ? lease.kv_mapped_bytes() : 0;
    req.kv_floor     = lease.has_kv() ? lease.kv_floor_bytes() : 0;
    req.kv_chunk     = lease.kv_chunk_bytes();
    // A loan would freeze the pool, UNLESS the caller authorised evicting it -- and EvictPool, the only
    // value the facade accepts, always does (the chat Program's forwarders pass it, and the public Engine
    // lease API takes no eviction argument at all). So this is false for every caller in this tree, the
    // plan moves the frames, and the fit below is the honest frontier, never a KV-only promise.
    req.lease_held   = lease.lendable_bytes() == 0 && lease.frames() != 0 && !authorises_eviction(eviction);
    req.target_bytes = target_bytes;
    req.margin_bytes = margin_bytes;
    const auto plan  = plan_image_yield(req);

    out.freed_bytes_expected = plan.total_freed;
    out.fits = out.freed_bytes_expected + out.device_free_bytes >= target_bytes + margin_bytes + out.headroom_bytes;
    // The three conditions together say the promise above is not the frontier this job would get: a lease
    // is out (the chat is holding frames), the plan therefore freed NO frames at all, and the pool was not
    // merely down to its never-lent quarter. An interlude takes the ring back first, so this no is a blind
    // one and the caller must not refuse on it. Fits, and every byte above, are untouched. With the keep
    // arm deleted (see ResidencyEviction), req.lease_held is false for every caller in the tree, so this
    // flag is never set from production; the request path's frozen-pool refusal is a live branch only for
    // a caller that passes a keep value, which nothing can until the Engine lease API carries one.
    out.expert_pool_frozen_by_lease = req.lease_held && plan.frames_freed == 0 && lease.any_lease_out();
    return out;
}

ImageYieldLeaseToken yield_for_image(ImageDeviceLease& lease, std::uint64_t target_bytes,
                                     std::uint64_t margin_bytes, ResidencyEviction eviction) {
    ImageYieldLeaseToken lease_out;
    {
        const auto snap = lease.capture_execution();
        if (snap.state != LeaseState::Quiesced) {
            throw std::logic_error("Qwen4Exp: yield_for_image is legal only from the Quiesced interlude state");
        }
        lease_out.execution_epoch  = snap.execution_epoch;
        lease_out.device_epoch     = snap.device_epoch;
        lease_out.graph_generation = snap.graph_generation;
    }
    const auto vlock = lease.lock_vram();
    lease.synchronize_device();
    lease_out.frames_before   = lease.frames();
    lease_out.kv_pages_before = lease.has_pool() ? lease.kv_backed_pages() : 0;
    const std::uint64_t before = lease.pool_bytes() + (lease.has_kv() ? lease.kv_mapped_bytes() : 0);
    lease.diagnostic(
        "yield: device synchronized; pool+kv " + std::to_string(before >> 20) + " MiB, frames " +
            std::to_string(lease.frames()) + ", lendable " + std::to_string(lease.lendable_bytes()) + ", target " +
            std::to_string(target_bytes >> 20) + " MiB, margin " + std::to_string(margin_bytes >> 20) + " MiB",
        DiagnosticLevel::Info);

    ImageYieldRequest req;
    req.pool_bytes   = lease.pool_bytes();
    req.frames       = lease_out.frames_before;
    req.frame_stride = lease.frame_bytes();
    req.frame_chunk  = ExpertResidency::kChunkBytes;
    req.frames_floor = kFramesFloor;
    req.kv_mapped    = lease.has_kv() ? lease.kv_mapped_bytes() : 0;
    req.kv_floor     = lease.has_kv() ? lease.kv_floor_bytes() : 0;
    req.kv_chunk     = lease.kv_chunk_bytes();
    // The planner's keep policy (a loan freezes the pool, so the yield frees ZERO expert frames and never
    // overfrees a pool the chat is holding, and the request path turns that shortfall into the documented
    // 503) is reached only when the caller did NOT authorise evicting the loan-held pool. EvictPool is the
    // only value the facade accepts and it always authorises it, so lease_held is false for every caller in
    // this tree. The expression stays because plan_image_yield is the shared planner, whose keep rule is
    // pinned on its own side by tests/models/qwen4_exp/test_memory_plan.cpp.
    req.lease_held   = lease.lendable_bytes() == 0 && lease.frames() != 0 && !authorises_eviction(eviction);
    req.target_bytes = target_bytes;
    req.margin_bytes = margin_bytes;
    const auto plan = plan_image_yield(req);
    lease.diagnostic(
        "yield: plan lease_held=" + std::to_string(req.lease_held) + ", frames " + std::to_string(req.frames) +
            " -> " + std::to_string(plan.frames_after) + ", kv_mapped_after " +
            std::to_string(plan.kv_mapped_after >> 20) + " MiB (was " + std::to_string(req.kv_mapped >> 20) + " MiB)",
        DiagnosticLevel::Info);

    try {
        if (lease.has_kv() && plan.kv_mapped_after < req.kv_mapped) {
            // Free whole KV chunks off the top, down to the page count the plan leaves mapped. The KV top
            // only frees as the contiguous free run above every allocated/reserved page: on a warmed server
            // a retained prefix-cache block pins the top pages, so raise the limit (free LESS KV) to the
            // smallest chunk-aligned limit can_back accepts; the expert frames carry the rest of the target.
            std::uint32_t pages = lease.kv_base_pages();
            const std::uint32_t grow = lease.kv_grow_pages();
            while (pages + grow <= lease_out.kv_pages_before &&
                   lease.kv_mapped_bytes_for(pages + grow) <= plan.kv_mapped_after) {
                pages += grow;
            }
            while (pages < lease_out.kv_pages_before && !lease.kv_can_back(pages)) {
                pages += grow;
            }
            if (pages < lease_out.kv_pages_before) {
                lease.kv_free_top_to(pages);
            }
        }
        lease.diagnostic("yield: KV shrink applied", DiagnosticLevel::Info);
        if (plan.frames_after < lease_out.frames_before) {
            (void)lease.resize_frames(plan.frames_after);
        }
        lease.diagnostic("yield: frame resize applied", DiagnosticLevel::Info);
    } catch (const std::exception& yield_failure) {
        // The yield moved pools and threw. The image leased nothing, so unwind to the pre-yield snapshot; a
        // failed yield must leave a cleanly Quiesced, reopenable Program. If the unwind itself throws, the
        // device state is genuinely unrestorable -- let it reach the caller.
        lease.diagnostic(std::string("yield: FAILED -- ") + yield_failure.what() +
                             "; unwinding the pools to their pre-yield state",
                         DiagnosticLevel::Error);
        rollback_failed_yield(lease, lease_out.frames_before, lease_out.kv_pages_before);
        throw;
    } catch (...) {
        lease.diagnostic("yield: FAILED (non-standard); unwinding the pools to their pre-yield state",
                         DiagnosticLevel::Error);
        rollback_failed_yield(lease, lease_out.frames_before, lease_out.kv_pages_before);
        throw;
    }

    const std::uint64_t after = lease.pool_bytes() + (lease.has_kv() ? lease.kv_mapped_bytes() : 0);
    lease_out.freed_bytes = before > after ? before - after : 0;
    // Read HERE, under the VRAM lock and after every pool movement, so it is the card this job actually has
    // and not the card some other draw was holding when the probe ran. Only the capped (vram_->query())
    // figure is available through the facade.
    lease_out.device_free_bytes = lease.device_free_bytes();
    lease_out.active            = lease_out.freed_bytes != 0;
    lease.diagnostic(
        "yielded " + std::to_string(lease_out.freed_bytes >> 20) + " MiB to the image job: expert cache " +
            std::to_string(lease_out.frames_before) + " -> " + std::to_string(lease.frames()) + " frames, KV " +
            std::to_string(lease_out.kv_pages_before) + " -> " +
            std::to_string(lease.has_pool() ? lease.kv_backed_pages() : 0) + " pages",
        DiagnosticLevel::Info);
    lease.set_state(LeaseState::Leased);
    return lease_out;
}

void release_from_yield(ImageDeviceLease& lease, const ImageYieldLeaseToken& token) {
    if (!token.active) {
        return;
    }
    {
        const auto snap = lease.capture_execution();
        if (snap.state != LeaseState::Leased) {
            throw std::logic_error("Qwen4Exp: release_from_yield is legal only from the Leased interlude state");
        }
        if (token.execution_epoch != snap.execution_epoch || token.device_epoch != snap.device_epoch ||
            token.graph_generation != snap.graph_generation) {
            throw std::logic_error("Qwen4Exp: yield lease is stale; the execution state moved during the lease");
        }
    }
    if (lease.take_restore_fault()) {
        throw std::runtime_error("Qwen4Exp: the image yield restoration is faulted (injected)");
    }
    const auto vlock = lease.lock_vram();
    lease.synchronize_device();
    // A remap the device cannot finish leaves the KV pool at the size the yield left it. The job is over,
    // the pools are consistent, and the shortfall costs a smaller elastic pool until the sizing path grows
    // it back -- a smaller serving window, not an engine that needs a restart.
    if (!lease.kv_restore_to(token.kv_pages_before)) {
        lease.diagnostic("restored: the KV remap fell short, the pool stays at " +
                             std::to_string(lease.has_pool() ? lease.kv_backed_pages() : 0) + " of " +
                             std::to_string(token.kv_pages_before) + " pages",
                         DiagnosticLevel::Warning);
    }
    if (lease.frames() < token.frames_before) {
        (void)lease.resize_frames(token.frames_before);
    }
    lease.set_pool_now();
    // Pools restored but the door stays closed; end_image_quiesce returns the Program to Running.
    lease.set_state(LeaseState::Quiesced);
}

bool begin_image_quiesce(ImageDeviceLease& lease, std::uint64_t drain_deadline_ms) {
    lease.begin_quiesce();
    const std::uint64_t epoch = lease.capture_execution().execution_epoch;

    // Ask the Engine worker to preempt the in-flight prefill replay-safe (abandon the walk, return the
    // residency ring) and nudge it out of its door wait. It acks quiesced_epoch once an image yield would
    // no longer freeze the expert pool. Poll WITHOUT holding the execution lock -- the worker must never
    // need the Program's execution lock to make the ack. The submit door stays CLOSED throughout.
    const auto deadline = drain_deadline_ms == 0
                              ? std::chrono::steady_clock::time_point::max()
                              : std::chrono::steady_clock::now() + std::chrono::milliseconds(drain_deadline_ms);
    lease.request_preempt(epoch);
    lease.wake_worker();
    while (lease.quiesced_epoch() < epoch && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    // Soft-fail (never Degraded): the LLM did not reach a yieldable point in time. The quiesce unwinds, the
    // door reopens, the in-flight prefill resumes via replay -- only this image job is rejected.
    if (lease.quiesced_epoch() < epoch) {
        lease.abort_quiesce_to_running();
        lease.diagnostic("image interlude: the LLM did not reach a yieldable point within the deadline; the "
                         "quiesce was unwound and the LLM keeps running",
                         DiagnosticLevel::Warning);
        return false;
    }

    // The worker abandoned the walk and returned the ring before acking, so the frontier is genuinely
    // drained. Bound the drain by what is left; never let an elapsed budget degrade to "0" (drain_worker
    // reads 0 as "wait forever").
    const std::uint64_t drain_ms = [&] {
        if (drain_deadline_ms == 0) {
            return std::uint64_t{0};
        }
        const auto rem =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now())
                .count();
        return rem > 0 ? static_cast<std::uint64_t>(rem) : std::uint64_t{1};
    }();
    if (!lease.drain_worker(drain_ms)) {
        lease.abort_quiesce_to_running();
        lease.diagnostic("image interlude: the LLM frontier did not drain within the deadline; the quiesce "
                         "was unwound and the LLM keeps running",
                         DiagnosticLevel::Warning);
        return false;
    }

    // Defense-in-depth: the ack already guarantees this and nothing moves the residency state now. If it
    // somehow does not hold, unwind rather than yield onto a frozen pool -- a soft-fail, never Degraded.
    if (!lease.interlude_yieldable()) {
        lease.abort_quiesce_to_running();
        lease.diagnostic("image interlude: the residency ring is still held after the preemption; the quiesce "
                         "was unwound and the LLM keeps running",
                         DiagnosticLevel::Warning);
        return false;
    }
    lease.invalidate_graphs();
    lease.set_state(LeaseState::Quiesced);
    return true;
}

} // namespace infernix::image

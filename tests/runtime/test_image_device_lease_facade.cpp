// Facade-contract test for the narrow device-lease seam (WP-B).
//
// The yield / quiesce / rollback algorithm in src/runtime/expert_offload/device_lease.cpp speaks only to
// infernix::image::ImageDeviceLease. This suite drives it against a scripted fake lease and pins the
// contract the seams promise, WITHOUT a GPU, an artifact or the live serve (host-only, built always --
// the chat-internal lease is compiled in with INFERNIX_IMAGE=OFF). The two branches the port assessment
// calls hostile are pinned explicitly:
//   * the NVML-capped free-VRAM contract (b821d961): the probe's device_free comes ONLY from the capped
//     vram_->query() the facade hands out -- there is no raw free in the interface to reach; and
//   * the experts-in-RAM keep policy (a3f78ef8, 18388f5b): a yield that is asked to move frames moves them
//     THROUGH THE FACADE, on a pool the chat is holding a loan on, and records the lease it took -- the
//     image lane always authorises eviction (ResidencyEviction has one value, EvictPool), so a resident
//     expert pool is never quietly kept and never quietly overfreed behind the facade's back. The keep arm
//     this suite used to drive (KeepPool: the probe flags expert_pool_frozen_by_lease, the yield frees ZERO
//     frames) is deleted: no caller in the tree can reach it, and AGENTS.md forbids keeping a placeholder
//     for a hypothetical target. See include/infernix/image/device_lease.h for what that costs, and
//     docs/maintainer/image-integration-points.md's device_lease.cpp row for the same note.

#include "infernix/image/device_lease.h"

// The compiled model families' interlude surface, pinned below: the lane's whole serving contract is a
// compile-time concept over Instance::ModelContract::Program, and this is the image-lane suite that is
// built on every host configuration.
#include "runtime/engine/engine_core.h"
#include "runtime/engine/qwen4_instance.h"
#include "runtime/engine/inkling2_instance.h"

#include <cstdint>
#include <iostream>
#include <mutex>
#include <string>

namespace {

using infernix::DiagnosticLevel;
using infernix::image::DeviceVramSnapshot;
using infernix::image::ExecutionSnapshot;
using infernix::image::ImageDeviceLease;
using infernix::image::ImageYieldLeaseToken;
using infernix::image::LeaseState;
using infernix::image::ResidencyEviction;

// The compiled qwen4 Program must carry the image interlude surface -- engine_core.h's kProgramInterlude
// concept over Instance::ModelContract::Program. Everything the lane serves hangs off it at compile time:
// the Engine's submit door, the image service's 503 fallback, /v1/capabilities, the image entry in
// /v1/models, and the coexistence suites. A graft that lands on an uncompiled copy of the model -- the
// defect this port round found -- keeps every static gate PASSing and answers the product with 503
// image_interlude_unsupported, because the concept is evaluated against the Program the product builds.
static_assert(infernix::runtime::EngineCore<infernix::runtime::Qwen4Instance>::kProgramInterlude,
              "the compiled qwen4 Program must carry the image interlude surface");
// The other half of the intent engine_core.h documents: only the family that owns the interlude answers
// true. Inkling 2 stays false by the concept, and that is the design, not a gap to fix.
static_assert(!infernix::runtime::EngineCore<infernix::runtime::Inkling2Instance>::kProgramInterlude,
              "Inkling 2 has no image interlude: the concept must stay false there");

constexpr std::uint64_t kMiB = 1ULL << 20;
constexpr std::uint64_t kFrameBytes = 64ULL * kMiB;
constexpr std::uint64_t kKvChunkBytes = 2ULL * kMiB;

int check(bool condition, const char* message) {
    if (condition) {
        return 0;
    }
    std::cerr << message << '\n';
    return 1;
}

// A scripted ImageDeviceLease. Every pool / residency / worker number is a field the test sets; every
// mutating call is counted so the test can assert the algorithm did (or did not) touch the pool.
class FakeDeviceLease final : public ImageDeviceLease {
public:
    // device + residency snapshot (probe inputs)
    std::uint64_t device_free  = 512 * kMiB;
    std::uint64_t headroom     = 256 * kMiB;
    std::uint32_t frame_count  = 8;
    std::uint64_t frame_bytes_ = kFrameBytes;
    std::uint64_t lendable     = kFrameBytes; // > 0 => the plan may move frames
    bool          lease_out    = false;
    // elastic KV
    bool          kv_present    = true;
    std::uint64_t kv_mapped     = 200 * kMiB;
    std::uint64_t kv_floor      = 200 * kMiB; // == mapped => the plan frees no KV
    std::uint32_t kv_base       = 32;
    std::uint32_t backed_pages  = 32;
    std::uint32_t grow          = 64;
    // execution state machine
    LeaseState      state             = LeaseState::Quiesced;
    std::uint64_t   exec_epoch        = 0;
    std::uint64_t   dev_epoch         = 0;
    std::uint64_t   graph_generation  = 0;
    // worker answers for begin_image_quiesce
    bool          drain_ok       = true;
    bool          yieldable      = true;
    std::uint64_t acked_epoch    = 0;
    std::uint64_t grow_pages_ret = grow;

    // call counters (what the algorithm touched)
    int  device_free_calls = 0;
    int  vram_snapshot_calls = 0;
    int  resize_calls   = 0;
    int  free_top_calls = 0;
    int  restore_calls  = 0;
    int  invalidate_calls = 0;
    int  begin_quiesce_calls = 0;
    int  abort_calls    = 0;
    int  wake_calls     = 0;
    int  end_publish_calls = 0;
    std::uint32_t last_resize_want = 0xFFFFFFFFu;
    std::uint64_t preempt_recorded = 0;

    bool restore_fault = false;

    // ---- facade ----
    [[nodiscard]] std::unique_lock<std::mutex> lock_vram() override {
        return std::unique_lock<std::mutex>(mutex_);
    }
    [[nodiscard]] std::uint64_t device_free_bytes() override {
        ++device_free_calls;
        return device_free;
    }
    [[nodiscard]] DeviceVramSnapshot device_vram_snapshot() override {
        ++vram_snapshot_calls;
        return {device_free, headroom};
    }
    void synchronize_device() override {}

    std::uint64_t pool_bytes() override { return static_cast<std::uint64_t>(frame_count) * frame_bytes_; }
    std::uint32_t frames() override { return frame_count; }
    std::uint64_t frame_bytes() override { return frame_bytes_; }
    std::uint64_t lendable_bytes() override { return lendable; }
    [[nodiscard]] bool any_lease_out() override { return lease_out; }
    std::uint32_t resize_frames(std::uint32_t want) override {
        ++resize_calls;
        last_resize_want = want;
        frame_count = want; // the fake honours the resize fully; the caller measures the delta
        return want;
    }
    void set_pool_now() override {}

    [[nodiscard]] bool has_kv() override { return kv_present; }
    [[nodiscard]] bool has_pool() override { return true; }
    std::uint64_t kv_mapped_bytes() override { return kv_present ? kv_mapped : 0; }
    std::uint64_t kv_floor_bytes() override { return kv_present ? kv_floor : 0; }
    std::uint32_t kv_base_pages() override { return kv_base; }
    std::uint32_t kv_backed_pages() override { return backed_pages; }
    std::uint64_t kv_mapped_bytes_for(std::uint32_t pages) override {
        return static_cast<std::uint64_t>(pages) * 4096;
    }
    [[nodiscard]] bool kv_can_back(std::uint32_t) override { return true; }
    std::uint32_t kv_grow_pages() override { return grow_pages_ret; }
    std::uint64_t kv_chunk_bytes() override { return kKvChunkBytes; }
    void kv_free_top_to(std::uint32_t pages) override {
        ++free_top_calls;
        backed_pages = pages;
    }
    [[nodiscard]] bool kv_restore_to(std::uint32_t pages) override {
        ++restore_calls;
        backed_pages = pages;
        return true;
    }

    [[nodiscard]] ExecutionSnapshot capture_execution() override {
        return {state, exec_epoch, dev_epoch, graph_generation};
    }
    void require_state(LeaseState want) override {
        if (state != want) {
            throw std::logic_error("fake: state precondition not met");
        }
    }
    void set_state(LeaseState s) override { state = s; }
    void begin_quiesce() override {
        ++begin_quiesce_calls;
        state = LeaseState::Quiescing;
        ++exec_epoch;
    }
    void abort_quiesce_to_running() override {
        ++abort_calls;
        state = LeaseState::Running;
    }
    void mark_interlude_degraded() override { state = LeaseState::Degraded; }
    void invalidate_graphs() override { ++invalidate_calls; }
    void end_image_quiesce_publish() override {
        ++end_publish_calls;
        state = LeaseState::Running;
    }
    [[nodiscard]] bool graphs_inert() override { return true; }

    [[nodiscard]] bool drain_worker(std::uint64_t) override { return drain_ok; }
    void wake_worker() override { ++wake_calls; }
    void request_preempt(std::uint64_t epoch) override { preempt_recorded = epoch; }
    [[nodiscard]] std::uint64_t quiesced_epoch() const override { return acked_epoch; }
    [[nodiscard]] bool interlude_yieldable() override { return yieldable; }

    // The host half as the RAM monitor PUBLISHED it. The probe reads these cached readings: the tier's live
    // release list and retirement plan are engine-thread state, and `host_pin_releasing()` below counts every
    // call to it so a probe that reached for the live tier is caught (it mutates the tier's release list).
    std::uint64_t host_pin_lendable       = 0;
    std::uint64_t host_pin_unpinned       = 0;
    bool          host_pin_release_cached = false;
    bool          host_pin_doors_cached   = false;
    int           live_releasing_calls    = 0;
    std::uint64_t host_pin_lendable_bytes() override { return host_pin_lendable; }
    std::uint64_t host_pin_unpinned_bytes() override { return host_pin_unpinned; }
    bool          host_pin_release_in_flight() override { return host_pin_release_cached; }
    bool          host_pin_doors_shut() override { return host_pin_doors_cached; }
    bool          host_pin_releasing() override { ++live_releasing_calls; return false; }

    void diagnostic(const std::string&, DiagnosticLevel) override {}
    [[nodiscard]] bool take_restore_fault() override { return restore_fault; }

private:
    std::mutex mutex_;
};

} // namespace

int main() {
    int failures = 0;

    // ---- 1. the probe's device_free comes ONLY from the capped vram_->query() the facade hands out ----
    {
        FakeDeviceLease lease;
        lease.device_free = 777 * kMiB; // the capped number (NVML device-wide free, clamped by b821d961)
        lease.lendable    = kFrameBytes;
        const auto probe  = infernix::image::probe_fit(lease, /*target=*/64 * kMiB, /*margin=*/0,
                                                       ResidencyEviction::EvictPool);
        failures += check(probe.device_free_bytes == 777 * kMiB,
                          "probe device_free_bytes did not come from the facade's capped free");
        failures += check(probe.headroom_bytes == 256 * kMiB,
                          "probe headroom_bytes did not come from the facade");
        // Minor 5: BOTH device numbers come from ONE device_vram_snapshot() read, not two vram_->query()s.
        failures += check(lease.vram_snapshot_calls == 1,
                          "probe_fit took the device numbers from more than one vram snapshot");
        failures += check(lease.device_free_calls == 0,
                          "probe_fit read device_free_bytes() separately from the snapshot (double query)");
    }

    // ---- 1b. the host half of the probe is the PUBLISHED reading, never the live tier ----
    // The strict gate prices a picture on these three numbers, and probe_fit runs on the request thread while
    // the chat is decoding: the tier's chunks, its class vectors and its release list are engine-thread state
    // (HostTier::plan_retirement range-iterates the class free lists and heaps, and throws on a slot the round
    // thread retired under it). A probe that reads the live tier is a use-after-free in the server process.
    {
        FakeDeviceLease lease;
        lease.host_pin_lendable       = 7 * kMiB;
        lease.host_pin_unpinned       = 3 * kMiB;
        lease.host_pin_release_cached = true;
        lease.host_pin_doors_cached   = true;
        const auto probe = infernix::image::probe_fit(lease, /*target=*/64 * kMiB, /*margin=*/0,
                                                      ResidencyEviction::EvictPool);
        failures += check(probe.host_pin_lendable_bytes == 7 * kMiB,
                          "probe_fit did not carry the tier's published lendable bytes to the gate");
        failures += check(probe.host_pin_unpinned_bytes == 3 * kMiB,
                          "probe_fit did not carry the pageable records that will eat the shrink budget");
        failures += check(probe.host_pin_release_in_flight,
                          "probe_fit did not carry the release-in-flight flag the strict gate refuses on");
        failures += check(probe.host_pin_doors_shut,
                          "probe_fit did not carry the loan's doors, the reason the gate refuses a job that"
                          " needs the loan while the tier is busy");
        failures += check(lease.live_releasing_calls == 0,
                          "probe_fit asked the tier's live releasing(), which mutates its release list");
    }

    // ---- 2. the lane always evicts: a pool the chat holds a loan on is moved, through the facade ----
    // This is the guard against upstream's perf(qwen4_exp) "every expert in RAM" keep (a3f78ef8, 18388f5b):
    // the pool is deliberately one the chat is holding (lendable 0, a lease out) and the KV is pinned at its
    // floor, so ONLY an expert-frame resize can pay the target. The yield plans it, applies it through the
    // facade's own resize_frames, and records what it took -- proof that req.lease_held reaches the plan
    // false for the one value the facade accepts, and that nothing keeps the experts resident by accident.
    // The suite's former tests 2 and 3 drove the KeepPool arm (the probe flagging
    // expert_pool_frozen_by_lease, a zero-frame yield) and are deleted with it: no caller in this tree can
    // pass a keep value, so they pinned a path production cannot take.
    {
        FakeDeviceLease lease;
        lease.state       = LeaseState::Quiesced;
        lease.lendable    = 0;             // a loan is out: the chat is holding the pool
        lease.frame_count = 8;
        lease.lease_out   = true;
        lease.kv_mapped   = lease.kv_floor; // KV pinned, so only the frames can pay the target
        const auto probe = infernix::image::probe_fit(lease, /*target=*/512 * kMiB, /*margin=*/0,
                                                      ResidencyEviction::EvictPool);
        failures += check(!probe.expert_pool_frozen_by_lease && probe.fits,
                          "the image lane's own probe did not take the expert frames back (it reported the "
                          "KV-only blind no: the keep path is not this lane's answer)");
        failures += check(probe.freed_bytes_expected > 0,
                          "the image lane's probe promised no bytes on a pool it is authorised to evict");
        const ImageYieldLeaseToken token = infernix::image::yield_for_image(lease, /*target=*/512 * kMiB, 0,
                                                                             ResidencyEviction::EvictPool);
        failures += check(lease.resize_calls == 1,
                          "the eviction authorisation did not reach the plan (no frame resize applied)");
        failures += check(lease.frame_count < 8,
                          "the yield left a loan-held expert pool's frame count untouched");
        failures += check(token.freed_bytes > 0 && token.active,
                          "the yield did not free the pool it was authorised to free");
    }

    // ---- 4. a productive yield moves frames through the facade and records the lease snapshot ----
    {
        FakeDeviceLease lease;
        lease.state       = LeaseState::Quiesced;
        lease.lendable    = kFrameBytes; // movable
        lease.frame_count = 8;
        lease.kv_mapped   = lease.kv_floor;
        lease.exec_epoch  = 5;
        lease.dev_epoch   = 7;
        const ImageYieldLeaseToken token = infernix::image::yield_for_image(lease, /*target=*/400 * kMiB, 0,
                                                                             ResidencyEviction::EvictPool);
        failures += check(lease.resize_calls == 1, "a productive yield did not resize the pool once");
        failures += check(token.freed_bytes > 0, "a productive yield freed no bytes");
        failures += check(token.active, "a productive yield did not mark the lease active");
        failures += check(lease.state == LeaseState::Leased, "the yield did not land the Program in Leased");
        failures += check(token.execution_epoch == 5 && token.device_epoch == 7,
                          "the lease did not record the execution snapshot");
    }

    // ---- 5. release_from_yield rejects a stale lease (the execution state moved under it) ----
    {
        // The yield took the pool down to 4 frames from 8 and dropped KV to under its pre-yield page count;
        // a clean release raises the frames back to 8 and remaps the KV. frames() < frames_before is exactly
        // the condition release_from_yield restores on (a yield only ever reduces frames).
        FakeDeviceLease lease;
        lease.state            = LeaseState::Leased;
        lease.frame_count      = 4;
        lease.exec_epoch       = 11;
        lease.dev_epoch        = 3;
        lease.graph_generation = 2;
        ImageYieldLeaseToken token;
        token.active           = true;
        token.frames_before    = 8;
        token.kv_pages_before  = 32;
        token.execution_epoch  = 11;
        token.device_epoch     = 3;
        token.graph_generation = 2;
        infernix::image::release_from_yield(lease, token); // clean path: restores and lands Quiesced
        failures += check(lease.state == LeaseState::Quiesced,
                          "a clean release did not return the Program to Quiesced");
        failures += check(lease.restore_calls >= 1 && lease.resize_calls >= 1,
                          "a clean release did not restore KV and frames through the facade");

        // A stale lease: the same token, but the Program's execution epoch moved.
        FakeDeviceLease stale;
        stale.state           = LeaseState::Leased;
        stale.exec_epoch      = 99; // moved past the token's recorded epoch
        stale.dev_epoch       = 3;
        stale.graph_generation = 2;
        bool threw = false;
        try {
            infernix::image::release_from_yield(stale, token);
        } catch (const std::logic_error&) {
            threw = true;
        }
        failures += check(threw, "release_from_yield accepted a stale lease");
    }

    // ---- 6. yield_for_image outside Quiesced is refused ----
    {
        FakeDeviceLease lease;
        lease.state = LeaseState::Running;
        bool threw = false;
        try {
            (void)infernix::image::yield_for_image(lease, 128 * kMiB, 0, ResidencyEviction::EvictPool);
        } catch (const std::logic_error&) {
            threw = true;
        }
        failures += check(threw, "yield_for_image ran from a non-Quiesced state");
    }

    // ---- 7. begin_image_quiesce reaches Quiesced when the worker acks + drains + is yieldable ----
    {
        FakeDeviceLease lease;
        lease.state    = LeaseState::Running;
        lease.drain_ok = true;
        lease.yieldable = true;
        lease.acked_epoch = 1000; // the worker acks a high epoch
        const bool ok = infernix::image::begin_image_quiesce(lease, /*drain_deadline_ms=*/0);
        failures += check(ok, "begin_image_quiesce failed on a healthy worker");
        failures += check(lease.state == LeaseState::Quiesced, "begin_image_quiesce did not land Quiesced");
        failures += check(lease.begin_quiesce_calls == 1 && lease.invalidate_calls == 1 && lease.wake_calls == 1,
                          "begin_image_quiesce did not drive begin_quiesce / invalidate / wake once");
        failures += check(lease.preempt_recorded == 1, "begin_image_quiesce did not request a preempt epoch");
    }

    // ---- 8. begin_image_quiesce soft-fails (unwinds to Running) when the worker never acks ----
    {
        FakeDeviceLease lease;
        lease.state       = LeaseState::Running;
        lease.acked_epoch = 0; // the worker never acks a yieldable epoch
        const bool ok     = infernix::image::begin_image_quiesce(lease, /*drain_deadline_ms=*/1);
        failures += check(!ok, "begin_image_quiesce reported success without a worker ack");
        failures += check(lease.state == LeaseState::Running, "the soft-fail did not unwind to Running");
        failures += check(lease.abort_calls == 1 && lease.invalidate_calls == 0,
                          "the soft-fail must abort without invalidating graphs");
    }

    if (failures == 0) {
        std::cout << "IMAGE_DEVICE_LEASE_FACADE_TEST: PASS\n";
        return 0;
    }
    std::cout << "IMAGE_DEVICE_LEASE_FACADE_TEST: FAIL (" << failures << ")\n";
    return 1;
}

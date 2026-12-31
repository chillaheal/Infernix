#pragma once

// The narrow device-lease facade (WP-B).
//
// The image interlude's yield / quiesce / rollback algorithm used to live inline in the chat Program's
// private header (src/models/qwen4_exp/program/program_impl.h), reading and mutating the chat Program's
// residency bookkeeping (residency_, plan_, pool_, kv_vmm_, vram_mutex_) directly. That welded the lane to
// the highest-churn upstream file: every upstream sync to program_impl.h was a re-derivation of the lease.
//
// This header is the seam. The algorithm now lives in src/runtime/expert_offload/device_lease.cpp and
// speaks ONLY to ImageDeviceLease below -- freeze/thaw residency, allocate/free in the freed region,
// drain/wake the LLM worker, grind the quiesced epoch, probe-fit. Every raw member access stays inside
// program_impl.h, which implements this interface (its nested DeviceLease). device_lease.cpp touches no
// chat private state, so a port re-anchors this one file's method set, not the lease body.
//
// This is deliberately NOT a plugin registry, base-class family, name-dispatch table or capability map:
// it is one concrete interface with one implementation (the qwen4_exp Program), the same shape the rest of
// the tree uses. The public Engine lease API (engine.h) is unchanged.

#include <cstdint>
#include <mutex>
#include <string>

#include "infernix/image/yield_types.h"
#include "infernix/types.h" // DiagnosticLevel

namespace infernix::image {

// Mirrors the chat Program's ExecutionState (the interlude state machine). The Program's enum is private
// to program_impl.h; the facade speaks this, and the implementation translates at the boundary.
enum class LeaseState : std::uint8_t { Running, Quiescing, Quiesced, Leased, Degraded };

// The caller's explicit say-so about evicting an expert-frame pool the chat Program is holding. The image
// lane NEVER frees a kept pool on its own initiative: upstream's perf(qwen4_exp) experts-in-RAM keep
// (a3f78ef8, 18388f5b) makes freezing that pool a policy override, not a neutral hand-back, so the caller
// has to ask for it by name. This is a plain enum class, not a bool, and probe_fit / yield_for_image take
// it as a REQUIRED argument -- there is no default that overfrees. The switch over it in device_lease.cpp
// names every enumerator; its default arm throws std::logic_error AT RUNTIME (MSVC C4716 needs a return
// path after the switch), so a value outside the enum (a casted int) fails loud, and a new value cannot
// quietly inherit a free/keep behaviour because it reaches the throwing arm.
//   EvictPool -- the caller explicitly authorises taking the frames back. The yield plans and applies a
//                frame resize over the whole pool, exactly as an interlude does after it has drained the
//                ring (begin_image_quiesce).
//
// EvictPool is the ONLY value, and the image lane ALWAYS evicts. That is the deployed truth: the LLM is
// paused for the whole draw, so taking every expert frame back (frames_floor = 0) is the right hand-back,
// and the two production callers -- the chat Program's probe_image_yield / yield_for_image forwarders in
// src/models/qwen4_exp/program/program_impl.h -- both pass it. No caller outside the Program can name a
// value at all: include/infernix/engine.h's public lease API (deliberately unchanged) takes no eviction
// argument. A KeepPool arm for a hypothetical caller that had to keep the pool resident was deleted with
// the final review, per AGENTS.md ("no placeholders for hypothetical targets without a product
// requirement"): it was unreachable, and its test was the only thing that ever ran it. Consequence, stated
// plainly: with it gone, ImageYieldProbe::expert_pool_frozen_by_lease is never set from a caller in this
// tree, so the keep-path 503 is NOT a live guarantee. The plan's Task 0 Step 2 wanted that arm tested
// end to end; the way to earn it is the review's option (b) -- expose the eviction choice through
// Engine::probe_image_yield / run_image_interlude for a caller that needs it, and add a coexistence test
// that drives the keep-path 503 -- which is a product decision, not a dead branch to keep on the shelf.
enum class ResidencyEviction : std::uint8_t { EvictPool };

// One vram_->query() read handed to probe_fit: the device's OWN free bytes AND the display headroom the
// sizing path reserves, taken from the SAME snapshot. probe_fit reads both numbers off a single query() so
// the fit is judged against one consistent card state -- the pre-refactor lease took one VramSnapshot and
// reused it; two separate queries can straddle an OS budget change. The free figure is the NVML-capped
// VramSnapshot::device_free (b821d961); there is no raw cudaMemGetInfo in the interface to reach.
struct DeviceVramSnapshot {
    std::uint64_t device_free = 0; // the NVML-capped free (vram_->query().device_free)
    std::uint64_t headroom    = 0; // the display headroom the sizing path reserves
};

// The execution-state snapshot the yield records on its lease, so release can reject a stale lease.
struct ExecutionSnapshot {
    LeaseState      state            = LeaseState::Running;
    std::uint64_t   execution_epoch  = 0;
    std::uint64_t   device_epoch     = 0;
    std::uint64_t   graph_generation = 0;
};

// The token a yield hands back: everything release_from_yield needs to restore the pools, and the
// execution snapshot that makes a lease from a superseded interlude rejectable. (The chat Program exposes
// this as its ImageYieldLease; program.cpp names detail::ProgramImpl::ImageYieldLease, a using-alias.)
struct ImageYieldLeaseToken {
    std::uint32_t frames_before   = 0; // expert frames resident when the yield began
    std::uint32_t kv_pages_before = 0; // elastic KV backed pages when the yield began
    std::uint64_t freed_bytes     = 0; // the physical bytes the yield actually released
    std::uint64_t device_free_bytes = 0; // the device's OWN free bytes, read at the instant the pools landed
    bool          active          = false; // something was freed and must be given back
    std::uint64_t execution_epoch  = 0;
    std::uint64_t device_epoch     = 0;
    std::uint64_t graph_generation = 0;
};

// The seam the yield/quiesce/rollback algorithm talks to. Every method maps onto a private primitive the
// chat Program owns; the algorithm never reads residency_/plan_/pool_/kv_vmm_/vram_mutex_ directly.
class ImageDeviceLease {
public:
    virtual ~ImageDeviceLease() = default;

    // ---- VRAM lock and the device's own numbers -----------------------------------------------
    // The algorithm holds the Program's VRAM lock across a yield / probe / release. The mutex itself
    // stays private; the facade hands out a lock token. Not callable from inside an interlude (which
    // already holds it).
    [[nodiscard]] virtual std::unique_lock<std::mutex> lock_vram() = 0;
    [[nodiscard]] virtual std::uint64_t device_free_bytes() = 0; // the NVML-capped free (vram_->query())
    // The probe's device_free AND headroom from ONE vram_->query(), so the fit is one consistent card
    // reading (see DeviceVramSnapshot). yield_for_image takes only the single device_free_bytes() read
    // above; probe_fit uses this snapshot for both of its device numbers.
    [[nodiscard]] virtual DeviceVramSnapshot device_vram_snapshot() = 0;
    virtual void synchronize_device()                      = 0;

    // ---- freeze / thaw residency (the expert-frame pool) --------------------------------------
    virtual std::uint64_t pool_bytes()    = 0;
    virtual std::uint32_t frames()        = 0;
    virtual std::uint64_t frame_bytes()   = 0;
    virtual std::uint64_t lendable_bytes() = 0;
    // A pool already at its never-lent quarter reads lendable()==0 too; this says a lease is genuinely out.
    [[nodiscard]] virtual bool any_lease_out() = 0;
    // resize the frame pool toward `want` (the interlude's floor is 0, the LLM is paused), returning the
    // count actually resident: resize early-returns while a frame is on loan, so the caller sees 0 freed.
    virtual std::uint32_t resize_frames(std::uint32_t want) = 0;
    virtual void          set_pool_now()                    = 0; // refresh frames_now_/pool_now_ bookkeeping

    // ---- allocate / free in the freed region (the elastic KV pool) ----------------------------
    [[nodiscard]] virtual bool has_kv()   = 0;
    [[nodiscard]] virtual bool has_pool() = 0;
    virtual std::uint64_t  kv_mapped_bytes()  = 0; // kv_vmm_->mapped_bytes()
    virtual std::uint64_t  kv_floor_bytes()   = 0; // kv_mapped_bytes(plan_, plan_.kv_base_pages)
    virtual std::uint32_t  kv_base_pages()    = 0; // plan_.kv_base_pages
    virtual std::uint32_t  kv_backed_pages()  = 0; // pool_->backed_pages()
    virtual std::uint64_t  kv_mapped_bytes_for(std::uint32_t pages) = 0;
    [[nodiscard]] virtual bool kv_can_back(std::uint32_t pages)     = 0;
    virtual std::uint32_t  kv_grow_pages()  = 0;   // the KV growth unit (kKvGrowPages)
    virtual std::uint64_t  kv_chunk_bytes() = 0;   // the KV chunk grid (kKvChunkBytes)
    // The yield's KV shrink body: lower the pool's limit to `pages` and unmap the whole chunks above it.
    virtual void kv_free_top_to(std::uint32_t pages) = 0;
    // The restore body: remap the chunks `pages` needs and raise the pool's limit over the pages that
    // mapped. False when the pool stayed below `pages` (a driver short of physical memory).
    virtual bool kv_restore_to(std::uint32_t pages) = 0;

    // ---- quiesced-epoch grind (the interlude state machine) -----------------------------------
    [[nodiscard]] virtual ExecutionSnapshot capture_execution() = 0; // locks execution_mu_, reads state+epochs
    virtual void require_state(LeaseState want) = 0;  // locks execution_mu_, throws logic_error if not in `want`
    virtual void set_state(LeaseState s)        = 0;  // locks execution_mu_, sets state
    virtual void begin_quiesce()                = 0;  // Running -> Quiescing, close the door, ++execution_epoch
    virtual void abort_quiesce_to_running()     = 0;  // Quiescing -> Running, reopen the door (nothing moved)
    virtual void mark_interlude_degraded()      = 0;  // terminal: park Degraded with the door closed
    virtual void invalidate_graphs()            = 0;  // drop every captured decode/verify/mtp graph
    // end_image_quiesce's publish: Quiesced/Leased -> Running, bump device_epoch, clear the preempt epochs,
    // reopen the door and prefix-cache mutation, notify the worker.
    virtual void end_image_quiesce_publish()    = 0;
    [[nodiscard]] virtual bool graphs_inert()   = 0;  // test hook: every graph executable reset

    // ---- drain / wake the LLM worker ----------------------------------------------------------
    // Drain every stream the LLM may have enqueued work on and prove it stopped submitting, within
    // `deadline_ms` (0 waits forever). False means the frontier did not drain and NOTHING has moved.
    [[nodiscard]] virtual bool drain_worker(std::uint64_t deadline_ms) = 0;
    virtual void wake_worker()                       = 0; // nudge the Engine worker out of its door wait
    virtual void request_preempt(std::uint64_t epoch) = 0; // ask the worker to preempt to `epoch`
    [[nodiscard]] virtual std::uint64_t quiesced_epoch() const = 0; // the epoch the worker acked yieldable
    [[nodiscard]] virtual bool interlude_yieldable()           = 0; // a yield now would free expert frames

    // ---- the host-pinned loan (the picture's block cache) --------------------------------------
    // The DiT block host cache must be page-locked: a pageable source forces the copy stream's H2D
    // through a driver-side bounce that cannot overlap the DiT math, and the loop is the job (measured:
    // 195 of the cache's objects pageable, 204.8 s of a 231.3 s draw). On Windows the page-lock budget
    // is the adapter's shared system memory, and the chat model's offloaded expert tier takes it at
    // startup, so the interlude asks the tier to LEND the room for the draw and pays it back after.
    //
    // These nine carry a default, not a pure = 0: a Program whose model keeps its experts resident (or
    // a family with no expert tier at all) has nothing to lend, and the honest answer is room 0 /
    // lendable 0 / shrink 0 / no release in flight / no growth. The loan is then empty and the picture
    // draws exactly as it did before the lease existed. That is a live configuration, not a placeholder:
    // the same interface's VRAM half is pure because every Program that carries the interlude has pools.
    virtual std::uint64_t host_pin_room_bytes() { return 0; }    // free page-lock room, live reading
    // The three readings the strict gate prices the loan on. They are PUBLISHED snapshots: `probe_fit` runs
    // on the request thread while the chat is decoding, and the tier's chunks, its HostTier class vectors
    // and its release list are engine-thread state that `shrinkable_bytes` / `shrinkable_pinned_bytes` /
    // `releasing` read and mutate (`HostTier::plan_retirement` range-iterates the free lists and the victim
    // heaps, and throws on a slot the round thread retired under it). The Program publishes them from the
    // engine thread -- at the tier's changes and in its RAM maintenance -- and the gate reads the snapshot.
    //
    // `host_pin_lendable_bytes`: the pinned chunks shrink can retire above its floor, the room the loan can
    // add. `host_pin_unpinned_bytes`: the tier's committed pageable records, which shrink bills its byte
    // budget on FIRST and which therefore buy no page-lock room: the lane pays for them ON TOP of its
    // shortfall (device_lease.cpp's first ask), and the gate prices the loan the same way. It is the tier's
    // own committed count, so it is an estimate of what shrink can HAND OVER, not a promise: the keys whose
    // promotion is queued or whose copy is unpublished keep their records (host_expert_tier.cpp:1144), and
    // a fill that lands after the publish is missing from it. `host_pin_release_in_flight`: a release the
    // driver has not taken yet, during which the tier cannot lend at all.
    virtual std::uint64_t host_pin_lendable_bytes() { return 0; }
    virtual std::uint64_t host_pin_unpinned_bytes() { return 0; }
    virtual bool          host_pin_release_in_flight() { return false; }
    // The loan's doors at the last publish: a round open, a stream holding the tier's slots, loads pending, a
    // transaction open, or no RAM monitor. Strict mode refuses a job that NEEDS the loan on this, instead of
    // the Program zeroing the estimate: the publish is event-gated, so a zero written during one prefill
    // stream would refuse healthy pictures for the rest of a quiet chat.
    virtual bool          host_pin_doors_shut() { return false; }
    virtual std::uint64_t shrink_host_pin(std::uint64_t bytes) { (void)bytes; return 0; }
    virtual bool          host_pin_releasing() { return false; } // the release has not landed yet
    virtual void          begin_host_pin_return(std::uint64_t bytes) { (void)bytes; }
    virtual std::uint64_t host_pin_pinned_bytes() { return 0; }  // the tier's current pinned size

    // ---- diagnostics and test-only fault injection --------------------------------------------
    virtual void diagnostic(const std::string& message, DiagnosticLevel level) = 0;
    [[nodiscard]] virtual bool take_restore_fault() = 0; // consume one injected restoration failure
};

// The yield / quiesce / rollback algorithm. Defined in src/runtime/expert_offload/device_lease.cpp; they
// read the pools ONLY through an ImageDeviceLease. The chat Program's probe_image_yield / yield_for_image /
// release_from_yield / begin_image_quiesce are thin forwarders to these, passing its DeviceLease.

// The pure fit answer: the yield plan over the pools as they stand plus the device's own free bytes, with
// nothing quiesced, drained, synchronized or unmapped. Takes the VRAM lock. The two device numbers come
// from ONE device_vram_snapshot() read. `eviction` is the caller's required say-so about a kept expert
// pool: EvictPool, the only value, authorises moving the frames, so the fit is the honest frontier the
// caller asked for and never the KV-only promise (see the enum's comment for why no keep arm exists).
[[nodiscard]] ImageYieldProbe probe_fit(ImageDeviceLease& lease, std::uint64_t target_bytes,
                                        std::uint64_t margin_bytes, ResidencyEviction eviction);

// Reach a safe point (Quiesced), yield physical VRAM toward target+margin, land the pools, record the
// lease. Throws logic_error if the Program is not Quiesced; unwinds the pools on any yield failure.
// `eviction` is required: EvictPool, its only value, is the caller's say-so to take the expert frames back,
// and the yield resizes the whole pool toward target+margin. There is no keep arm left to advertise: the
// zero-frame yield that used to answer a keep request, and the 503 the request path raised on it, are
// unreachable with the arm deleted (see the enum's comment for why).
[[nodiscard]] ImageYieldLeaseToken yield_for_image(ImageDeviceLease& lease, std::uint64_t target_bytes,
                                                   std::uint64_t margin_bytes, ResidencyEviction eviction);

// Give back everything yield_for_image took and return to Quiesced. Idempotent; throws logic_error on a
// stale lease (the execution state moved under it) and runtime_error on an injected restore fault.
void release_from_yield(ImageDeviceLease& lease, const ImageYieldLeaseToken& token);

// The token a host-pin loan hands back: what the lane asked for, what the expert tier gave back, the
// room the lane may page-lock now (the released chunks PLUS the room that was already free), and the
// shortfall the caller must decide about. `before_pinned` is the tier's size when the loan opened, the
// figure the return's accounting is read against.
struct HostPinLeaseToken {
    std::uint64_t requested_bytes = 0;
    std::uint64_t released_bytes  = 0;
    std::uint64_t granted_bytes   = 0;
    std::uint64_t deficit_bytes   = 0;
    std::uint64_t before_pinned   = 0;
    bool          active          = false;
};

// Ask the chat model's expert tier for `need_bytes` + `margin_bytes` of page-locked RAM, for the
// duration of one image job. Reads the free room first, drains the tier's published pageable records in
// their own ask, and then bills the page-lock shortfall that is left in rounds measured on the tier's own
// pinned total. The rounds aim at the shortfall PLUS five percent (kHostPinAskHeadroomRatio): the owner's
// ruling of 2026-12-29, that a picture whose block cache is fully page-locked is the fast picture and the
// whole retirement travels back to the chat when the draw ends, so the cheap side of the trade is taking a
// little too much and lending short is the expensive side. The bound is that target, never the whole
// request: the tier keeps what the machine already gives the lane, and the records are paid for separately
// because shrink spends its byte budget on them first and they free no page-lock room. The token's
// requested/granted/deficit numbers stay priced on `need_bytes` + `margin_bytes`, so the headroom is room
// the loan takes, not a requirement the lane has to meet. Refuses with
// std::logic_error while a release is still landing (room that is not free yet is not room), and
// records the grant. A tier at its floor cannot pay: the token then carries a deficit and a smaller
// grant, which is an honest answer and not a failure -- the caller decides what a partial loan buys.
//
// One loan at a time, like the interlude itself: a second call while one is open throws. The
// algorithm lives here, in the fork's own file, and touches the tier only through the five facade
// methods above; program_impl.h's DeviceLease is the one place that reaches the real tier.
[[nodiscard]] HostPinLeaseToken lend_host_pin(ImageDeviceLease& lease, std::uint64_t need_bytes,
                                              std::uint64_t margin_bytes);

// Hand the chunks back, so the expert tier grows toward the size it had before the picture. Idempotent:
// the same token returns exactly once, and a token that lent nothing asks for no growth -- a job that
// fails, is cancelled and completes all release their loan through this one call.
void return_host_pin(ImageDeviceLease& lease, const HostPinLeaseToken& token);

// Quiesce to a yieldable point WITHOUT yielding VRAM: close the door, preempt + drain the worker,
// invalidate the graphs. False means the frontier missed the deadline (nothing moved, cleanly unwound to
// Running, the LLM keeps serving). Pair a true return with end_image_quiesce_publish().
[[nodiscard]] bool begin_image_quiesce(ImageDeviceLease& lease, std::uint64_t drain_deadline_ms);

} // namespace infernix::image

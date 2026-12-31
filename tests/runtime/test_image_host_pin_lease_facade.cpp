// Host-pin lease contract (image host-pin plan, Task 3).
//
// The picture's DiT block cache must be page-locked for the copy stream's H2D to overlap the DiT
// math; on Windows the page-lock budget is the adapter's shared system memory, and the chat model's
// offloaded expert tier claims it at startup (measured on the deployed engine: need 6658 MiB, room
// 651 MiB, 195 of the cache's objects pageable, the DiT loop 204.8 s of a 231.3 s job). The tier
// already lends and reclaims pinned chunks for RAM pressure, so the interlude asks it for the room
// and pays it back afterwards.
//
// This suite drives that algorithm (src/runtime/expert_offload/device_lease.cpp's lend_host_pin /
// return_host_pin) against a scripted ImageDeviceLease: host only, no CUDA, no artifact, no serve.
// The lease's five host-pin methods carry a "no expert tier" default (a Program with resident
// experts, or qwen3_5, answers room 0 / shrink 0), so a lane over a Program that has no tier to
// borrow from draws exactly as it did before the lease existed -- the rows below pin that too.

#include "infernix/image/device_lease.h"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using infernix::DiagnosticLevel;
using infernix::image::DeviceVramSnapshot;
using infernix::image::ExecutionSnapshot;
using infernix::image::HostPinLeaseToken;
using infernix::image::ImageDeviceLease;
using infernix::image::LeaseState;

constexpr std::uint64_t kMiB = 1ULL << 20;

int failures = 0;
void check(bool condition, const char* what) {
    std::cout << (condition ? "ok: " : "FAIL: ") << what << '\n' << std::flush;
    if (!condition) { ++failures; }
}

// The VRAM half, implemented and inert (this suite is about the host half). The host half is left
// to the interface's defaults, so one row can drive a Program that carries no expert tier at all.
class VramHalfLease : public ImageDeviceLease {
public:
    // ---- the VRAM half, inert here ----
    [[nodiscard]] std::unique_lock<std::mutex> lock_vram() override {
        return std::unique_lock<std::mutex>(vram_mutex_);
    }
    std::uint64_t device_free_bytes() override { return 0; }
    [[nodiscard]] DeviceVramSnapshot device_vram_snapshot() override { return {}; }
    void synchronize_device() override {}
    std::uint64_t pool_bytes() override { return 0; }
    std::uint32_t frames() override { return 0; }
    std::uint64_t frame_bytes() override { return 0; }
    std::uint64_t lendable_bytes() override { return 0; }
    [[nodiscard]] bool any_lease_out() override { return false; }
    std::uint32_t resize_frames(std::uint32_t) override { return 0; }
    void          set_pool_now() override {}
    [[nodiscard]] bool has_kv() override { return false; }
    [[nodiscard]] bool has_pool() override { return false; }
    std::uint64_t kv_mapped_bytes() override { return 0; }
    std::uint64_t kv_floor_bytes() override { return 0; }
    std::uint32_t kv_base_pages() override { return 0; }
    std::uint32_t kv_backed_pages() override { return 0; }
    std::uint64_t kv_mapped_bytes_for(std::uint32_t) override { return 0; }
    [[nodiscard]] bool kv_can_back(std::uint32_t) override { return false; }
    std::uint32_t kv_grow_pages() override { return 0; }
    std::uint64_t kv_chunk_bytes() override { return 0; }
    void kv_free_top_to(std::uint32_t) override {}
    bool kv_restore_to(std::uint32_t) override { return false; }
    [[nodiscard]] ExecutionSnapshot capture_execution() override { return {}; }
    void require_state(LeaseState) override {}
    void set_state(LeaseState) override {}
    void begin_quiesce() override {}
    void abort_quiesce_to_running() override {}
    void mark_interlude_degraded() override {}
    void invalidate_graphs() override {}
    void end_image_quiesce_publish() override {}
    [[nodiscard]] bool graphs_inert() override { return true; }
    [[nodiscard]] bool drain_worker(std::uint64_t) override { return true; }
    void wake_worker() override {}
    void request_preempt(std::uint64_t) override {}
    [[nodiscard]] std::uint64_t quiesced_epoch() const override { return 0; }
    [[nodiscard]] bool interlude_yieldable() override { return true; }
    void diagnostic(const std::string&, DiagnosticLevel) override {}
    [[nodiscard]] bool take_restore_fault() override { return false; }

protected:
    std::mutex vram_mutex_;
};

// A Program that carries no offloaded expert tier: it never implements the host half, and the
// interface's defaults (room 0, shrink 0, no release in flight, no growth) are its whole answer.
class NoTierLease final : public VramHalfLease {};

// The scripted lease: the host half answers from the numbers the rows below set.
class ScriptedLease final : public VramHalfLease {
public:
    std::uint64_t room         = 0;   // host_pin_room_bytes()
    std::uint64_t shrinkable   = 0;   // what the tier can give back above its floor
    bool          releasing    = false;
    std::uint64_t pinned_bytes = 40ULL * 1024 * kMiB;

    // False: the tier gives back PAGEABLE records, whose release moves no page-lock budget at all
    // (HostExpertTier::shrink bills unpinned records and pinned chunks in one number).
    bool pinned_release   = true;
    std::uint64_t released_records = 0;   // what the tier handed back, whatever kind of memory it was

    // The tier's pageable records, which its shrink bills its byte budget on FIRST (host_pin_unpinned_bytes).
    // Zero keeps the scripted tier's old shape: every asked byte lands on the pinned chunks.
    // The published number is the tier's OWN committed-record count (HostExpertTier::shrinkable_split's records
    // term, host_expert_tier.cpp:1448), so it carries the two sets the real tier carries and the split is not
    // the ask's price:
    //   unpinned_records    - the records shrink can hand over (free, or held by a key it can unhold)
    //   unpinned_stuck      - committed records the tier KEEPS: a promotion is queued or its copy unpublished,
    //                         so HostExpertTier::shrink_unpinned's unhold(key) returns false (:1144)
    //   unpinned_unpublished- records the tier holds at shrink time that the published split never counted:
    //                         the fill landed after program_impl.h's publish_host_pin_room() ran (:5025, which
    //                         is BEFORE the pressure shrink at :5058)
    std::uint64_t unpinned_records = 0;
    std::uint64_t unpinned_stuck = 0;
    std::uint64_t unpinned_unpublished = 0;

    std::uint64_t shrink_requests = 0;
    std::uint64_t shrink_last     = 0;
    std::uint64_t shrink_asked    = 0;   // the sum of every ask: the price the tier was billed
    // A shrink that itself takes wall time (the tier's device synchronize, its decommit hand-off): the
    // loan's door bound has to cover the asks, not only the release polls.
    std::uint64_t shrink_sleep_first_ms = 0;
    std::vector<std::uint64_t> growth_requests;

    // ---- the host half, scripted ----
    std::uint64_t host_pin_room_bytes() override { return room; }
    std::uint64_t host_pin_unpinned_bytes() override { return unpinned_records + unpinned_stuck; }
    std::uint64_t shrink_host_pin(std::uint64_t bytes) override {
        ++shrink_requests;
        shrink_last = bytes;
        shrink_asked += bytes;
        if (shrink_requests == 1 && shrink_sleep_first_ms != 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(shrink_sleep_first_ms));
        }
        // HostExpertTier::shrink spends the ask on the pageable records first, and they free no
        // page-lock room: only what is left of the ask reaches the pinned chunks above the floor. The
        // records it can spend are the free and unholdable ones PLUS whatever the published split missed,
        // which becomes visible here; the stuck set is billed only as far as it can go, which is not at all.
        const std::uint64_t billable = unpinned_records + unpinned_unpublished;
        const std::uint64_t on_records = bytes < billable ? bytes : billable;
        const std::uint64_t from_free = on_records < unpinned_records ? on_records : unpinned_records;
        unpinned_records -= from_free;
        unpinned_unpublished -= (on_records - from_free);
        unpinned_records += on_records - from_free;   // the published split catches up after the shrink
        const std::uint64_t rest = bytes - on_records;
        const std::uint64_t gave = rest < shrinkable ? rest : shrinkable;
        shrinkable -= gave;
        released_records += on_records + gave;
        if (pinned_release) { pinned_bytes -= gave; }
        return on_records + gave;
    }
    [[nodiscard]] bool host_pin_releasing() override { return releasing; }
    void begin_host_pin_return(std::uint64_t bytes) override {
        growth_requests.push_back(bytes);
        pinned_bytes += bytes;
    }
    std::uint64_t host_pin_pinned_bytes() override { return pinned_bytes; }
};

// The loan pays from the tier, not from hope: the grant is the free room plus what the tier gave
// back, and the lane is told the truth about a tier that cannot pay the whole request.
void test_loan_pays_from_the_tier() {
    ScriptedLease lease;
    lease.room = 651 * kMiB;
    lease.shrinkable = 40ULL * 1024 * kMiB;
    const std::uint64_t need = 6658 * kMiB;
    const std::uint64_t margin = 512 * kMiB;

    const std::uint64_t target = (need + margin - 651 * kMiB) * 21 / 20;   // plus the five percent
    const HostPinLeaseToken t = lend_host_pin(lease, need, margin);
    check(t.active, "the lease is open");
    check(t.requested_bytes == need + margin, "the lease records what the lane asked for");
    check(t.released_bytes == target,
          "the tier gave back the shortfall plus its headroom, never the whole request");
    check(t.granted_bytes == 651 * kMiB + target, "the grant is the free room plus the released chunks");
    check(t.deficit_bytes == 0, "a tier that can pay leaves no deficit");
    check(lease.shrink_requests == 1 && lease.shrink_last == target,
          "the tier is asked once, and for the padded shortfall only");
    return_host_pin(lease, t);
}

// A tier at its floor cannot pay: the lease opens with an honest deficit and a smaller grant, so
// the caller decides what a partial loan is worth. It never reports a full loan it did not get.
void test_tier_at_the_floor_reports_the_deficit() {
    ScriptedLease lease;
    lease.room = 0;
    lease.shrinkable = 1000 * kMiB;
    const HostPinLeaseToken t = lend_host_pin(lease, 6658 * kMiB, 0);
    check(t.active, "the lease opens on a partial loan");
    check(t.granted_bytes == 1000 * kMiB, "the grant is what the machine can give");
    check(t.deficit_bytes == 6658 * kMiB - 1000 * kMiB, "the shortfall is named as a deficit");
    return_host_pin(lease, t);
}

// A Program with no expert tier to borrow from (a resident-weights model, the dense lane) answers
// the interface's defaults: room 0, shrink 0. The lane then asks for nothing and the picture runs
// as it did before the lease existed -- the loan is additive, never a new dependency.
void test_a_program_without_a_tier_lends_nothing() {
    ScriptedLease lease;   // room 0, shrinkable 0: a tier with nothing above its floor
    const std::uint64_t kept = lease.pinned_bytes;
    const HostPinLeaseToken t = lend_host_pin(lease, 4 * kMiB, 0);
    check(t.granted_bytes == 0 && t.deficit_bytes == 4 * kMiB,
          "no room to lend: the grant is zero and the whole request is a deficit");
    check(lease.pinned_bytes == kept, "the tier gave nothing, so its size did not move");
    return_host_pin(lease, t);
    check(lease.growth_requests.empty(),
          "a loan of zero bytes is never handed back: no empty growth is asked for");
}

// The same answer from the other side: a Program that carries no expert tier at all never
// implements the five methods, and the interface's defaults (room 0, shrink 0, no release, no
// growth) make the loan empty. A dense chat model therefore draws exactly as before the lease.
void test_the_interface_defaults_answer_no_loan() {
    NoTierLease lease;   // only the VRAM half implemented; the host half is the interface's default
    const HostPinLeaseToken t = lend_host_pin(lease, 6658 * kMiB, 512 * kMiB);
    check(t.granted_bytes == 0 && t.released_bytes == 0,
          "the default tier lends nothing and reports no released chunks");
    check(t.deficit_bytes == 6658 * kMiB + 512 * kMiB, "the whole request is a deficit");
    check(!t.active || t.released_bytes == 0, "an empty loan never claims chunks");
    return_host_pin(lease, t);   // must be a no-op, not a growth request of 0
}

// One lease at a time, and the return runs exactly once: a cancellation and a CUDA exception must
// not both hand the same chunks back, and a second loan while one is open is a caller bug.
void test_one_lease_and_exactly_one_return() {
    ScriptedLease lease;
    lease.room = 0;
    lease.shrinkable = 8ULL * 1024 * kMiB;
    const HostPinLeaseToken t = lend_host_pin(lease, 6658 * kMiB, 0);

    bool second_threw = false;
    try {
        (void)lend_host_pin(lease, 100, 0);
    } catch (const std::logic_error&) {
        second_threw = true;
    }
    check(second_threw, "a second loan while one is active is refused, not queued");

    return_host_pin(lease, t);
    return_host_pin(lease, t);   // idempotent: the same token returns once
    check(lease.growth_requests.size() == 1, "the chunks are handed back exactly once");
    check(!lease.growth_requests.empty() && lease.growth_requests.front() == t.released_bytes,
          "the return is the size that was lent, no more");
}

// Room that is not free yet is not room: while the tier is still releasing chunks, lending would
// promise the lane an allocation the driver has not given back. The row fails loud, and the caller
// treats it as "the picture cannot run now", which is the preflight's own answer.
void test_no_loan_while_the_tier_is_releasing() {
    ScriptedLease lease;
    lease.room = 0;
    lease.shrinkable = 5000 * kMiB;
    lease.releasing = true;
    bool threw = false;
    try {
        (void)lend_host_pin(lease, 5000 * kMiB, 0);
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "lending into a release in flight is refused");
    check(lease.shrink_requests == 0, "the tier was not asked to shrink while it was releasing");
}

// A loan that borrowed nothing must leave NOTHING outstanding. The common case on a machine with
// room to spare is short_by == 0: the tier is never asked, so it gives back zero bytes, and the
// token is inactive. The outstanding ledger has to mirror that, because the interlude's return runs
// only for an active token (an inactive one has nothing to hand back): a ledger left open by a loan
// that took nothing is never closed, and the NEXT picture's loan then throws -- on the production
// path, behind the interlude's closed submit door, which is the chat dying on the second picture.
void test_a_loan_that_borrowed_nothing_leaves_no_ledger() {
    ScriptedLease lease;
    lease.room = 20ULL * 1024 * kMiB;   // the machine can already page-lock the whole cache
    const HostPinLeaseToken t = lend_host_pin(lease, 6658 * kMiB, 512 * kMiB);
    check(!t.active, "a loan the tier paid for is not an open lease");
    check(t.released_bytes == 0 && lease.shrink_requests == 0,
          "the tier was never asked to shrink, because the room was already there");
    check(t.deficit_bytes == 0, "the grant covers the request, so there is no deficit");

    // The second picture on the same process: with the ledger left open by the first loan, this
    // throws "a loan is already outstanding" forever.
    bool second_threw = false;
    HostPinLeaseToken t2{};
    try {
        t2 = lend_host_pin(lease, 6658 * kMiB, 512 * kMiB);
    } catch (const std::logic_error&) {
        second_threw = true;
    }
    check(!second_threw, "a loan that borrowed nothing does not block the next picture");
    check(t2.granted_bytes == 20ULL * 1024 * kMiB, "the second picture gets the same grant");
    return_host_pin(lease, t2);
    return_host_pin(lease, t);
    check(lease.growth_requests.empty(),
          "nothing was borrowed, so the tier is asked for no growth");
}

// The loan is PRICED in page-locked bytes, not in released records. HostExpertTier::shrink gives
// back the pageable unpinned records first and returns one number for both kinds, and freeing a
// pageable record does not enlarge the page-lock budget by one byte: a loan billed on that number
// reports a full grant and a zero deficit while the lane's cudaHostAlloc still fails, which is the
// exact failure this lease exists to fix -- the picture silently drawing over SSD again.
void test_the_loan_is_priced_in_page_locked_bytes() {
    ScriptedLease lease;
    lease.room           = 0;
    lease.shrinkable     = 8ULL * 1024 * kMiB;
    lease.pinned_release = false;   // the tier's release moves only pageable records
    const HostPinLeaseToken t = lend_host_pin(lease, 6658 * kMiB, 0);
    check(lease.released_records == 6658 * kMiB * 21 / 20,
          "the tier did hand back the asked bytes (the target, headroom included), so the shrink ran");
    check(t.released_bytes == 0, "none of it was page-locked room, so the loan is empty");
    check(!t.active, "an empty loan is not an open lease");
    check(t.granted_bytes == 0, "the grant is the real room, not the released byte count");
    check(t.deficit_bytes == 6658 * kMiB, "the lane is told the whole request is unfunded");
    return_host_pin(lease, t);
    check(lease.growth_requests.empty(),
          "a loan of no page-locked bytes is never handed back as growth");
}

// The ask must carry the tier's own pageable share on top of the page-lock shortfall. Measured on the
// deployed engine (the 18:58:35 refusals, three of them, 1536x1536, steps 8): the job needed 6659 MiB
// page-locked, the machine had 261 MiB free, the tier held 37800 MiB of lendable chunks and a pageable
// set of 189 MiB. The lane asked for the shortfall 6398 MiB only; shrink spent 189 MiB of that ask on
// the pageable records, which free no page-lock room, so the pinned gain stopped at 6209 MiB and the
// loan landed 189 MiB short. The strict gate read exactly that and refused the picture: "needs 6659 MiB
// ... can page-lock 6471 MiB". Asking for the shortfall plus the pageable share pays the records off the
// top, so the whole shortfall reaches the pinned chunks and the same picture is served page-locked.
void test_the_ask_carries_the_pageable_share_on_top() {
    ScriptedLease lease;
    lease.room             = 261 * kMiB;
    lease.pinned_bytes     = 40ULL * 1024 * kMiB;
    lease.shrinkable       = 37800 * kMiB;   // pinned chunks above the tier's floor
    lease.unpinned_records = 189 * kMiB;     // the pageable set shrink bills first
    const std::uint64_t need   = 6659 * kMiB;
    const std::uint64_t target = (need - 261 * kMiB) * 21 / 20;   // the shortfall plus its headroom

    const HostPinLeaseToken t = lend_host_pin(lease, need, 0);
    check(lease.shrink_asked == target + 189 * kMiB,
          "the tier is billed the padded target plus its own pageable share");
    check(t.released_bytes == target,
          "the whole target reaches the pinned chunks, past the records");
    check(t.granted_bytes == 261 * kMiB + target,
          "the grant is the free room plus the pinned chunks given back");
    check(t.deficit_bytes == 0, "no deficit, so the strict gate has nothing to refuse");
    check(t.active, "the loan is open: the tier gave page-locked room");
    return_host_pin(lease, t);
    check(lease.growth_requests.size() == 1 && lease.growth_requests.front() == t.released_bytes,
          "only the pinned chunks are handed back, not the pageable records");
}

// The published record set is the tier's own committed count, not a promise that shrink can hand it over:
// HostExpertTier::shrink_unpinned keeps every key whose promotion is queued or whose copy is unpublished
// (host_expert_tier.cpp:1144), while shrinkable_split's records term (:1448) counts them all. So the
// over-ask above must never be taken at face value: the retired page-locked total is bounded by the job's
// own shortfall, because every byte past it is chat expert capacity the picture has no use for. Here the
// published 189 MiB is a 63 MiB giveable set and a 126 MiB stuck set, so a single ask of the shortfall
// plus the published set retires 126 MiB of pinned chunks BEYOND the 6398 MiB the job needs.
void test_the_published_record_set_never_buys_extra_pinned_retirement() {
    ScriptedLease lease;
    lease.room             = 261 * kMiB;
    lease.pinned_bytes     = 40ULL * 1024 * kMiB;
    lease.shrinkable       = 37800 * kMiB;
    lease.unpinned_records = 63 * kMiB;    // giveable
    lease.unpinned_stuck   = 126 * kMiB;   // published, kept by the tier: unhold() returns false
    const std::uint64_t need = 6659 * kMiB;

    const std::uint64_t target = (need - 261 * kMiB) * 21 / 20;   // the bound is need plus headroom
    const HostPinLeaseToken t = lend_host_pin(lease, need, 0);
    check(t.released_bytes == target,
          "the page-locked retirement stops at the job's need plus its headroom");
    check(t.granted_bytes == 261 * kMiB + target,
          "the grant is the free room plus the pinned chunks given back");
    check(t.deficit_bytes == 0, "the giveable records plus the target pay the whole request");
    return_host_pin(lease, t);
    check(lease.growth_requests.size() == 1 && lease.growth_requests.front() == t.released_bytes,
          "the return is priced on the chunks the loan took, so the chat gets exactly what it lost");
}

// The other direction of the same staleness: program_impl.h publishes the split (at :5025) BEFORE the
// RAM-pressure shrink of the same pass (:5058), and the expert agent fills records on its own worker, so
// a set that is NOT in the published number is still there when the ask runs. A single ask of the
// shortfall is then spent 189 MiB on those records and the loan lands short, which the strict gate reads
// as a machine that cannot paint the picture. The loan pays the shortfall in rounds, measured on the
// tier's own page-locked total, so a records set that shows up late is billed on top and the draw is served.
void test_records_that_land_after_the_publish_are_paid_for() {
    ScriptedLease lease;
    lease.room                  = 261 * kMiB;
    lease.pinned_bytes          = 40ULL * 1024 * kMiB;
    lease.shrinkable            = 37800 * kMiB;
    lease.unpinned_unpublished  = 189 * kMiB;   // the fill landed after the split was published
    const std::uint64_t need = 6659 * kMiB;

    const std::uint64_t target = (need - 261 * kMiB) * 21 / 20;   // the shortfall plus its headroom
    const HostPinLeaseToken t = lend_host_pin(lease, need, 0);
    check(t.released_bytes == target,
          "the whole target reaches the pinned chunks, over the records that landed late");
    check(t.granted_bytes == 261 * kMiB + target, "the lane is given the page-lock it asked for");
    check(t.deficit_bytes == 0, "no deficit, so the strict gate has nothing to refuse");
    check(t.active, "the loan is open: the tier gave page-locked room");
    return_host_pin(lease, t);
    check(lease.growth_requests.size() == 1 && lease.growth_requests.front() == t.released_bytes,
          "one return, priced on the pinned chunks the loan took");
}

// The records drain of the first round is bounded by the JOB, not by the published set. Shrink spends
// the ask on the records it can reach and on pinned chunks for the rest, and the published count is the
// tier's committed total, so a published set far larger than the page-lock shortfall, of records the
// tier keeps (a queued promotion), retires that whole set of pinned chunks for a picture that needed a
// slice of it: 189 MiB published for a 9 MiB need strips 180 MiB of chat expert capacity that the loan
// then has to hand back. The drain buys the later ask a clear path to the pinned chunks, so asking for
// more than the shortfall is never what the job paid for.
void test_the_records_drain_is_capped_by_the_jobs_own_need() {
    ScriptedLease lease;
    lease.room           = 6500 * kMiB;
    lease.pinned_bytes   = 40ULL * 1024 * kMiB;
    lease.shrinkable     = 37800 * kMiB;
    lease.unpinned_stuck = 189 * kMiB;   // published, kept by the tier: unhold() returns false
    const std::uint64_t need   = 6509 * kMiB;   // 9 MiB past the free room
    const std::uint64_t target = 9 * kMiB * 21 / 20;   // that 9 MiB, plus the loan's headroom

    const HostPinLeaseToken t = lend_host_pin(lease, need, 0);
    check(t.released_bytes == target,
          "the tier is stripped by the job's 9 MiB and its headroom, not by the 189 MiB it published");
    check(t.granted_bytes == 6500 * kMiB + target, "the free room plus the asked bytes pay the request");
    check(t.deficit_bytes == 0, "no deficit, so the strict gate has nothing to refuse");
    return_host_pin(lease, t);
    check(lease.growth_requests.size() == 1 && lease.growth_requests.front() == target,
          "the chat gets back exactly what it lost, the headroom included");
}

// The loan's bound covers the ASKS, not only the release polls. A shrink is the tier's device
// synchronize plus its decommit hand-off, and the interlude holds its submit door (the chat is stopped)
// for the drain, this release and the restoration, so a tier that spends the whole bound on the first
// round has bought the lane no page-locked room at all -- and a second ask of a tier that is at its
// floor is the chat's blackout for nothing. The loan then reports the deficit it has and stops.
void test_the_loan_stops_asking_when_its_own_deadline_passes() {
    ScriptedLease lease;
    lease.room                  = 0;
    lease.pinned_bytes          = 40ULL * 1024 * kMiB;
    lease.shrinkable            = 0;             // the tier is at its floor for pinned chunks
    lease.unpinned_records      = 189 * kMiB;    // giveable records, which buy no page-lock room
    lease.shrink_sleep_first_ms = 60500;         // the first shrink eats the loan's whole bound
    const HostPinLeaseToken t = lend_host_pin(lease, 6658 * kMiB, 0);
    check(lease.shrink_requests == 1, "the loan asks the tier once the bound is spent, and never again");
    check(t.released_bytes == 0 && t.granted_bytes == 0, "no page-locked room was there to lend");
    check(t.deficit_bytes == 6658 * kMiB, "the whole request is an honest deficit, not a throw");
    check(!t.active, "an empty loan is not an open lease");
    return_host_pin(lease, t);
    check(lease.growth_requests.empty(), "nothing was borrowed, so nothing is handed back");
}

// The loan asks PAST the strict shortfall. The owner's ruling of 2026-12-29: a picture whose DiT block
// cache is fully page-locked finishes far faster than one that misses on the last megabytes, and every
// borrowed byte travels back to the chat when the draw ends, so five percent over the need is the cheap
// side of the trade and lending short is the expensive one. The tier's floor bounds the extra.
void test_the_loan_asks_five_percent_past_the_strict_need() {
    ScriptedLease lease;
    lease.room         = 261 * kMiB;
    lease.pinned_bytes = 40ULL * 1024 * kMiB;
    lease.shrinkable   = 37800 * kMiB;
    const std::uint64_t need     = 6659 * kMiB;
    const std::uint64_t short_by = need - 261 * kMiB;
    const std::uint64_t target   = short_by + short_by / 20;   // the five percent headroom

    const HostPinLeaseToken t = lend_host_pin(lease, need, 0);
    check(t.released_bytes == target,
          "the loan takes the shortfall plus its headroom, not the bare minimum");
    check(t.granted_bytes == 261 * kMiB + target, "the grant is the room plus what the tier gave back");
    check(t.deficit_bytes == 0, "the job's own price is met, with room to spare");
    check(t.requested_bytes == need, "the price the lane reported is still its real need");
    return_host_pin(lease, t);
    check(lease.growth_requests.size() == 1 && lease.growth_requests.front() == target,
          "the chat is handed back every byte the headroom took, not just the need");
}

} // namespace

int main() {
    test_loan_pays_from_the_tier();
    test_tier_at_the_floor_reports_the_deficit();
    test_a_program_without_a_tier_lends_nothing();
    test_the_interface_defaults_answer_no_loan();
    test_one_lease_and_exactly_one_return();
    test_no_loan_while_the_tier_is_releasing();
    test_a_loan_that_borrowed_nothing_leaves_no_ledger();
    test_the_loan_is_priced_in_page_locked_bytes();
    test_the_ask_carries_the_pageable_share_on_top();
    test_the_published_record_set_never_buys_extra_pinned_retirement();
    test_records_that_land_after_the_publish_are_paid_for();
    test_the_records_drain_is_capped_by_the_jobs_own_need();
    test_the_loan_stops_asking_when_its_own_deadline_passes();
    test_the_loan_asks_five_percent_past_the_strict_need();
    std::cout << (failures == 0 ? "IMAGE_HOST_PIN_LEASE_FACADE_TEST: PASS"
                                : "IMAGE_HOST_PIN_LEASE_FACADE_TEST: FAIL")
              << " (" << failures << ")\n";
    return failures == 0 ? 0 : 1;
}

#pragma once

// The image lane's yield/probe value types, moved out of include/infernix/types.h (WP-D): types.h is the
// highest-churn public header and the two structs below are image-interlude vocabulary that no chat path
// reads. They keep the top-level `infernix` namespace so the public Engine lease API
// (supports_image_interlude / run_image_interlude / probe_image_yield) is spelled exactly as before;
// engine.h includes this header for them. This is data, not a device-lease interface -- the narrow lease
// seam is infernix::image::ImageDeviceLease in infernix/image/device_lease.h.

#include <cstdint>

namespace infernix {

// What a running image interlude hands its job: the physical VRAM bytes the yield freed, the free
// bytes the device itself had at the instant those pools landed where the yield put them, and the
// image's dedicated CUDA stream, carried as a void* because the public header has no CUDA include
// (it is a cudaStream_t created for the interlude and destroyed when the job returns). The stream
// is blocking, so the legacy default stream orders against it: image work submitted on either
// route stays correctly sequenced without the job owning cross-stream synchronization.
//
// The second field is here because the FIRST one is not enough and a pre-yield probe is worse. What a
// job can actually allocate is what the card gave it, measured inside its own interlude; a probe read
// before the quiesce measures a card that may be somebody else's yielded one. Measured on the deployed
// engine: a job probed at a promise of 18092 MiB and its own yield delivered 14400.
struct ImageInterludeContext {
    std::uint64_t freed_bytes       = 0;
    std::uint64_t device_free_bytes = 0; // free at the yield, AFTER the pools moved
    void* image_stream              = nullptr;
    // The page-locked RAM the chat model's expert tier lent this job for its DiT block cache, measured
    // INSIDE the interlude after the tier gave its chunks back -- the same reason device_free_bytes is
    // read here and not probed before: a promise read before the quiesce is somebody else's number.
    // The lane checks its own coverage against it (image_device_util.h's HostCacheAccounting) instead
    // of guessing that the room it asked for is the room it got. 0: no loan (a model with no expert
    // tier to borrow from, or a lane that asked for nothing). Read it with the job's own price: a job the
    // family PRICED (`PreparedJob::host_pin_bytes` > 0) that comes back with 0 is the strict lane's
    // refusal, not a benign no-lender case -- the grant is the authority, so 0 means the tier paid
    // nothing toward the cache.
    std::uint64_t host_pin_granted_bytes = 0;
};

// The answer to "would an image job wanting this much VRAM fit?", computed before anything is
// quiesced or unmapped: the same pure yield plan the interlude applies, over the pools as they stand,
// plus what the device already has free. `fits` holds when freed_bytes_expected + device_free_bytes
// covers target_bytes + margin_bytes + headroom_bytes. A caller that gets false refuses the request
// without ever closing the LLM's submit door.
struct ImageYieldProbe {
    bool fits = false;
    // Why a false `fits` deserves to be doubted, and the only thing that makes it so. The yield plan keeps
    // the frame pool WHOLE while the LLM holds a residency lease (plan_image_yield's frames_movable is
    // false), so the promise above is then a KV-only number -- not the frontier this job would get, because
    // an interlude starts by taking the ring back (begin_image_quiesce) and only then yields. A serving
    // layer must not refuse on that no: it must let the job in and let the post-yield net, which measures
    // the bytes the yield ACTUALLY delivered, decide. Set only when a lease is genuinely out AND the plan
    // freed no frames: a pool that is down to its never-lent quarter is an honest no, and stays one.
    //
    // Liveness (final review I1): no production caller can ask the lane to KEEP the expert pool - the lease
    // facade's only eviction value is EvictPool (include/infernix/image/device_lease.h:58) - so this branch
    // is driven today by the chat planner's own keep rule plus the service's fake, and the keep-path 503 is
    // NOT a live guarantee. See src/runtime/expert_offload/device_lease.cpp:34-40.
    bool expert_pool_frozen_by_lease = false;
    std::uint64_t target_bytes         = 0;
    std::uint64_t margin_bytes         = 0;
    std::uint64_t freed_bytes_expected = 0; // plan_image_yield's total_freed, on the pools' own grids
    std::uint64_t device_free_bytes    = 0; // free before anything is unmapped
    std::uint64_t headroom_bytes       = 0; // the display headroom the sizing path reserves
    // What the machine can page-lock for the picture's block cache RIGHT NOW: the adapter's shared
    // system memory less what the process has already page-locked, less the ledger's margin. The
    // serving lane reads it to refuse a job whose cache cannot be pinned BEFORE it closes the LLM's
    // submit door -- a job that draws on a pageable cache is correct, just several times slower, and
    // the operator's strict mode turns that refusal on (INFERNIX_TMP_IMAGE_PIN_STRICT, the name
    // src/core/temporary_switches.cpp registers).
    std::uint64_t host_pin_room_bytes = 0;
    // On top of that room, as of this probe: what the chat model's tier can LEND for the draw (the pinned
    // chunks its shrink can retire above Options::min_slots), the pageable records shrink bills its byte
    // budget on BEFORE it reaches those chunks, and whether a release the driver has not taken is running
    // (during which the tier cannot lend at all). The strict gate prices the cache on room plus the loan it
    // can actually PAY -- not room alone, which is near zero on a tier-crowded card, and not the raw
    // lendable, which a big pageable record set can starve. All three are the Program's published snapshot
    // of engine-thread state: they age between the probe and the interlude's own ask, exactly as the room
    // number does, and the loan reports what it really got.
    std::uint64_t host_pin_lendable_bytes   = 0;
    std::uint64_t host_pin_unpinned_bytes   = 0;
    bool          host_pin_release_in_flight = false;
    // The loan's doors shut at the last publish (the tier is not quiet, or no RAM monitor): the tier cannot
    // lend right now, which is a reason to refuse a job that needs the loan -- and the reason is said, not
    // hidden behind a zeroed lendable.
    bool          host_pin_doors_shut        = false;
};

} // namespace infernix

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
};

} // namespace infernix

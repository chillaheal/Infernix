#pragma once

// Shared device utilities for the runtime-internal image modules (the DiT/VAE pipeline, the text
// tower): the BF16 codec, Tensor views, CUDA error wrapping, the #17 ledger's RAII Buf, and the
// streamed upload of one artifact object into the qualified Contiguous-BF16 / RowScale-FP8 Weight
// ABI. Every image-lane device allocation goes through Buf so ONE ledger accounts it. Header-only
// (everything inline); __global__ kernels stay in the consuming .cu translation units. Consumed
// only by infernix_qwen_image_runtime sources.

#include "artifact/reader.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "core/weight_view.h"
// The claim machine and the site labels, for the peak handover below (PeakReservation, PeakClaimSite). The
// ledger's header is CUDA-free and includes no allocator, so this is the only direction the dependency runs:
// the code that owns a device buffer is the code that can hand the reservation's bytes to whoever writes them.
#include "models/qwen_image/image_device_need.h"

#include <cuda_runtime.h>

#include <array>
#include <atomic>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <exception>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::models::qwen_image {

using T = std::vector<float>;

// ---- host BF16 codec (identical to the qualified route) ----
inline std::uint16_t to_bf16(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    if ((x & 0x7fffffffU) > 0x7f800000U) return static_cast<std::uint16_t>((x >> 16) | 0x0040U);
    const std::uint32_t lsb = (x >> 16) & 1U;
    x += 0x7fffU + lsb;
    return static_cast<std::uint16_t>(x >> 16);
}
inline float from_bf16(std::uint16_t h) {
    std::uint32_t x = static_cast<std::uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &x, sizeof(f));
    return f;
}
inline std::vector<std::uint16_t> bits_of(const T& v) {
    std::vector<std::uint16_t> out(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) out[i] = to_bf16(v[i]);
    return out;
}
inline T from_bits(const std::vector<std::uint16_t>& bits) {
    T out(bits.size());
    for (std::size_t i = 0; i < bits.size(); ++i) out[i] = from_bf16(bits[i]);
    return out;
}
inline Tensor view(void* p, int a, int b, int c = 1, int dd = 1) { return Tensor(p, DType::BF16, {a, b, c, dd}); }

inline void cuda_ok(cudaError_t error, const char* what) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
    }
}

// #17 release-gate ledger: the device bytes the image modules' Bufs currently own. Buf is their
// ONLY device allocator, so every image-lane alloc/free passes through here; the live count must be
// 0 between jobs on the success AND the throw path (cudaMemGetInfo deltas are the diagnostic, this
// ledger is the app-owned account). image_pipeline.h exports the read/reset API.
inline std::atomic<std::uint64_t> g_image_device_live{0};
inline std::atomic<std::uint64_t> g_image_device_peak{0};

// Test seam for the OOM throw path. Free-bytes starvation cannot provoke it here: the Windows driver
// answers a cudaMalloc from sysmem instead of refusing (a 117 MiB vision tower completed twice on a
// 58 MiB "budget"). Count the lane's allocations instead and fail the (limit+1)-th one as if the
// device were full; 0 = off, and production never sets it.
inline std::atomic<std::uint64_t> g_image_device_alloc_calls{0};
inline std::atomic<std::uint64_t> g_image_device_alloc_fail_after{0};

// The stream of the image region executing now (its Bufs' consumers enqueue on it), or null for a
// legacy region (the text tower on the default stream). Alloc inside a region goes to the
// stream-ordered pool on this stream so a retired buffer's bytes are REUSABLE by the lane's next
// alloc: a plain cudaMalloc lane with cudaFreeAsync retires strands the retired bytes in the pool
// (the driver counts them used, legacy allocs cannot take them) -- that OOMed the 2048x2048 decode
// at 6.5 GiB of ledger live against a full card. RAII so a nested call cannot leak a foreign stream.
inline std::atomic<cudaStream_t> g_image_stream{nullptr};

// The lane's BORROW of two things that are not its own: the calling thread's current device, and one
// device-global pool setting.
//
// The stream handed to the interlude was created with the calling thread bound to the ENGINE's device
// (Program::run_image_interlude), because a cudaStream_t takes the current device of the thread that
// creates it and the engine, not the serving worker, owns that choice. The Bufs above then allocate
// with cudaMallocAsync, which the CUDA runtime documents as allocating "from the memory pool associated
// with the stream's device" -- so the pool this region allocates from, and retires into, is THAT
// device's default pool. Lowering its release threshold for the region is what lets the arena and the
// LLM's restore (both plain cudaMalloc) take back the bytes the pool would otherwise keep; the
// threshold itself is somebody else's setting on a shared card, so the value found on entry is written
// back when the region ends, and the thread's current device goes back the way the card goes back.
//
// A null stream is a LEGACY region (the text and vision towers run on the default stream): no device is
// claimed and no pool is touched, exactly as before -- and no CUDA call of this class is made at all, so
// a sticky error that belongs to somebody else survives the region and their next CUDA_CHECK still sees
// it. Only an error this scope produced itself is ever consumed.
struct ImageStreamScope {
    explicit ImageStreamScope(cudaStream_t s) : prev_(g_image_stream.exchange(s)), stream_(s) {
        if (stream_ == nullptr) { return; }
        if (!try_enter()) {
            std::string reason = failure_;
            // Hands the stream slot, the thread and the pool back before refusing; a refusal there is
            // part of this same refusal, not a dropped one.
            if (const std::string handed_back = close(); !handed_back.empty()) { reason += "; " + handed_back; }
            throw std::runtime_error("image lane: " + reason);
        }
    }
    // noexcept(false) on purpose: a destruction that is already unwinding stays silent (a second
    // exception would terminate the process), while the NORMAL path reports a failed restoration,
    // because global state left borrowed is what makes the next allocator's starvation unexplainable.
    // Program::run_image_interlude owns that report: it catches everything the job raises, unwinds the
    // yield and turns it into the interlude error the server logs. An unwinding destruction cannot
    // speak, so the text is kept in last_report() instead of dropped: global state the lane failed to
    // hand back must stay readable after the stack that discovered it is gone.
    ~ImageStreamScope() noexcept(false) {
        // The caller's own RAII (the job's Bufs) is destroyed before this scope, so the lane's retired
        // bytes are still released to the driver while the threshold is 0.
        const std::string report = close();
        if (report.empty() || std::uncaught_exceptions() > 0) { return; }
        throw std::runtime_error("image lane: " + report);
    }
    ImageStreamScope(const ImageStreamScope&)            = delete;
    ImageStreamScope& operator=(const ImageStreamScope&) = delete;

    // Ends the region. Returns "" when everything the lane borrowed came back as it was, and the
    // failure text otherwise; the destructor decides whether that text becomes an error, since it is
    // the one that must not throw while unwinding. EVERY failure is in that text -- appending rather
    // than keeping only the first -- because both the pool and the thread are left borrowed when either
    // refuses. Idempotent.
    [[nodiscard]] std::string close() {
        if (closed_) { return last_report_; }
        std::string report;
        if (threshold_borrowed_) {
            if (const cudaError_t e =
                    cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &saved_threshold_);
                e != cudaSuccess) {
                if (!report.empty()) { report += "; "; }
                report += std::string("cudaMemPoolSetAttribute (restore the release threshold): ") +
                          cudaGetErrorString(e);
                self_produced_ = true;
            }
            threshold_borrowed_ = false;
        }
        if (thread_bound_) {
            if (const cudaError_t e = cudaSetDevice(thread_device_); e != cudaSuccess) {
                if (!report.empty()) { report += "; "; }
                report += "cudaSetDevice (restore the calling thread's device to " +
                          std::to_string(thread_device_) + "): " + cudaGetErrorString(e);
                self_produced_ = true;
            }
            thread_bound_ = false;
        }
        if (!stream_returned_) {
            g_image_stream.store(prev_);
            stream_returned_ = true;
        }
        // Only an error this scope produced is consumed, and it is already in the text returned; leaving
        // one sticky would be charged to the caller's next unrelated call. On the legacy (null-stream)
        // path and on a clean hand-back no CUDA call of ours failed, so nothing is consumed here and the
        // tree's CUDA_CHECK(cudaGetLastError()) idiom still sees the error its own call raised.
        if (self_produced_) { (void)cudaGetLastError(); }
        closed_      = true;
        last_report_ = report;
        return report;
    }

    // The stream the region runs on and the device it belongs to -- the device every pool and memory
    // query of the region must name explicitly instead of assuming one.
    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }
    [[nodiscard]] int device() const noexcept { return device_; }

    // The text of the failed hand-back, if any -- the record that outlives an unwinding destruction, for
    // the caller's own error handling or telemetry to surface. "" means everything borrowed came back.
    [[nodiscard]] const std::string& last_report() const noexcept { return last_report_; }

private:
    [[nodiscard]] bool refuse(std::string what, cudaError_t error) {
        failure_      = what + ": " + cudaGetErrorString(error);
        self_produced_ = true; // its sticky flag is ours to consume, and only ours
        return false;
    }
    // Takes the thread and the pool for the region. On the first refusal everything acquired so far is
    // left for close() to hand back, and failure_ holds the reason.
    [[nodiscard]] bool try_enter() {
        if (const cudaError_t e = cudaStreamGetDevice(stream_, &device_); e != cudaSuccess) {
            return refuse("cudaStreamGetDevice", e);
        }
        if (const cudaError_t e = cudaGetDevice(&thread_device_); e != cudaSuccess) {
            return refuse("cudaGetDevice", e);
        }
        if (const cudaError_t e = cudaSetDevice(device_); e != cudaSuccess) {
            return refuse("cudaSetDevice (bind the region to device " + std::to_string(device_) + ")", e);
        }
        thread_bound_ = true;
        if (const cudaError_t e = cudaDeviceGetDefaultMemPool(&pool_, device_); e != cudaSuccess) {
            return refuse("cudaDeviceGetDefaultMemPool (device " + std::to_string(device_) + ")", e);
        }
        if (pool_ == nullptr) {
            failure_ = "cudaDeviceGetDefaultMemPool returned no pool for device " + std::to_string(device_);
            return false;
        }
        if (const cudaError_t e =
                cudaMemPoolGetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &saved_threshold_);
            e != cudaSuccess) {
            return refuse("cudaMemPoolGetAttribute (read the release threshold)", e);
        }
        threshold_borrowed_ = true;
        // Release retired buffers to the driver once their stream passes them: the arena and the LLM's
        // restore allocate with plain cudaMalloc and cannot take bytes the pool keeps.
        std::uint64_t release_everything = 0;
        if (const cudaError_t e =
                cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &release_everything);
            e != cudaSuccess) {
            return refuse("cudaMemPoolSetAttribute (lower the release threshold)", e);
        }
        return true;
    }

    cudaStream_t  prev_;
    cudaStream_t  stream_          = nullptr;
    cudaMemPool_t pool_            = nullptr;
    int           device_          = -1;
    int           thread_device_   = -1;
    std::uint64_t saved_threshold_ = 0;
    std::string   failure_;
    std::string   last_report_;
    // Did a CUDA call of THIS scope fail? Only then is the sticky error the lane's own to consume.
    bool          self_produced_     = false;
    bool          thread_bound_      = false;
    bool          threshold_borrowed_ = false;
    bool          stream_returned_   = false;
    bool          closed_            = false;
};

// A device buffer the image job owns: freed (RAII) at scope exit -- always before the interlude
// restores the LLM's pools. Movable so a job can collect its scratch buffers in a vector.
struct Buf {
    void* d = nullptr;
    std::size_t bytes  = 0;
    cudaStream_t stream = nullptr; // the pool it was allocated from; null = legacy cudaMalloc
    void alloc(std::size_t b) {
        bytes  = b;
        stream = g_image_stream.load();
        const std::uint64_t call       = g_image_device_alloc_calls.fetch_add(1) + 1;
        const std::uint64_t fail_after = g_image_device_alloc_fail_after.load();
        const bool inject_oom          = fail_after != 0 && call > fail_after;
        const cudaError_t err =
            inject_oom  ? cudaErrorMemoryAllocation
            : (stream != nullptr) ? cudaMallocAsync(&d, b, stream) : cudaMalloc(&d, b);
        if (err != cudaSuccess) {
            // The bare OOM told nothing; the ledger + driver view say which size died against what.
            cudaGetLastError();
            std::size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { cudaGetLastError(); }
            const auto MiB = [](std::size_t x) { return x / (1024ULL * 1024ULL); };
            throw std::runtime_error(std::string(stream != nullptr ? "cudaMallocAsync" : "cudaMalloc") +
                                     " (image buffer): out of memory (request " + std::to_string(MiB(b)) +
                                     " MiB, image ledger live " +
                                     std::to_string(MiB(g_image_device_live.load())) + " MiB, peak " +
                                     std::to_string(MiB(g_image_device_peak.load())) +
                                     " MiB, driver free " + std::to_string(MiB(free_b)) + " of " +
                                     std::to_string(MiB(total_b)) + " MiB)");
        }
        const std::uint64_t live = g_image_device_live.fetch_add(b) + b;
        std::uint64_t peak       = g_image_device_peak.load();
        while (live > peak && !g_image_device_peak.compare_exchange_weak(peak, live)) {}
    }
    // Stream-ordered release: the memory returns to the device once the stream passes this point (no
    // device-wide cudaFree), and the ledger slot comes back now. The Buf owns nothing afterwards.
    void retire(cudaStream_t s) {
        if (d == nullptr) return;
        if (stream != nullptr) cuda_ok(cudaFreeAsync(d, s), "cudaFreeAsync (image buffer)");
        else                   cuda_ok(cudaFree(d), "cudaFree (image buffer)");
        d      = nullptr;
        stream = nullptr;
        g_image_device_live.fetch_sub(bytes);
        bytes = 0;
    }
    ~Buf() { release(); }
    Buf() = default;
    Buf(Buf&& o) noexcept : d(o.d), bytes(o.bytes), stream(o.stream) {
        o.d = nullptr; o.bytes = 0; o.stream = nullptr;
    }
    Buf& operator=(Buf&& o) noexcept {
        if (this != &o) {
            release();
            d = o.d; bytes = o.bytes; stream = o.stream;
            o.d = nullptr; o.bytes = 0; o.stream = nullptr;
        }
        return *this;
    }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;

private:
    void release() {
        if (d == nullptr) return;
        if (stream != nullptr) {
            if (cudaFreeAsync(d, stream) != cudaSuccess) cudaGetLastError();
        } else {
            cudaFree(d);
        }
        d      = nullptr;
        stream = nullptr;
        g_image_device_live.fetch_sub(bytes);
        bytes = 0;
    }
};

// ---- THE HANDOVER, at every site the ledger's peak can be handed to ----
//
// The admission books the job's LARGEST SINGLE ALLOCATION -- over the planes its stages write AND the weight
// objects it uploads, the two kinds of arm PeakClaimSite names -- before it lets the job start
// (models/qwen_image/image_device_need.h, ImageDeviceNeed::predicted_peak and PeakReservation), and the job
// takes those bytes at its drot site, in the first second, so a route the card cannot serve fails while the
// interlude can still put the LLM back. A reservation is a promise only while somebody OWNS the bytes and
// WRITES them: unclaimed, they are a hoard beside the work -- unbilled, unread, and invisible to every figure
// of the ledger, which is the defect the last two rounds of this term were spent on. So exactly one site may
// take them, the site the ledger's max came from, and it must take the BUFFER, not borrow a pointer into it.
//
// This is that one place. VaeGraph::alloc does it for a plane of the decode and the loop's own take does it
// for a joint plane (both in image_pipeline.cu, unchanged); claim_reservation_into does it for the four WEIGHT
// sites -- a resident top-level operand, a CopyLane block slot, an operand the decode graph uploads, and the
// binder's widest weight object -- where the "write" is this file's own upload, so the owner
// afterwards is the Buf that was just filled. The rule the whole mechanism hangs on:
//
//   THE BYTES ARE HANDED TO WHOEVER ACTUALLY OWNS THE ALLOCATION, so no buffer is left written by nobody.
//
// Which is also why these arms are the sites' OWN byte counts: every one of them is the figure this file
// handles for the object in question -- object_device_bytes for an upload, the copy plan's total for a slot,
// and, for the one arm with no Buf of its own (one block role), the plan's per-role stride dev_bytes[j],
// told to the machine by observe() at the streaming site and owned by the slot's alloc, from the same
// enumeration the billing walks. An arm no site matches, and whose bytes no site hands to the guard, is
// the dead-hoard regression the review named, and what test_every_peak_winner_has_a_site refuses on a row.
[[nodiscard]] inline bool claim_reservation_into(Buf& dest, PeakReservation& reservation,
                                                 std::size_t bytes, PeakClaimSite site) {
    // Told to the guard FIRST, claimed or not: a buffer above the reservation is the under-bill the deployed
    // 2048x2048 draw died of, and it is the same buffer whether or not it is the one that won the claim.
    reservation.observe(bytes);
    if (reservation.take(bytes, site) == nullptr) { return false; }
    if (reservation.owned == nullptr) {
        throw std::runtime_error(
            "image peak reservation: a site claimed the reservation but the job never named the buffer that "
            "holds it, so the bytes would be written by this site and freed by nobody: the job must call "
            "reserve() with the Buf it allocated at the reserved size (image_pipeline.cu, beside the rope "
            "table)");
    }
    Buf& reserved = *static_cast<Buf*>(reservation.owned);
    if (reserved.d != reservation.plane || reserved.bytes != reservation.bytes) {
        throw std::runtime_error(
            "image peak reservation: the buffer the job named as its reservation is " +
            std::to_string(reserved.bytes) + " bytes at " +
            std::to_string(reinterpret_cast<std::uintptr_t>(reserved.d)) +
            " while the claim machine says " + std::to_string(reservation.bytes) + " bytes at " +
            std::to_string(reinterpret_cast<std::uintptr_t>(reservation.plane)) +
            ": the pointer the reservation was taken at and the Buf that owns it have to be one allocation, "
            "or handing the bytes over would orphan one of them");
    }
    dest = std::move(reserved);   // ownership moves; the job's Buf is empty afterwards and frees nothing
    reservation.owned = nullptr;  // one claim, and the machine no longer points at bytes it does not own
    return true;
}

// One allocation with the reservation in front of it: served from the job's reserved bytes when this is the
// site the ledger priced (the caller's `dest` then OWNS them, and frees them the way any buffer of its kind is
// freed), allocated from the pool when it is not, and refused at the site when it is ABOVE them -- which is
// the ledger's arm having drifted under the buffer it prices, the direction that costs a served draw 17
// minutes and then an OOM. A null reservation is the ordinary case: a scope that was offered nothing (the
// reference encoder's graph, the ViT, the prompt tower) allocates exactly as it did before this existed.
inline void alloc_accounted(Buf& dest, std::size_t bytes, PeakReservation* reservation,
                            PeakClaimSite site) {
    if (reservation == nullptr) { dest.alloc(bytes); return; }
    if (!claim_reservation_into(dest, *reservation, bytes, site)) { dest.alloc(bytes); }
    reservation->require_accounted();
}

inline void h2d(void* dst, const void* src, std::size_t bytes) {
    cuda_ok(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice), "H2D (image weight)");
}

// The representation of one image weight object, flattened from the artifact geometry so the ONE
// place that fills the device Weight ABI (fill_uploaded_weight) and the one that sizes a device
// region (object_device_bytes) never drift apart. The synchronous upload and the bundle-B fas 2
// copy-stream upload both build from here, so the bytes on the device -- and therefore every kernel
// that reads them -- are identical across the two routes.
struct ObjectGeom {
    QType      format;
    QuantLayout layout;
    std::uint64_t bytes = 0;        // the stored object size
    std::uint64_t n     = 0;        // rows
    std::uint64_t k     = 0;        // cols
    std::uint64_t high_bytes  = 0;
    std::uint64_t code_bytes  = 0;
    std::uint64_t scale_bytes = 0;
    std::uint64_t scale_offset = 0;
};

inline ObjectGeom object_geom(const WeightGeometry& g) {
    ObjectGeom o;
    o.format        = g.format;
    o.layout        = g.layout;
    o.bytes         = g.bytes;
    o.high_bytes    = g.high_bytes;
    o.code_bytes    = g.code_bytes;
    o.scale_bytes   = g.scale_bytes;
    o.scale_offset  = g.scale_offset;
    o.n             = g.shape.empty() ? 0 : g.shape[0];
    o.k             = (o.n == 0 || g.elements % o.n != 0) ? 0 : g.elements / o.n;
    return o;
}

// Device bytes this object occupies after upload: a BF16 object is stored as-is; a RowScale FP8
// object is repacked to a compact [codes][scales] plane (the artifact may carry a gap the device
// drops). The async copy lays the nine block roles out with this stride.
inline std::size_t object_device_bytes(const ObjectGeom& g) {
    if (g.format == QType::BF16 && g.layout == QuantLayout::Contiguous) return g.bytes;
    if (g.format == QType::FP8_E4M3FN_ROW_BF16 && g.layout == QuantLayout::RowScale)
        return static_cast<std::size_t>(g.code_bytes + g.scale_bytes);
    throw std::runtime_error("image weight: unsupported object representation");
}

// Fill the Weight the qualified linear routes read: a contiguous BF16 object as a Contiguous
// Weight, a RowScale FP8 object as the single [codes][scales] plane. `dptr` addresses the object's
// device payload (already uploaded). Both upload routes call this, so the ABI has one definition.
inline void fill_uploaded_weight(Weight& w, const ObjectGeom& g, void* dptr) {
    if (g.n == 0 || g.k == 0) {
        throw std::runtime_error("image weight: geometry does not frame as [rows, cols]");
    }
    const std::uint64_t n = g.n, k = g.k;
    if (g.format == QType::BF16 && g.layout == QuantLayout::Contiguous) {
        w                = Weight{};
        w.payload        = dptr;
        w.payload_bytes  = g.bytes;
        w.qtype          = QType::BF16;
        w.shape[0]       = n;   w.shape[1]       = k;
        w.shape[2]       = 1;   w.shape[3]       = 1;
        w.padded_shape[0] = n;  w.padded_shape[1] = k;
        w.padded_shape[2] = 1;  w.padded_shape[3] = 1;
        w.ndim           = 2;
        w.qdata          = dptr;
        w.n              = n;   w.k              = k;
        w.layout         = QuantLayout::Contiguous;
        return;
    }
    if (g.format == QType::FP8_E4M3FN_ROW_BF16 && g.layout == QuantLayout::RowScale) {
        if (g.high_bytes != 0 || g.code_bytes != n * k || g.scale_bytes != n * 2 ||
            g.scale_offset < g.code_bytes) {
            throw std::runtime_error("image weight: FP8 object is not a plain [codes][scales] plane");
        }
        w                = Weight{};
        w.payload        = dptr;
        w.payload_bytes  = g.code_bytes + g.scale_bytes;
        w.qtype          = QType::FP8_E4M3FN_ROW_BF16;
        w.shape[0]       = n;   w.shape[1]       = k;
        w.shape[2]       = 1;   w.shape[3]       = 1;
        w.padded_shape[0] = n;  w.padded_shape[1] = k;
        w.padded_shape[2] = 1;  w.padded_shape[3] = 1;
        w.ndim           = 2;
        w.qdata          = dptr;
        w.qhigh          = nullptr;
        w.high_plane_bytes = 0;
        w.scales         = static_cast<std::uint8_t*>(dptr) + g.code_bytes;
        w.n              = n;   w.k              = k;
        w.group          = k;   w.group_size     = static_cast<std::uint32_t>(k);
        w.layout         = QuantLayout::RowScale;
        w.scale_dtype    = DType::BF16;
        w.scale_ne[0]    = n;   w.scale_ne[1]    = 1;
        w.scale_ne[2]    = 1;   w.scale_ne[3]    = 1;
        const std::int64_t ss = static_cast<std::int64_t>(n) * 2;
        w.scale_nb[0]    = 2;   w.scale_nb[1]    = ss;
        w.scale_nb[2]    = ss;  w.scale_nb[3]    = ss;
        return;
    }
    throw std::runtime_error("image weight: unsupported image weight representation");
}

// One streamed parameter uploaded to the device, wrapped the way the qualified linear routes read
// it. The bundle-B fas 2 streamed block weights do NOT use this (they land on the copy stream into a
// shared slot); it is the path for the resident top-level/VAE weights and any artifact-direct upload.
struct Uploaded {
    Buf buf;
    Weight w{};
};

inline std::vector<std::byte> read_object(const artifact::Reader& reader, const artifact::ParameterReference& ref) {
    if (ref.binding.parts.size() != 1) {
        throw std::runtime_error(ref.name + ": an image weight must bind exactly one whole object");
    }
    return reader.read_object(ref.binding.parts.front().object);
}

// Upload one streamed parameter from its already-read object bytes (a host cache) or straight from
// the artifact. The Weight it returns addresses the device copy.
//
// `reservation` / `site` are the peak handover for the job's OWN weight uploads
// (models/qwen_image/image_device_need.h, ResidentLedger's peak bounds and the arms beside resident_weights).
// They are optional, and the default -- no reservation -- is every scope that was never offered one: the
// reference encoder's graph, the ViT, the prompt tower, and the block-slot path (which does not come through
// here at all). Where a reservation IS offered, the Buf the upload fills may become the job's reserved
// allocation, which is what keeps the peak from being a hoard: the bytes the admission booked are the buffer
// this function writes, owned by the Uploaded that returns it, and billed once by resident_weights.
inline Uploaded upload_streamed(const artifact::Reader& reader, const artifact::ParameterReference& ref,
                                const std::vector<std::byte>* object_bytes,
                                PeakReservation* reservation = nullptr,
                                PeakClaimSite site = PeakClaimSite::kNone) {
    if (ref.binding.parts.size() != 1) {
        throw std::runtime_error(ref.name + ": an image weight must bind exactly one whole object");
    }
    const ObjectGeom g = object_geom(reader.geometry(ref.binding.parts.front().object));
    std::vector<std::byte> owned;
    const std::vector<std::byte>* obj = object_bytes;
    if (obj == nullptr) {
        owned   = reader.read_object(ref.binding.parts.front().object);
        obj     = &owned;
    }
    if (obj->size() != g.bytes) {
        throw std::runtime_error(ref.name + ": object size differs from its geometry");
    }

    Uploaded u;
    if ((g.format == QType::BF16 && g.layout == QuantLayout::Contiguous) ||
        (g.format == QType::FP8_E4M3FN_ROW_BF16 && g.layout == QuantLayout::RowScale)) {
        const std::size_t total = object_device_bytes(g);
        // THE SITE, in the ledger's words: `total` is the byte count the peak's weight arm prices, from the
        // same object geometry the resident term bills (image_weights.cpp's resident_object_device_bytes), so
        // a match here is the equality that makes the admission's reservation become this buffer rather than
        // sit beside it. Observed either way, so the guard sees the allocation the lane really asked for.
        alloc_accounted(u.buf, total, reservation, site);
        if (g.format == QType::BF16) {
            h2d(u.buf.d, obj->data(), static_cast<std::size_t>(g.bytes));
        } else {
            h2d(u.buf.d, obj->data(), static_cast<std::size_t>(g.code_bytes));
            h2d(static_cast<std::uint8_t*>(u.buf.d) + g.code_bytes, obj->data() + g.scale_offset,
                static_cast<std::size_t>(g.scale_bytes));
        }
        fill_uploaded_weight(u.w, g, u.buf.d);
        return u;
    }
    throw std::runtime_error(ref.name + ": unsupported image weight representation");
}

inline Uploaded upload_ref(const artifact::Reader& reader, const artifact::ParameterReference& ref) {
    return upload_streamed(reader, ref, nullptr);
}

// The same upload, offered the job's committed peak: the overload the resident top-level operands and the
// decode graph's per-name operands go through (image_pipeline.cu, beside the loop and in VaeGraph::d3 / dl).
// Passing a null reservation is the ordinary scope that was never offered one -- the reference encoder's
// graph, the ViT, the prompt tower -- and behaves exactly as the overload above.
inline Uploaded upload_ref(const artifact::Reader& reader, const artifact::ParameterReference& ref,
                           PeakReservation* reservation, PeakClaimSite site) {
    return upload_streamed(reader, ref, nullptr, reservation, site);
}

// ---- bundle B fas 2: pinned host cache + copy-stream block upload ----

// The DiT block host cache is pinned so the copy stream's H2D is genuinely asynchronous (a pageable
// source forces a driver-side bounce that cannot overlap compute). cudaHostAllocWriteCombined is the
// measured variant: good for pure H2D, slow for CPU reads, so it is opt-in (INFERNIX_IMAGE_HOST_CACHE_WC)
// and kept only if the measurement says it wins.
inline std::uint32_t host_cache_alloc_flags() {
    const char* wc = std::getenv("INFERNIX_IMAGE_HOST_CACHE_WC");
    return (wc != nullptr && wc[0] != '\0' && wc[0] != '0') ? cudaHostAllocWriteCombined
                                                            : cudaHostAllocDefault;
}

// How many block-cache objects this job could NOT page-lock. A serving process that already
// page-locked most of RAM for its expert tier leaves too little for the cache, and that is the normal
// configuration rather than a shortage: the copy stream then stages through the driver (correct, just
// not overlapped), so the job says so in its timing line instead of failing the picture.
[[nodiscard]] inline std::atomic<std::size_t>& unpinned_cache_objects() {
    static std::atomic<std::size_t> count{0};
    return count;
}

// What the block host cache BECAME, for one job. Three quantities, deliberately not one number:
// pinned = page-locked, so the copy stream's H2D is genuinely asynchronous and overlaps the DiT
// math; pageable = plain memory, where the driver bounces the copy and the transfer cannot overlap;
// required = what the lane asked for, read from the artifact by host_block_cache_bytes, so a
// shortfall is a number in the log and not a picture that took 205 seconds to draw. `failed_bytes`
// counts the objects where neither route got memory: a job that cannot allocate at all is a
// different answer from a job that runs slowly, and the two must never collapse into one counter.
//
// This is the account the host-pin lease is measured against: the lane's cache is page-locked in
// room the chat model's expert tier lends for the duration of the interlude, and the job's own
// report is what proves the loan arrived (pinned == required, pageable == 0).
struct HostCacheAccounting {
    std::uint64_t required_bytes   = 0;
    std::uint64_t pinned_bytes     = 0;
    std::uint64_t pageable_bytes   = 0;
    std::uint64_t failed_bytes     = 0;
    std::size_t   objects          = 0;
    std::size_t   pinned_objects   = 0;
    std::size_t   pageable_objects = 0;
    // The condition the performance claim rests on: every byte the lane asked for, page-locked,
    // with nothing fallen back and nothing failed. A 90 % pinned cache is NOT complete(): the
    // pageable objects are the copy stream's stall, one per block per step.
    [[nodiscard]] bool complete() const noexcept {
        return pageable_objects == 0 && failed_bytes == 0 && pinned_bytes >= required_bytes;
    }
};

// Per job, one process-wide account, reset beside unpinned_cache_objects() when a job begins: the
// numbers describe the picture that ran, the same lifetime as the unpinned count it reports with.
inline HostCacheAccounting& host_cache_accounting() {
    static HostCacheAccounting account;
    return account;
}
inline void reset_host_cache_accounting() noexcept { host_cache_accounting() = HostCacheAccounting{}; }
inline void set_host_cache_required(std::uint64_t bytes) noexcept {
    host_cache_accounting().required_bytes = bytes;
}
inline void record_host_cache_pinned(std::size_t b) {
    HostCacheAccounting& s = host_cache_accounting();
    ++s.objects;
    ++s.pinned_objects;
    s.pinned_bytes += b;
}
inline void record_host_cache_pageable(std::size_t b) {
    HostCacheAccounting& s = host_cache_accounting();
    ++s.objects;
    ++s.pageable_objects;
    s.pageable_bytes += b;
}
inline void record_host_cache_failed(std::size_t b) {
    HostCacheAccounting& s = host_cache_accounting();
    ++s.objects;
    s.failed_bytes += b;
}

struct PinnedBytes {
    std::byte*  h      = nullptr;
    std::size_t n      = 0;
    bool        pinned = false;

    void alloc(std::size_t b) {
        release();
        n = b;
        if (b == 0) return;
        if (cudaHostAlloc(reinterpret_cast<void**>(&h), b, host_cache_alloc_flags()) == cudaSuccess) {
            pinned = true;
            record_host_cache_pinned(b);
            return;
        }
        // The refusal is handled here, but a failed runtime call also SETS the thread's last-error
        // flag, and the next cudaGetLastError() anywhere (an unrelated op's check) would report this
        // out-of-memory and abort the process for a condition that was already recovered. Consume it.
        (void)cudaGetLastError();
        h = static_cast<std::byte*>(::operator new[](b, std::nothrow));
        if (h == nullptr) {
            record_host_cache_failed(b);
            throw std::runtime_error("image block host cache: neither pinned nor plain memory is available");
        }
        ++unpinned_cache_objects();
        record_host_cache_pageable(b);
    }

    // The same bookkeeping with the pin result and the plain allocation's success given by the
    // caller, so the account is qualified with no CUDA context, no artifact and no card: the suite
    // runs beside the live server. No bytes are allocated here, only the lane's own report is
    // written, and a plain_ok=false call records a failure the way alloc's throw path does (it
    // returns, because the test owns the outcome; the production path throws).
    void alloc_for_test(std::size_t b, bool pin_ok, bool plain_ok = true) {
        release();
        n = b;
        if (b == 0) return;
        if (pin_ok) {
            pinned = true;
            record_host_cache_pinned(b);
            return;
        }
        if (!plain_ok) {
            record_host_cache_failed(b);
            return;
        }
        h = static_cast<std::byte*>(::operator new[](b, std::nothrow));
        if (h == nullptr) {
            record_host_cache_failed(b);
            return;
        }
        ++unpinned_cache_objects();
        record_host_cache_pageable(b);
    }
    void release() {
        if (h == nullptr) return;
        if (pinned) { cudaFreeHost(h); } else { ::operator delete[](h, std::nothrow); }
        h      = nullptr;
        pinned = false;
    }
    ~PinnedBytes() { release(); }
    PinnedBytes() = default;
    PinnedBytes(const PinnedBytes&) = delete;
    PinnedBytes& operator=(const PinnedBytes&) = delete;
    PinnedBytes(PinnedBytes&& o) noexcept : h(o.h), n(o.n), pinned(o.pinned) {
        o.h = nullptr; o.n = 0; o.pinned = false;
    }
    PinnedBytes& operator=(PinnedBytes&& o) noexcept {
        if (this != &o) {
            release();
            h = o.h; n = o.n; pinned = o.pinned;
            o.h = nullptr; o.n = 0; o.pinned = false;
        }
        return *this;
    }
};

// Read one object straight into a pinned host buffer (the block cache read, once per job).
inline PinnedBytes read_object_pinned(const artifact::Reader& reader,
                                      const artifact::ParameterReference& ref) {
    std::vector<std::byte> v = read_object(reader, ref);
    PinnedBytes p;
    p.alloc(v.size());
    if (!v.empty()) { std::memcpy(p.h, v.data(), v.size()); }
    return p;
}

// The nine DiT block roles in upload order, with their (uniform) geometry and slot offsets precomputed
// once per job from block 0 -- every block has the same shapes, so the same layout applies. The async
// copy uses these to lay the block out in a device slot and hand back the nine Weight operands.
struct BlockCopyPlan {
    std::array<artifact::ParameterReference, 9> refs;
    std::array<ObjectGeom, 9>                   geom;
    std::array<std::size_t, 9>                  offset;
    std::array<std::size_t, 9>                  dev_bytes;
    std::size_t                                 total = 0;
};

// Build the plan from one block's nine references (geometry is the same for every block).
inline BlockCopyPlan make_block_copy_plan(const artifact::Reader& reader,
                                          const artifact::ParameterReference refs[9]) {
    BlockCopyPlan plan;
    std::size_t off = 0;
    for (int j = 0; j < 9; ++j) {
        plan.refs[j] = refs[j];
        plan.geom[j] = object_geom(reader.geometry(refs[j].binding.parts.front().object));
        plan.offset[j]     = off;
        plan.dev_bytes[j]  = object_device_bytes(plan.geom[j]);
        off += plan.dev_bytes[j];
    }
    plan.total = off;
    return plan;
}

// The WIDEST SINGLE ROLE of that layout: the plan's own per-object device bytes, read off the array the copies
// are laid out with. It is the figure the peak's block-object arm names (image_device_need.h,
// PeakClaimSite::kBlockObject, priced from DiTWeights::max_block_object_bytes and cross-checked against the
// bound references by compute_resident_ledger), and it is stated HERE because the lane's site works in this
// array: upload_block_async copies role j into [offset[j], offset[j] + dev_bytes[j]) of a slot, so the number
// the site hands the guard is this one and not a re-derivation of a role's shape from the dims -- the pair that
// drifts is a figure derived twice. The bytes are OBSERVED at the site (PeakReservation::observe, in
// image_pipeline.cu beside lane.start), never claimed: the allocation that owns a role's range is the slot,
// and the slot's claim is the kBlockSlot handover above. An observation is what makes the guard at the site
// bound the widest weight object the job writes, which is the half of the review's Important 2 that arming the
// peak alone would not have reached.
[[nodiscard]] inline std::size_t max_block_role_device_bytes(const BlockCopyPlan& plan) {
    std::size_t widest = 0;
    for (int j = 0; j < 9; ++j) {
        if (plan.dev_bytes[j] > widest) { widest = plan.dev_bytes[j]; }
    }
    return widest;
}

// WHICH OF THE TWO WEIGHT ARMS WON the peak decides the site a resident weight upload hands the reservation
// to, and the answer is read off the reservation's OWN size, never re-derived from a shape: take() matches a
// claim on equality (image_device_need.h, PeakReservation::take), so naming a site is only honest at the site
// whose bytes ARE the peak. A site named for a buffer of another size would publish a claim for bytes it does
// not own, and the cert reads that label as the handover.
//
//   * the widest single top-level operand wins (the closed form dit_top_level_max_object_bytes, the nine
//     shapes bind_dit has already refused any artifact that stores otherwise): kResidentWeight, the site that
//     has always handed these uploads, is named;
//   * the binder's own high-water mark wins (DiTWeights::max_object_bytes, the widest object the artifact
//     stores anywhere in the resident set): kWeightObject is named, the arm this ledger item added;
//   * the two are equal -- they are on the shipped artifact, where the modulation's 134,217,728 bytes is both
//     figures -- the OLDER arm is named, because that is the order take() reads the arm list in and a claim is
//     served by the first arm of the size it matched: the label says what the price said.
//
// A reservation of some other size (the loop's plane, a decode plane) names kResidentWeight, the site these
// uploads have always used; nothing is claimed at that size, so the label is not read and the observation is
// what the guard is owed. txt_in_norm, the ninth of the group, stays a plain upload beside the shared
// constants: at context_in BF16 it is 8,192 bytes, dominated by every arm of the peak, so a claim there could
// never land (image_device_util.h, alloc_accounted).
[[nodiscard]] inline PeakClaimSite resident_weight_claim_site(
    std::size_t reserved, std::uint64_t binder_max_object,
    std::uint64_t widest_top_level_operand) noexcept {
    return reserved == static_cast<std::size_t>(binder_max_object) &&
           reserved != static_cast<std::size_t>(widest_top_level_operand)
        ? PeakClaimSite::kWeightObject
        : PeakClaimSite::kResidentWeight;
}

// Issue one block's nine objects into [slot_base, slot_base + plan.total) as asynchronous H2D on the
// copy stream, from the caller's pinned host cache rows, and fill w[9] to address the device copies.
// `host[j]` points at the stored object bytes for role j (its size is checked against the geometry).
inline void upload_block_async(cudaStream_t s, void* slot_base, const BlockCopyPlan& plan,
                               const std::byte* const host[9], Weight w[9]) {
    auto* base = static_cast<std::uint8_t*>(slot_base);
    for (int j = 0; j < 9; ++j) {
        const ObjectGeom&  g   = plan.geom[j];
        const std::byte*   src = host[j];
        std::uint8_t*      dst = base + plan.offset[j];
        if (g.format == QType::BF16 && g.layout == QuantLayout::Contiguous) {
            cuda_ok(cudaMemcpyAsync(dst, src, g.bytes, cudaMemcpyHostToDevice, s),
                    "H2D async (image block BF16)");
        } else if (g.format == QType::FP8_E4M3FN_ROW_BF16 && g.layout == QuantLayout::RowScale) {
            cuda_ok(cudaMemcpyAsync(dst, src, g.code_bytes, cudaMemcpyHostToDevice, s),
                    "H2D async (image block FP8 codes)");
            cuda_ok(cudaMemcpyAsync(dst + g.code_bytes, src + g.scale_offset, g.scale_bytes,
                                    cudaMemcpyHostToDevice, s),
                    "H2D async (image block FP8 scales)");
        } else {
            throw std::runtime_error("image block: unsupported weight representation");
        }
        fill_uploaded_weight(w[j], g, dst);
    }
}

} // namespace infernix::models::qwen_image

#include "models/qwen_image/image_pipeline.h"

#include "artifact/reader.h"
#include "core/tensor.h"
#include "core/vram_budget.h"
#include "core/weight.h"
#include "core/weight_view.h"
#include "infernix/ops/add_bias.h"
#include "infernix/ops/dit_adaln.h"
#include "infernix/ops/gelu.h"
#include "infernix/ops/layer_norm.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/silu_mul.h"
#include "infernix/ops/vae_decoder.h"
#include "models/qwen_image/dit_block.h"
#include "models/qwen_image/image_device_need.h"
#include "models/qwen_image/image_device_util.h"
#include "models/qwen_image/joint_layout.h"
#include "models/qwen_image/rope.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix::models::qwen_image {

namespace {

using infernix::DType;
using infernix::Tensor;
using infernix::Weight;
namespace artifact = infernix::artifact;
namespace ops      = infernix::ops;

constexpr double kTimeFactor = 1000.0; // the qualified timestep convention (t / 1000 -> embedder)

// Device transpose: in [rows,cols] row-major -> out [cols,rows] row-major. Bridges the channel-major
// [C,P] layout of the VAE conv/attn ops and the token-major [P,C] layout that ops::linear reads.
__global__ void transpose_u16_kernel(const std::uint16_t* __restrict__ in, std::uint16_t* __restrict__ out,
                                     int rows, int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    const int r = i / cols, c = i % cols;
    out[c * rows + r] = in[r * cols + c];
}

// M6 edit route: the joint hidden is SCATTERED, not concatenated. The reference's image tokens land on
// the expanded <|image_pad|> slots INSIDE the text sequence (transformer_qwenimage21.py:860-865,
// joint_hidden_states[:, image_pad_mask] = hidden_states), so position s takes either the next packed
// img_in row (scatter_row[s] >= 0) or the next txt_in row (text_index[s]) -- the two source rows are
// whole D-vectors, so one block copies one position and a row is never split across blocks. Every one
// of the expanded positions is written, which is what lets the assembly skip a pre-zeroing pass: an
// unwritten row reaching the block chain would be uninitialised device memory.
__global__ __launch_bounds__(256) void joint_scatter_u16_kernel(
    const std::uint16_t* __restrict__ img, const std::uint16_t* __restrict__ txt,
    const int* __restrict__ scatter_row, const int* __restrict__ text_index,
    std::uint16_t* __restrict__ joint, int dim) {
    const int s = blockIdx.x;
    const int row = scatter_row[s];
    const std::uint16_t* __restrict__ src =
        row >= 0 ? img + static_cast<std::size_t>(row) * dim
                 : txt + static_cast<std::size_t>(text_index[s]) * dim;
    std::uint16_t* __restrict__ dst = joint + static_cast<std::size_t>(s) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) dst[d] = src[d];
}


// The [text_prefix, HxW-grid] rope table is the host module's; this job's tables come from it.
std::vector<float> temporal_timesteps(const std::vector<float>& t, std::size_t dim, double time_factor) {
    // The qualified temporal-timestep formula: sinusoidal of (time_factor * t), cos in the first
    // half and sin in the second, one row per batch entry ([dim, batch] token-major after upload).
    const std::size_t half = dim / 2;
    std::vector<double> freqs(half);
    for (std::size_t j = 0; j < half; ++j) {
        freqs[j] = std::exp(-std::log(10000.0) * static_cast<double>(j) / static_cast<double>(half));
    }
    std::vector<float> out(t.size() * dim);
    for (std::size_t b = 0; b < t.size(); ++b) {
        const double tt = time_factor * static_cast<double>(t[b]);
        for (std::size_t j = 0; j < half; ++j) {
            const double a = tt * freqs[j];
            out[b * dim + j]         = static_cast<float>(std::cos(a));
            out[b * dim + half + j]  = static_cast<float>(std::sin(a));
        }
    }
    return out;
}

// One DiT block's nine roles as raw artifact object bytes, cached in PINNED host RAM for the whole
// job (the copy stream's H2D comes from here; the artifact is read once per object per job). Pinned
// so the async copy is genuinely asynchronous (pageable source forces a driver-side bounce that
// cannot overlap compute). The flags are chosen by host_cache_alloc_flags() (WC measured, default
// cached).
struct BlockBytes {
    PinnedBytes q, k, v, out, gate, up, down, query_norm, key_norm;
};

// The bundle-B fas 2 copy lane: a non-blocking copy stream, two device block slots, and the events
// that order the prefetch copies against the block compute enqueued on the job's (blocking) image
// stream. A non-blocking stream does NOT implicitly serialize with a blocking stream the way the
// legacy default stream does, which is what lets block i+1's H2D run while block i computes. The
// lane is function-scope and dies at the return (:1482), after the VAE decode, so the slots, the eight top-level
// operands, per-block scratch and per-step Bufs live beside the whole VaeGraph: dit_activations, resident_weights.
struct CopyLane {
    // The prefetch double-buffers exactly two slots (the [2] arrays and the i%2 parity below). This is
    // the resident-block count the need model reserves for; if it ever changes, update the parity AND
    // kImageResidentBlocks together -- the static_assert makes a silent drift between them a build error.
    static_assert(kImageResidentBlocks == 2,
                  "CopyLane double-buffers exactly two slots; keep kImageResidentBlocks at 2 or rework the parity.");
    cudaStream_t stream = nullptr;
    cudaEvent_t  copy_done[2] = {nullptr, nullptr}; // block l's nine objects landed in slot l%2
    cudaEvent_t  freed[2]     = {nullptr, nullptr}; // block l's compute finished reading slot l%2
    cudaEvent_t  slot_ready   = nullptr;            // the two slots exist (ordered vs the compute lane)
    cudaEvent_t  cp0s = nullptr, cp0e = nullptr;    // timing sample of one block's transfer
    Buf          slot[2];
    void*        slot_p[2] = {nullptr, nullptr};
    bool         active = false;

    CopyLane() = default;

    // THE SLOTS ARE ONE OF THE PEAK'S SITES (whole-branch review, Important 2). Each slot is ONE Buf of the
    // whole streamed block plan -- a single allocation of block_slot_bytes, the widest single buffer of the job
    // on the shipped shape -- so the reservation the admission booked is offered here and handed to the slot
    // that matches it, through image_device_util.h's alloc_accounted: the bytes the job paid for up front
    // become the lane's own slot, billed once by resident_weights, and the lane refuses at the site
    // (require_accounted, called after every slot) when a plan is wider than the reservation it was admitted
    // on. A null reservation is a lane brought up outside an admitted job, and allocates exactly as before.
    void start(cudaStream_t compute, std::size_t slot_bytes, PeakReservation* reservation = nullptr) {
        cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "image copy stream");
        for (int i = 0; i < 2; ++i) {
            cuda_ok(cudaEventCreateWithFlags(&copy_done[i], cudaEventDisableTiming), "image copy event");
            cuda_ok(cudaEventCreateWithFlags(&freed[i], cudaEventDisableTiming), "image free event");
        }
        cuda_ok(cudaEventCreateWithFlags(&slot_ready, cudaEventDisableTiming), "image slot event");
        cuda_ok(cudaEventCreate(&cp0s), "image timing event"); // default timing flag
        cuda_ok(cudaEventCreate(&cp0e), "image timing event");
        for (int i = 0; i < 2; ++i) {
            alloc_accounted(slot[i], slot_bytes, reservation, PeakClaimSite::kBlockSlot); // stream-ordered on the compute lane's pool (g_image_stream)
            slot_p[i] = slot[i].d;
        }
        cuda_ok(cudaEventRecord(slot_ready, compute), "image slot ready record");
        cuda_ok(cudaStreamWaitEvent(stream, slot_ready, 0), "image slot ready wait");
        active = true;
    }
    ~CopyLane() {
        if (active) { (void)cudaStreamSynchronize(stream); }
        if (stream != nullptr) { cudaStreamDestroy(stream); }
        for (int i = 0; i < 2; ++i) {
            if (copy_done[i] != nullptr) { cudaEventDestroy(copy_done[i]); }
            if (freed[i] != nullptr)     { cudaEventDestroy(freed[i]); }
        }
        if (slot_ready != nullptr) { cudaEventDestroy(slot_ready); }
        if (cp0s != nullptr) { cudaEventDestroy(cp0s); }
        if (cp0e != nullptr) { cudaEventDestroy(cp0e); }
        // Buf slot[0]/slot[1] free their device bytes via RAII after this body.
    }
    CopyLane(const CopyLane&) = delete;
    CopyLane& operator=(const CopyLane&) = delete;
};

// One VAE weight set's execution context, shared by the job's decode and the reference-image encode
// (#75): both chains are the same qualified primitives over different weight prefixes. Weights
// upload on first use and live in `va` until the graph ends; scratch is released BUFFER AT A TIME
// (retire) the moment its last consumer is enqueued, not at scope exit: holding every plane to the
// end summed ALL intermediates (~60+ GiB at 2048x2048) instead of the few planes a stage keeps live.
struct VaeGraph {
    artifact::Reader& reader;
    const VaeWeights& vae;
    cudaStream_t stream;
    std::map<std::string, Uploaded> va;
    std::vector<Buf> scratch;

    // THE COMMITTED RESERVATION, handed to the stage that writes it (Task 3). run_image_job takes the bytes
    // the admission priced at its drot site, before the first DiT step, into a PeakReservation (the claim
    // machine, in models/qwen_image/image_device_need.h beside the arm list that prices the figure), and
    // binds it here: the first plane of EXACTLY that size the graph allocates is handed the reserved bytes, so
    // the job's largest single allocation is a plane of the decode -- xup, sc or tfin of the stage whose single
    // plane wins the ledger's max (dup_up, image_pipeline.cu:399, :403, :407) -- and not a buffer beside the
    // work. The stage writes it and reads it like any other plane of its stage; the bytes are billed once, by
    // the ledger's vae term, which prices that stage's planes.
    //
    // The graph OWNS the bytes the moment it claims them: `reservation` is moved into `scratch` as a real Buf,
    // so the plane the stage wrote is retired (stream-ordered cudaFreeAsync) when its last consumer is enqueued,
    // exactly like every other plane of the stage. Holding them for the whole draw instead -- which is what
    // borrowing them did -- put the reservation beside the two siblings of the same stage (xup, sc and tfin are
    // all Cout*HH*WW*2 at :384, :388, :392, and the first of them to be allocated is the one that claims), so
    // the stage ran one plane over what vae_peak bills, on every canvas. The certified run measured that as
    // +288*W*H*2 on every row (2304 MiB at 2048, 144 MiB at 512), which is what the three rows where the
    // measured peak exceeded the predicted need came from. If no site ever claims them the caller's scope frees
    // them, which is the unclaimed case the contract allows.
    PeakReservation* peak          = nullptr;
    Buf*             reservation   = nullptr;  // the caller's buffer, moved into `scratch` on the claim

    // `res` and `buf` must outlive every kernel this graph enqueues: `buf` is moved out of on the claim, so the
    // caller keeps it only until the site that wins the reservation takes it.
    void offer_peak_reservation(PeakReservation& res, Buf& buf) { peak = &res; reservation = &buf; }

    // Called once, after the decode's last plane exists: the reservation is accounted for at the site, which
    // is the machine's own refusal (PeakReservation::require_accounted, in
    // models/qwen_image/image_device_need.h: the under-bill direction, and why an UNCLAIMED reservation with
    // nothing above it is not a failure). The claim is shared with the DiT loop's widest plane (the b_proj
    // site, image_pipeline.cu, beside the other per-block scratch): the ledger's max is ONE buffer, so the
    // site that asks for exactly those bytes takes them and the other allocates its own.
    void require_peak_reservation_accounted() const {
        if (peak != nullptr) { peak->require_accounted(); }
    }

    void* alloc(std::size_t bytes) {
        if (peak != nullptr) {
            peak->observe(bytes);
            if (void* p = peak->take(bytes, PeakClaimSite::kDecodePlane)) {
                // The reservation, written by the stage that needed it. The graph takes OWNERSHIP of the
                // caller's buffer here, so retire() frees it when its last consumer is enqueued: the live set of
                // the certified run is the set of planes the stage actually keeps, not that set plus the
                // reservation. Nothing else ever holds these bytes after this line -- the caller's Buf is moved
                // out of, and the claim machine serves only one claim.
                scratch.push_back(std::move(*reservation)); peak->owned = nullptr;  // one owner from here (image_device_util.h's claim site reads the same field)
                return p;
            }
        }
        Buf b;
        b.alloc(bytes);
        void* p = b.d;
        scratch.push_back(std::move(b));
        return p;
    }
    // Every consumer of p is enqueued on this same stream before the retire, so the stream-ordered
    // free cannot precede a reader; retired Bufs own nothing and the scope-exit destructor skips them.
    void retire(void* p) {
        // A claimed reservation is an ordinary entry of `scratch` from the moment alloc() took ownership of it,
        // so it retires like the plane it is: nothing here treats the reservation's pointer specially any more.
        for (auto& b : scratch) {
            if (b.d == p) {
                b.retire(stream);
                return;
            }
        }
        throw std::runtime_error("VAE graph: retired a pointer the scratch does not own");
    }
    // in [rows,cols] row-major -> out [cols,rows] row-major: bridges the channel-major [C,P] conv/
    // attn layout and the token-major [P,C] layout ops::linear reads.
    void xT(void* in, void* dst, int rows, int cols) {
        const int total = rows * cols;
        transpose_u16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const std::uint16_t*>(in), reinterpret_cast<std::uint16_t*>(dst), rows, cols);
        cuda_ok(cudaGetLastError(), "VAE transpose");
    }
    // Both upload paths are PEAK SITES: each name is uploaded once into its own Uploaded, whose Buf is the
    // lane's own single allocation of the artifact's bytes (image_weights.cpp's vae_decoder_max_operand_bytes
    // prices the widest of them, at the same operand table check_vae_topology verified role by role), so the
    // job's reserved bytes are handed to the upload that fills them -- see the peak's weight arms beside
    // resident_weights in image_device_need.h, and image_device_util.h's claim_reservation_into. The reference
    // encoder's graph is constructed WITHOUT a reservation offered (offer_peak_reservation is called only by
    // run_image_job), and `peak` is null there, which is what keeps the encode a separate device scope: it
    // claims nothing and observes nothing, and its bytes are billed by reference_encode_peak.
    Tensor d3(const std::string& name, int a, int b, int c, int dd) {
        auto it = va.find(name);
        if (it == va.end()) {
            it = va.emplace(name, upload_ref(reader, vae.by_name.at(name), peak, PeakClaimSite::kDecodeOperand)).first;
        }
        return Tensor(it->second.buf.d, DType::BF16, {a, b, c, dd});
    }
    // A linear-route weight: the upload lives in the map (device memory outlives every kernel the
    // graph enqueues against it), so the Weight may be handed out by value.
    Weight dl(const std::string& name) {
        auto it = va.find(name);
        if (it == va.end()) {
            it = va.emplace(name, upload_ref(reader, vae.by_name.at(name), peak, PeakClaimSite::kDecodeOperand)).first;
        }
        return it->second.w;
    }
    // The input is never retired here (dresnet/att keep it live for the residual/shortcut); pm and
    // po die as soon as rmsnorm and the channel-major transpose have consumed them.
    void* drms(void* x_dev, int C, int P, const std::string& gname) {
        const std::size_t tot = static_cast<std::size_t>(C) * P;
        void* pm = alloc(tot * 2);
        xT(x_dev, pm, C, P);
        void* po = alloc(tot * 2);
        Tensor xr = view(pm, C, P), or_t = view(po, C, P);
        ops::rmsnorm(xr, d3(gname, C, 1, 1, 1), 1e-12F, false, or_t, stream);
        retire(pm);
        void* chan = alloc(tot * 2);
        xT(po, chan, P, C);
        retire(po);
        return chan;
    }
    // owns_input: x_dev's last reader here is the shortcut/norm1 (has_sc) or conv2's residual add
    // (no shortcut). The caller keeps x_dev live when it re-reads it later (encoder avg_shortcut).
    void* dresnet(void* x_dev, int Cin_, int Cout, int Hs, int Ws, const std::string& pre, bool has_sc,
                  bool owns_input) {
        const int HW = Hs * Ws;
        Tensor xin = view(x_dev, Cin_, Hs, Ws);
        Tensor res_buf;
        Tensor* res = &xin;
        void* short_dev = nullptr;
        if (has_sc) {
            void* xin_tok = alloc(static_cast<std::size_t>(Cin_) * HW * 2);
            xT(x_dev, xin_tok, Cin_, HW);
            void* short_tok = alloc(static_cast<std::size_t>(Cout) * HW * 2);
            Tensor short_t = view(short_tok, Cout, HW);
            ops::linear(view(xin_tok, Cin_, HW), dl(pre + "conv_shortcut.weight"), short_t, stream);
            retire(xin_tok);
            ops::add_bias(d3(pre + "conv_shortcut.bias", Cout, 1, 1, 1), short_t, stream);
            short_dev = alloc(static_cast<std::size_t>(Cout) * HW * 2);
            xT(short_tok, short_dev, HW, Cout);
            retire(short_tok);
            res_buf = Tensor(short_dev, DType::BF16, {Cout, Hs, Ws});
            res     = &res_buf;
        }
        void* n1 = drms(x_dev, Cin_, HW, pre + "norm1.gamma");
        Tensor n1_flat = view(n1, Cin_, HW);
        ops::silu(n1_flat, stream);
        void* t1 = alloc(static_cast<std::size_t>(Cout) * Hs * Ws * 2);
        Tensor t1_v = view(t1, Cout, Hs, Ws);
        ops::conv2d(view(n1, Cin_, Hs, Ws), d3(pre + "conv1.weight", Cout, Cin_, 3, 3),
                    d3(pre + "conv1.bias", Cout, 1, 1, 1), nullptr, t1_v, stream);
        retire(n1);
        void* n2 = drms(t1, Cout, HW, pre + "norm2.gamma");
        retire(t1);
        Tensor n2_flat = view(n2, Cout, HW);
        ops::silu(n2_flat, stream);
        void* tfin = alloc(static_cast<std::size_t>(Cout) * Hs * Ws * 2);
        Tensor tfin_v = view(tfin, Cout, Hs, Ws);
        // conv2's x must be the 3-dim [C,H,W] channel-major view (conv2d derives H,W from x);
        // the 2-dim view above is only for the in-place silu.
        ops::conv2d(view(n2, Cout, Hs, Ws), d3(pre + "conv2.weight", Cout, Cout, 3, 3),
                    d3(pre + "conv2.bias", Cout, 1, 1, 1), res, tfin_v, stream);
        retire(n2);
        if (has_sc) retire(short_dev);
        if (owns_input) retire(x_dev);
        return tfin;
    }
    // The mid-block attention (encoder C=768 / decoder C=1152): RMS norm -> 1x1 to_qkv (a linear on
    // the token-major view) -> single-head full SDPA at 1/sqrt(C) -> 1x1 proj -> residual add.
    void* att(void* x_dev, int C, const std::string& attnp, int Hs, int Ws) {
        const int HW = Hs * Ws;
        Tensor xin = view(x_dev, C, HW);
        void* nrm = drms(x_dev, C, HW, attnp + "norm.gamma");
        void* on_tok = alloc(static_cast<std::size_t>(C) * HW * 2);
        xT(nrm, on_tok, C, HW);
        retire(nrm);
        void* qkv_tok = alloc(3 * static_cast<std::size_t>(C) * HW * 2);
        Tensor qkv_t = view(qkv_tok, 3 * C, HW);
        ops::linear(view(on_tok, C, HW), dl(attnp + "to_qkv.weight"), qkv_t, stream);
        retire(on_tok);
        ops::add_bias(d3(attnp + "to_qkv.bias", 3 * C, 1, 1, 1), qkv_t, stream);
        void* qkv = alloc(3 * static_cast<std::size_t>(C) * HW * 2);
        xT(qkv_tok, qkv, HW, 3 * C);
        retire(qkv_tok);
        char* qb = reinterpret_cast<char*>(qkv);
        const Tensor q = view(qb, C, HW);
        const Tensor k = view(qb + (C * HW) * 2, C, HW);
        const Tensor v = view(qb + (2 * C * HW) * 2, C, HW);
        void* att_buf = alloc(static_cast<std::size_t>(C) * HW * 2);
        const float scale = 1.0F / std::sqrt(static_cast<float>(C));
        Tensor att_t = view(att_buf, C, HW);
        ops::spatial_attn(q, k, v, nullptr, scale, att_t, stream);
        retire(qkv);
        void* ot_tok = alloc(static_cast<std::size_t>(C) * HW * 2);
        xT(att_buf, ot_tok, C, HW);
        retire(att_buf);
        void* prj_tok = alloc(static_cast<std::size_t>(C) * HW * 2);
        Tensor prj_t = view(prj_tok, C, HW);
        ops::linear(view(ot_tok, C, HW), dl(attnp + "proj.weight"), prj_t, stream);
        retire(ot_tok);
        ops::add_bias(d3(attnp + "proj.bias", C, 1, 1, 1), prj_t, stream);
        void* prj = alloc(static_cast<std::size_t>(C) * HW * 2);
        xT(prj_tok, prj, HW, C);
        retire(prj_tok);
        void* xn = alloc(static_cast<std::size_t>(C) * HW * 2);
        Tensor xn_t = view(xn, C, HW);
        ops::add(view(prj, C, HW), xin, xn_t, stream);
        retire(prj);
        retire(x_dev);
        return xn;
    }
    void* dup_up(void* x_dev, int Cin_, int Cout, int Hs, int Ws, bool temporal, bool up,
                 const std::string& pre) {
        // resnets.0 keeps x_dev alive (owned=false): the temporal shortcut below re-reads it. On the
        // up=false path dupup3d never runs, so x_dev dies after resnets.0.
        void* r0 = dresnet(x_dev, Cin_, Cout, Hs, Ws, pre + "resnets.0.", Cin_ != Cout, false);
        if (!up) retire(x_dev);
        void* r1 = dresnet(r0, Cout, Cout, Hs, Ws, pre + "resnets.1.", false, true);
        void* r2 = dresnet(r1, Cout, Cout, Hs, Ws, pre + "resnets.2.", false, true);
        if (!up) { return r2; }
        const int HH = 2 * Hs, WW = 2 * Ws;
        void* xup = alloc(static_cast<std::size_t>(Cout) * HH * WW * 2);
        Tensor xup_v = view(xup, Cout, HH, WW);
        ops::upsample_nearest_2x(view(r2, Cout, Hs, Ws), xup_v, stream);
        retire(r2);
        void* sc = alloc(static_cast<std::size_t>(Cout) * HH * WW * 2);
        Tensor sc_v = view(sc, Cout, HH, WW);
        ops::dupup3d(view(x_dev, Cin_, Hs, Ws), temporal ? 2 : 1, sc_v, stream);
        retire(x_dev);
        void* tfin = alloc(static_cast<std::size_t>(Cout) * HH * WW * 2);
        Tensor tfin_v = view(tfin, Cout, HH, WW);
        Tensor sc_buf = Tensor(sc, DType::BF16, {Cout, HH, WW});
        ops::conv2d(view(xup, Cout, HH, WW), d3(pre + "upsampler.resample.1.weight", Cout, Cout, 3, 3),
                    d3(pre + "upsampler.resample.1.bias", Cout, 1, 1, 1), &sc_buf, tfin_v, stream);
        retire(xup);
        retire(sc);
        return tfin;
    }
};

} // namespace

std::uint64_t image_device_bytes_live() noexcept { return g_image_device_live.load(); }

std::uint64_t image_device_bytes_peak() noexcept { return g_image_device_peak.load(); }

void reset_image_device_peak() noexcept { g_image_device_peak.store(g_image_device_live.load()); }

std::uint64_t host_block_cache_bytes(const artifact::Reader& reader, const DiTWeights& dit) {
    if (dit.blocks.empty()) { return 0; }
    const DiTBlockWeights& b = dit.blocks.front();
    // The nine roles of one block, in the order the cache fills them. Every block has the same
    // shapes, so one block's stored bytes times the blocks is exactly what the job page-locks.
    const artifact::ParameterReference refs[9] = {b.q,           b.k,
                                                  b.v,           b.attention_output,
                                                  b.mlp_gate,    b.mlp_up,
                                                  b.mlp_down,    b.query_norm,
                                                  b.key_norm};
    std::uint64_t one_block = 0;
    for (const auto& ref : refs) {
        one_block += object_geom(reader.geometry(ref.binding.parts.front().object)).bytes;
    }
    return one_block * dit.blocks.size();
}

// The rope width this build's Op rotates is qi::kRopeC64HeadRowFloats (image_device_need.h): ops::rope_c64
// fixes the DiT head at 128 channels -- 64 interleaved (cos, sin) pairs -- and dit_block.cpp builds every
// head, q/k and rope view at exactly that width (include/infernix/ops/rope_c64.h,
// src/models/qwen_image/dit_block.cpp). RUNTIME IMPLEMENTATION FACT, not an artifact declaration: the
// artifact's own numbers are the axes, which read_dit_rope_axes reads and the emitter sizes every row from.
// One symbol, in the ledger's header, because the gate below and the ledger's rope arm must not be able to
// disagree about the width the table is uploaded at and billed at.

std::uint64_t predicted_peak_bytes_for(const DiTWeights& dit, const VaeWeights& vae,
                                       const ImageJobInputs& inputs) {
    // Every number the peak is derived from, read off the job the caller is about to run: the rows are
    // the embed payloads divided by the bound hidden width, the reference's tokens are its latent block
    // divided by image_in, and its widest plane is the widest grid it carries (one latent token per
    // 16x16 tile, which is the same count the serving layer bills the ViT lane at). The vision token
    // count is the reference's tokens over four, which is the x4 invariant the joint assembly asserts
    // (joint_layout.cpp:41-47) -- the pipeline cannot be handed a reference whose pads do not expand to
    // exactly its own latent block, and a job whose grids disagree throws its own host-side gate.
    const ImageGeometry geometry = ImageGeometry::derive(inputs.height_px, inputs.width_px);
    const std::size_t hidden = dit.dims.hidden;
    const std::size_t cin    = dit.dims.image_in;
    const std::uint32_t text_tokens =
        hidden != 0 ? static_cast<std::uint32_t>(inputs.prompt_embeds.size() / hidden) : 0U;
    const std::uint32_t negative_tokens =
        hidden != 0 ? static_cast<std::uint32_t>(inputs.negative_prompt_embeds.size() / hidden) : 0U;
    const std::uint32_t ref_tokens =
        cin != 0 ? static_cast<std::uint32_t>(inputs.ref_latents.size() / cin) : 0U;
    std::uint64_t widest_plane = 0ULL;
    for (const auto& grid : inputs.ref_grids) {
        const std::uint64_t patches = static_cast<std::uint64_t>(grid.first) * grid.second;
        if (patches > widest_plane) { widest_plane = patches; }
    }
    // The peak is NOT an activation question, and this line is where that was corrected (whole-branch review,
    // Important 2): the job's own weight uploads are single allocations of the scope this figure reserves for,
    // so the one inventory figure the peak reads is filled here, from the topology the caller was handed.
    // vae_decoder_max_operand_bytes is the widest operand the decode graph uploads by name (VaeGraph::d3 / dl
    // below) -- the same public, container-free derivation compute_resident_ledger fills the billing field
    // from and refuses to part company with on the bound artifact (image_weights.cpp). The last two arms are
    // the binder's OWN high-water marks, filled from the binding the caller was handed: dit.max_object_bytes
    // (the widest single weight object over the top-level roles AND over one block's roles) and
    // dit.max_block_object_bytes (the widest single role of one block). PeakClaimSite says how each is handed.
    //
    // A CUDA caller that leaves these figures zero prices no weight arm, and that is not a free pass:
    // the lane observes every upload it makes and refuses the job at the site when one is above the
    // reservation (image_device_util.h's alloc_accounted), so a stale caller fails in the job's first second.
    //
    // `vision` is left default-constructed here, which switches off the ledger's vision block -- and that is
    // no longer a second peak for one job, because the peak has no vision arms at all (Task 3, fix round 1:
    // the reservation is a buffer a stage of THIS job writes, and the tower's planes are not; see the scope
    // rule in image_device_need.h). What those fields price is vision_peak, a term of the admission, which
    // this helper does not compute and no caller of it admits from. The reference's own counts --
    // reference_patches, vision_tokens, ref_tokens -- are still filled from the inputs above, because the
    // layout arms of the loop read them.
    // The four figures the peak's weight arms read -- and nothing else of the inventory, because this helper
    // prices the reservation and not the admission (the serving layer's ledger provider carries the sums). The
    // top-level arm and the slot arm need nothing from here: the closed form dit_top_level_max_object_bytes is
    // the dims' own shapes, which bind_dit refuses any container that stores otherwise, and ONE CopyLane slot
    // is one Buf of the whole block plan, so image_block_bytes IS the allocation the reservation has to clear.
    infernix::image::ResidentLedger for_peak{.block_slot_bytes = image_block_bytes(dit.dims),
        .vae_decoder_max_operand_bytes = vae_decoder_max_operand_bytes(vae.topology),
        .dit_max_object_bytes = dit.max_object_bytes, .dit_max_block_object_bytes = dit.max_block_object_bytes};
    const ImageDeviceNeedRequest req{
        .geometry          = geometry,
        .dims              = dit.dims,
        .text_tokens       = text_tokens,
        .negative_tokens   = negative_tokens,
        .ref_tokens        = ref_tokens,
        .vision_tokens     = ref_tokens / 4U,
        .reference_lanes   = static_cast<std::uint32_t>(inputs.ref_grids.size()),
        .reference_patches = static_cast<std::uint32_t>(widest_plane),
        .vae               = vae.topology,
        .resident          = for_peak,
    };
    return image_device_predicted_peak(req);
}

// THE CLAIM THE LAST JOB LEFT (fix round 2, Open 3). The handover is the one part of the peak mechanism a
// host suite cannot reach: it happens on the card, inside run_image_job. A suite that only measures the
// ledger's number cannot see the reservation stop being handed to the site that writes it -- the bytes would
// then sit beside the work, unbilled and unread, every figure would stay right, and the deployed late-OOM
// class this term exists to prevent would come back. So the job publishes what became of the reservation:
// the bytes it took at its drot site and which site took them. The CUDA cert
// (tests/models/qwen_image/test_image_need_ledger_real.cu) asserts the claim on every row it runs, which is
// the detector Task 5's free-card window has; this is the export that check reads.
std::atomic<std::uint64_t> g_peak_claim_bytes{0};
std::atomic<int>           g_peak_claim_site{0};  // the int of PeakClaimSite: 0 unclaimed, 1 loop, 2 decode,
                                                   // 3 resident weight upload, 4 decode operand upload,
                                                   // 5 block slot, 6 weight object, 7 block object

void publish_peak_claim(const PeakReservation& r) {
    g_peak_claim_bytes.store(r.bytes);
    g_peak_claim_site.store(static_cast<int>(r.claim_site));
}

PeakClaim last_peak_claim() {
    // ONE spelling of the site, shared with the cert's expectation: image_device_need.h's
    // peak_claim_site_name, so the name this job publishes and the name the ledger prices its arm under cannot
    // be two ternaries that learned to disagree about a site one of them has never heard of.
    const int site = g_peak_claim_site.load();
    return PeakClaim{g_peak_claim_bytes.load(), site != 0,
                     peak_claim_site_name(static_cast<PeakClaimSite>(site))};
}

GeneratedImage run_image_job(artifact::Reader& reader, const DiTWeights& dit, const VaeWeights& vae,
                             const ImageJobInputs& inputs, std::uint64_t predicted_peak_bytes,
                             cudaStream_t stream,
                             ImageJobProgressView* progress,
                             std::function<void(const std::string&)> log_line) {
    // The committed reservation arrives before anything is allocated: a job with no named peak is a job
    // whose admission reserved nothing for its largest allocation, and the alternative to refusing here is
    // the deployed failure -- discovering the shortage 17 minutes into the loop, in the lane's own
    // allocator, after every step was paid for. Refused before the first ledger query and before any CUDA
    // allocation, beside the schedule and rope gates.
    if (predicted_peak_bytes == 0) {
        throw std::invalid_argument(
            "image job: the admission handed this job no predicted peak to reserve, so nothing was booked "
            "for its widest single buffer, a plane a stage writes or an object it uploads: the serving "
            "layer prices ImageDeviceNeed::predicted_peak at the canvas it admits the job on and passes "
            "it here, and a caller with no admission derives it with predicted_peak_bytes_for");
    }
    // The schedule gate, first statement of the job: the six constants are the artifact's own and only
    // bind_dit produces them, so a set that was never read is the zero-initialised one -- an artifact
    // that said nothing about the denoise scheme. Nothing may be drawn with such a schedule and there is
    // no compiled value to fall back to, so this refuses before the ledger's first query, before any
    // quiesce or yield, and before any CUDA allocation or partially initialised model state.
    if (dit.scheduler.base_image_seq_len <= 0 || dit.scheduler.max_image_seq_len <= dit.scheduler.base_image_seq_len ||
        dit.scheduler.num_train_timesteps <= 0 || !(dit.scheduler.shift_terminal >= 0.0 && dit.scheduler.shift_terminal < 1.0) ||
        !std::isfinite(dit.scheduler.base_shift) || !std::isfinite(dit.scheduler.max_shift)) {
        throw std::runtime_error(
            "image job: the artifact's scheduler constants were never read, so this build would draw the "
            "job with a denoise schedule the artifact did not declare");
    }
    // The rope gate, same statement and same reason: the three axes are the artifact's own and only
    // bind_dit produces them, so a zero axis is an artifact that said nothing about the rotary scheme,
    // and a set that does not add up to this build's head (kRopeC64HeadRowFloats above) is an
    // architecture ops::rope_c64 cannot rotate. Refused before the first ledger query, before any
    // quiesce or yield, and before any CUDA allocation -- no joint sequence is assembled from guessed
    // positions.
    if (dit.rope.axes[0] == 0 || dit.rope.axes[1] == 0 || dit.rope.axes[2] == 0 ||
        rope_row_floats(dit.rope) != kRopeC64HeadRowFloats) {
        throw std::runtime_error(
            "image job: the artifact's DiT rope axes were never read, or they describe a head this "
            "build's rope Op cannot rotate");
    }
    // Bundle B's attribution, measured only when a sink exists. In fas 2 the block copies are
    // asynchronous on a copy stream, so a host clock around the enqueue is meaningless; the transfer
    // time is measured on the device (one block's copy bracketed by events) and extrapolated over the
    // uniform block count. upload_blocks/upload_bytes stay as the inventory.
    std::uint64_t upload_blocks = 0, upload_bytes = 0;
    // The four spans the pinned/pageable inversion can live in, summed over the job. The blackout runs say
    // the fully pinned cache is the SLOWER one (0 pageable objects, loop wall 77 s, against 4 k pageable
    // objects and 40 s at the same 53 270 MiB), and nothing in this file says where the time goes, so the
    // lane reports it: the host-cache fill (page-locking the cache is inside this span), the copy enqueue
    // (a pageable source makes cudaMemcpyAsync stage in the calling thread, which is the asymmetry the
    // comment above calls meaningless -- it is measured because the runs contradict that claim), the
    // compute enqueue, and the step's drain.
    double fill_ms = 0.0, issue_ms = 0.0, run_ms = 0.0, drain_ms = 0.0;
    const std::size_t progress_units = inputs.timesteps.size() + 1;  // + the VAE decode unit
    const auto step    = [&](std::size_t units_done) {
        if (progress && !progress->step(units_done, progress_units)) {
            throw std::runtime_error("image job: stalled, flagged by the serving watchdog");
        }
    };
    // A stalled throw unwinds the same RAII buffers as any other failure: the job's device
    // memory is freed before the interlude restores the LLM's pools. The scope takes the region's
    // device FROM THE STREAM, binds this thread to it, and borrows that device's default pool for the
    // region -- lowering its release threshold and writing the found value back on close -- so the lane
    // never keeps a global setting it only needed while it held the stream. It lives here, before any
    // Buf, because the Bufs destroyed at the end of this scope must retire while the threshold is still
    // 0 or their bytes stay in the pool.
    ImageStreamScope stream_scope(stream);

    // The stage telemetry goes through the caller's sink (the serving route's logger, serialized
    // against the console's stats panel); with no sink the certified route prints nothing.
    // The ledger is the module's own account of what it holds; the driver free and the stream-ordered
    // pool's reserved bytes are what the NEXT allocator (the LLM's restore, plain cudaMalloc) can
    // actually get. Reporting all three per stage is what separates a leak from a release that is still
    // queued on the image stream: live 0 with a large pool reserved means the latter. The driver and
    // pool figures are the REGION's device's: cudaMemGetInfo answers for the calling thread's current
    // device (which the scope bound), and the pool is asked for by number rather than assumed.
    const auto log_mem = [&](const char* stage) {
        if (!log_line) { return; }
        std::size_t driver_free = 0, driver_total = 0;
        (void)cudaMemGetInfo(&driver_free, &driver_total);
        std::size_t pool_reserved = 0;
        cudaMemPool_t pool = nullptr;
        if (cudaDeviceGetDefaultMemPool(&pool, stream_scope.device()) == cudaSuccess && pool != nullptr) {
            (void)cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &pool_reserved);
        }
        log_line("image job: " + std::string(stage) + " | ledger live " +
                 std::to_string(g_image_device_live.load() / (1024 * 1024)) + " MiB peak " +
                 std::to_string(g_image_device_peak.load() / (1024 * 1024)) +
                 " MiB | driver free " + std::to_string(driver_free / (1024 * 1024)) +
                 " MiB pool reserved " + std::to_string(pool_reserved / (1024 * 1024)) + " MiB");
    };
    const std::size_t D     = dit.dims.hidden;
    const std::size_t heads = dit.dims.heads;
    const std::size_t mlp0  = dit.dims.intermediate;
    const std::size_t Cin   = dit.dims.image_in;
    const float eps         = dit.dims.eps;
    // The decoder geometry belongs to the artifact: the channels every stage below runs at, the latent
    // plane it reads, the pixels per latent row it expands to and the resident bytes the ledger priced
    // all come from this one object -- read by read_vae_topology from the artifact's own "vae" component
    // config and verified against every bound decoder weight by check_vae_topology (image_weights.cpp),
    // which is what makes this graph and that ledger unable to disagree about a stage. What the check
    // here adds is the seam the binding cannot see: the DiT's latent plane and the VAE's have to be the
    // same plane (they were bound from the same artifact or they were not), and a topology nobody read
    // -- every field zero -- would otherwise divide the geometry by nothing and convolve zero-wide
    // tensors.
    const infernix::image::VaeTopology& topo = vae.topology;
    if (topo.latent_channels == 0 || topo.spatial_downscale == 0 || topo.denorm_elements == 0 ||
        topo.denorm_elements != topo.latent_channels || topo.weight_resident_bytes == 0 ||
        topo.mid_stage.channels_out == 0 || topo.up_stages.size() != kQwenImageVaeUpBlocks ||
        Cin != static_cast<std::size_t>(topo.latent_channels) ||
        topo.final_channels - topo.up_stages.back().channels_out != kImageOutputChannels) {
        throw std::runtime_error("image job: the bound VAE topology does not describe the DiT's latent plane "
                                 "or the RGBA plane this route hands back");
    }
    if (D == 0 || heads == 0 || mlp0 == 0 || Cin == 0 || dit.blocks.empty() ||
        inputs.height_px % topo.spatial_downscale || inputs.width_px % topo.spatial_downscale ||
        inputs.height_px == 0 || inputs.width_px == 0 || dit.dims.context_in != D) {
        throw std::runtime_error("image job: dims or job size are unusable (context_in != hidden: txt_in_norm is bound at one and read as the other)");
    }
    const std::size_t Hl = inputs.height_px / topo.spatial_downscale,
                      Wl = inputs.width_px / topo.spatial_downscale;
    const std::size_t img_tokens = Hl * Wl;
    const std::size_t tp = D == 0 ? 0 : inputs.prompt_embeds.size() / D;
    std::size_t ref_tokens = 0; // #75: the reference/edit-image block (0 = plain text-to-image)
    for (const auto& g : inputs.ref_grids) ref_tokens += static_cast<std::size_t>(g.first) * g.second;
    if (tp == 0 || inputs.prompt_embeds.size() != tp * D ||
        inputs.init_latent.size() != img_tokens * Cin || inputs.latents_mean.size() != Cin ||
        inputs.latents_std.size() != Cin || inputs.timesteps.empty() ||
        inputs.sigmas.size() != inputs.timesteps.size() + 1 ||
        inputs.ref_latents.size() != ref_tokens * Cin) {
        throw std::runtime_error("image job: job inputs do not match the model dims or geometry");
    }
    const std::size_t all_img = ref_tokens + img_tokens; // the img_in/latent extent: [ref, target]
    std::size_t S = 0; // the conditional pass's joint token count: the route below fixes its meaning
    const int Di = static_cast<int>(D), Hi = static_cast<int>(heads);
    const int Mi = static_cast<int>(mlp0), tp_i = static_cast<int>(tp);
    // True CFG adds a second pass with a DIFFERENT text length, so every sequence-sized buffer is sized
    // by the longer joint sequence and the extra pass carries its own rope table.
    const std::size_t tp_neg = inputs.negative_prompt_embeds.size() / D;
    const bool use_cfg = inputs.true_cfg_scale != 1.0F || tp_neg != 0;
    if (use_cfg && (tp_neg == 0 || inputs.negative_prompt_embeds.size() != tp_neg * D)) {
        throw std::runtime_error("image job: true CFG needs whole negative prompt embeds");
    }
    // M6 edit route: with a reference plane the joint sequence is NOT [text][ref][target] -- the
    // reference tokens land on the expanded <|image_pad|> slots INSIDE the text sequence, so every
    // length the text-to-image route reads off tp + all_img comes from build_joint_layout instead. The
    // layout is host-only and built before any device work, so its x4 invariant (4 * image slots == the
    // sum of the img_shapes blocks) fails the request here, on the host, rather than after the VRAM
    // yield, which is what the reference's own build_token_metadata raises for.
    JointLayout layout, layout_neg;
    bool        edit_route = false;  // ref_grids set: the interleaved sequence, mask-driven blocks
    bool        neg_edit   = false;  // ...and the negative pass carries a layout of its own
    // The mask build_joint_layout wants is the pipeline's own img_mask row: the VLM's mask over the
    // kept prompt rows plus one slot per 2x2 group of target latents (pipeline_qwenimage21.py
    // append_target_slots:749-757), which the x4 expansion turns into the target's full tokens.
    const auto joint_mask = [&](const std::vector<std::uint8_t>& vlm_mask, std::size_t rows,
                                const char* which) {
        if (vlm_mask.size() != rows) {
            throw std::invalid_argument(std::string("image job: the ") + which +
                                        " image pad mask has " + std::to_string(vlm_mask.size()) +
                                        " rows but that prompt kept " + std::to_string(rows) + " rows");
        }
        if (img_tokens % 4 != 0) {
            throw std::invalid_argument("image job: the target grid carries " + std::to_string(img_tokens) +
                                        " tokens, not a whole number of 2x2 image pad slots");
        }
        std::vector<std::uint8_t> mask = vlm_mask;
        mask.insert(mask.end(), img_tokens / 4, 1U);
        return mask;
    };
    // img_shapes names every block in sequence order: one entry per reference (the grid its encoder
    // returned) with the sampled target LAST -- the transformer takes the last block as the target and
    // the packed img_in input is concatenated in exactly that order.
    const auto joint_shapes = [&]() {
        std::vector<ImageShape> shapes;
        shapes.reserve(inputs.ref_grids.size() + 1);
        for (const auto& g : inputs.ref_grids) {
            shapes.push_back(ImageShape{1, static_cast<long long>(g.first), static_cast<long long>(g.second)});
        }
        shapes.push_back(ImageShape{1, static_cast<long long>(Hl), static_cast<long long>(Wl)});
        return shapes;
    };
    std::size_t S_neg = 0;
    if (inputs.ref_grids.empty()) {
        S     = tp + all_img;
        S_neg = tp_neg + all_img;
    } else {
        edit_route = true;
        const std::vector<ImageShape> shapes    = joint_shapes();
        const std::vector<std::uint8_t> mask    = joint_mask(inputs.prompt_image_pad_mask, tp, "prompt");
        layout   = build_joint_layout(dit.rope, mask, shapes);
        neg_edit = use_cfg;
        // The negative pass is the same references with its OWN prompt rows, so it carries its own mask:
        // a CFG run without one cannot be assembled (its image slots and its text rows are both unknown),
        // and defaulting it to "no reference" would quietly drop the reference block from that pass.
        if (neg_edit) {
            const std::vector<std::uint8_t> mask_neg =
                joint_mask(inputs.negative_prompt_image_pad_mask, tp_neg, "negative prompt");
            layout_neg = build_joint_layout(dit.rope, mask_neg, shapes);
        }
        // What the job already summed from its own inputs and what the layout derived from the mask
        // have to be the same numbers: they disagree only when the reference plane and the prompt were
        // assembled from different geometries, and the sequence would carry the wrong rows in silence.
        if (static_cast<std::size_t>(layout.ref_tokens) != ref_tokens) {
            throw std::invalid_argument("image job: the joint layout counts " + std::to_string(layout.ref_tokens) +
                                        " reference tokens but ref_grids sum to " + std::to_string(ref_tokens));
        }
        if (static_cast<std::size_t>(layout.target_tokens) != img_tokens) {
            throw std::invalid_argument("image job: the joint layout's target block is " +
                                        std::to_string(layout.target_tokens) + " tokens but the sampled grid is " +
                                        std::to_string(img_tokens));
        }
        if (layout.expanded_len < static_cast<long long>(img_tokens)) {
            throw std::invalid_argument("image job: the joint layout expanded to " +
                                        std::to_string(layout.expanded_len) + " positions, fewer than the target's " +
                                        std::to_string(img_tokens) + " tokens");
        }
        S     = static_cast<std::size_t>(layout.expanded_len);
        S_neg = neg_edit ? static_cast<std::size_t>(layout_neg.expanded_len) : 0;
    }
    const std::size_t tp_max = use_cfg && tp_neg > tp ? tp_neg : tp;
    const std::size_t s_max  = use_cfg && S_neg > S ? S_neg : S;
    const std::size_t sD = s_max * D, sMlp = s_max * mlp0;

    // ---- the block host cache: nine roles x layers, read from the artifact once per job ----
    // Objects the process cannot page-lock fall back to plain host memory (see PinnedBytes); the
    // counter is per job and the timing line below reports it, so a degraded overlap is visible.
    // What the machine can still page-lock when the picture asks, beside the same quantity the RAM
    // ledger planned with at Engine startup (before the expert tier had pinned anything). A cache
    // that cannot pin then says what it found, instead of running its loop slower in silence.
    if (log_line) {
        const auto source       = open_vram_budget_source(0);
        const VramSnapshot vram = source->query();
        // The ledger's own margin (runtime/expert_offload/memory_plan.h's kPinRoomMarginBytes), restated
        // here rather than reached across a model boundary.
        constexpr std::uint64_t kMargin = 1ULL << 30;
        const std::uint64_t need = host_block_cache_bytes(reader, dit);
        const std::uint64_t used = vram.nonlocal_usage + kMargin;
        const std::uint64_t room = vram.shared_system > used ? vram.shared_system - used : 0;
        log_line("image job: host cache | need " + std::to_string(need >> 20) +
                 " MiB, pin room live " + std::to_string(room >> 20) + " MiB (shared " +
                 std::to_string(vram.shared_system >> 20) + " MiB, non-local used " +
                 std::to_string(vram.nonlocal_usage >> 20) + " MiB)");
    }
    unpinned_cache_objects().store(0);
    // The lane's own account, per job, beside the unpinned counter it is read with. The required
    // figure is the same derivation the log line above bills, so the number the job reports
    // pinning and the number the interlude lends are read from one source.
    reset_host_cache_accounting();
    set_host_cache_required(host_block_cache_bytes(reader, dit));
    std::vector<BlockBytes> cache(dit.blocks.size());
    const auto fill_t0 = std::chrono::steady_clock::now();
    for (std::size_t l = 0; l < dit.blocks.size(); ++l) {
        const auto& b = dit.blocks[l];
        BlockBytes& c = cache[l];
        c.q          = read_object_pinned(reader, b.q);
        c.k          = read_object_pinned(reader, b.k);
        c.v          = read_object_pinned(reader, b.v);
        c.out        = read_object_pinned(reader, b.attention_output);
        c.gate       = read_object_pinned(reader, b.mlp_gate);
        c.up         = read_object_pinned(reader, b.mlp_up);
        c.down       = read_object_pinned(reader, b.mlp_down);
        c.query_norm = read_object_pinned(reader, b.query_norm);
        c.key_norm   = read_object_pinned(reader, b.key_norm);
    }
    fill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - fill_t0).count();

    // The copy-stream layout of one block, precomputed once from block 0 (every block has the same
    // nine shapes). The two device slots, the events and the copy stream live in `lane`; block_w[s]
    // holds the nine Weight operands for the slot of parity s as the copies land.
    const artifact::ParameterReference block_refs[9] = {
        dit.blocks[0].q, dit.blocks[0].k, dit.blocks[0].v, dit.blocks[0].attention_output,
        dit.blocks[0].mlp_gate, dit.blocks[0].mlp_up, dit.blocks[0].mlp_down, dit.blocks[0].query_norm,
        dit.blocks[0].key_norm};
    const BlockCopyPlan block_plan = make_block_copy_plan(reader, block_refs);
    Weight block_w[2][9];
    // INFERNIX_IMAGE_OVERLAP=0 forces the serialized route (copy -> wait -> compute, no lookahead) on
    // the SAME pinned host cache and copy stream, so a depth-0 run isolates the overlap itself from the
    // pinned/async change. Default = overlap.
    const bool overlap_prefetch = [] {
        const char* e = std::getenv("INFERNIX_IMAGE_OVERLAP");
        return !(e != nullptr && e[0] == '0');
    }();
    CopyLane lane;
    bool     cp0_sampled = false;

    GeneratedImage out;

    // ---- all image device memory lives in this scope; RAII frees it before the function returns ----

    // Shared device constants. d_ones/d_zeros back the [D,1] layer_norm views AND the [D,2]
    // time-embedding views, so they hold 2*D.
    Buf d_ones, d_zeros, d_tnorm, drot;
    const T ones(2 * D, 1.0F), zeros(2 * D, 0.0F);
    {
        const auto bits_o = bits_of(ones), bits_z = bits_of(zeros);
        d_ones.alloc(2 * D * 2);   h2d(d_ones.d, bits_o.data(), bits_o.size() * 2);
        d_zeros.alloc(2 * D * 2);  h2d(d_zeros.d, bits_z.data(), bits_z.size() * 2);
    }
    {
        Uploaded tnorm = upload_ref(reader, dit.txt_in_norm);
        d_tnorm = std::move(tnorm.buf);
    }
    // The admission's committed reservation: the job's largest single allocation, at the number the
    // serving layer priced when it admitted this canvas (run_image_job's `predicted_peak_bytes`, from
    // ImageDeviceNeed::predicted_peak), taken HERE -- at the same point the rope table is allocated,
    // before the first DiT step -- and held until the site the ledger priced takes it. The point of taking it
    // early is the ceiling test in the first second, not a permanent hold: once the winning stage owns the
    // plane, it retires with the rest of that stage's planes.
    //
    // Why it is taken early and not where it is used: the deployed 2048x2048/40-step job died 1043 s in,
    // on exactly this allocation, with 9199 MiB of the lane already live and 878 MiB of 32579 MiB left to
    // the driver -- the ceiling the admission reserved had been spent by the loop's own buffers, and the
    // peak the lane asked for last was the byte nobody had booked. Allocating it first makes the ceiling
    // test the whole job has to survive: a job that cannot pay for its own peak fails in its first second,
    // inside the interlude that can still restore the LLM cleanly, and the serving layer's own entry
    // assertion refuses the same shape before the first step (src/serve/image_generation_service.cpp).
    //
    // It is the job's own plane, not a spare: the bytes are HANDED TO THE SITE THE LEDGER PRICED, through the
    // PeakReservation taken here. Two sites can be served from it, and one claim decides which -- the DiT loop's
    // widest plane (the b_proj site below, which is the max on a small canvas with a long joint sequence), and a
    // plane of the decode (VaeGraph::offer_peak_reservation at the graph's construction, the max on every
    // certified canvas): the site that asks for exactly these bytes writes them, so the job pays for the buffer
    // it writes, billed once by the term that prices it. The loop's site borrows them (its three sMlp planes live
    // to the return anyway, so this scope frees them); the decode's site TAKES OWNERSHIP (VaeGraph::alloc moves
    // this Buf into its scratch), because xup, sc and tfin are the same size and the plane that claimed them is
    // retired long before the draw ends -- holding them past that made the stage run one plane over vae_peak on
    // every canvas. The graph's require_peak_reservation_accounted() refuses any site that asks for MORE than
    // them, which is what makes the early take a reservation and not a second allocation of the same shape.
    Buf d_peak;
    PeakReservation peak_res;
    {
        d_peak.alloc(static_cast<std::size_t>(predicted_peak_bytes));
        // The BUF is named, not just the pointer: a site that wins the claim MOVES this buffer out of the job
        // (image_device_util.h's claim_reservation_into), so the bytes have exactly one owner from the moment
        // they are handed over, and the job's scope frees nothing under the site that took them.
        peak_res.reserve(d_peak, static_cast<std::size_t>(predicted_peak_bytes));
        publish_peak_claim(peak_res);
        if (log_line) {
            log_line("image job: peak reservation | " +
                     std::to_string(predicted_peak_bytes / (1024ULL * 1024ULL)) +
                     " MiB reserved before the first step; the stage the ledger priced frees the plane it claimed, and the job's scope frees them if no site claimed them");
        }
    }

    std::vector<std::pair<int, int>> ref_grids_i;
    for (const auto& g : inputs.ref_grids) ref_grids_i.emplace_back(static_cast<int>(g.first), static_cast<int>(g.second));
    // The joint rope table. The text-to-image route asks the host rope module for it; the edit route
    // already holds the [expanded_len, rope_row/2, 2] (cos,sin)-interleaved table that build_joint_layout
    // walked with rope.{h,cpp}'s own emitter -- the very layout ops::rope_c64 uploads -- so it hands that
    // straight over and adds no rope walk of its own. Both routes get their rows from the SAME source:
    // the artifact's own DiTWeights::rope, which the gate at the top of this job already proved was read
    // and is exactly as wide as this build's Op rotates, so this module names no rope width of its own.
    const std::size_t rope_row = rope_row_floats(dit.rope);
    if (edit_route) {
        if (layout.rope.size() != static_cast<std::size_t>(layout.expanded_len) * rope_row) {
            throw std::runtime_error("image job: edit rope table size differs from the expanded sequence");
        }
        const auto bits = bits_of(layout.rope);
        drot.alloc(bits.size() * 2);
        h2d(drot.d, bits.data(), bits.size() * 2);
    } else {
        const std::vector<float> rot =
            build_joint_rope_blocks(dit.rope, tp_i, ref_grids_i, static_cast<int>(Hl), static_cast<int>(Wl));
        if (rot.size() != S * rope_row) { throw std::runtime_error("image job: rope table size differs from S"); }
        const auto bits = bits_of(rot);
        drot.alloc(bits.size() * 2);
        h2d(drot.d, bits.data(), bits.size() * 2);
    }
    Buf drot_neg;
    if (neg_edit) {
        if (layout_neg.rope.size() != static_cast<std::size_t>(layout_neg.expanded_len) * rope_row) {
            throw std::runtime_error("image job: negative edit rope table size differs from the sequence");
        }
        const auto bits = bits_of(layout_neg.rope);
        drot_neg.alloc(bits.size() * 2);
        h2d(drot_neg.d, bits.data(), bits.size() * 2);
    } else if (use_cfg) {
        const std::vector<float> rot_neg =
            build_joint_rope_blocks(dit.rope, static_cast<int>(tp_neg), ref_grids_i, static_cast<int>(Hl),
                                    static_cast<int>(Wl));
        if (rot_neg.size() != S_neg * rope_row) {
            throw std::runtime_error("image job: negative rope table size differs from the sequence");
        }
        const auto bits = bits_of(rot_neg);
        drot_neg.alloc(bits.size() * 2);
        h2d(drot_neg.d, bits.data(), bits.size() * 2);
    }

    // The edit route's per-token layout arrays, uploaded ONCE (the sequence's structure is identical on
    // every step, so the loop must never reach into host memory for an index again). target_token_mask
    // and image_block_ids are the device U8 / I32 [S,1,1,1] arrays run_block reads for its modulation
    // rows and its block-causal mask, and target_token_mask is the same array the final masked norm_out
    // selects its modulation row with; scatter_row and text_index are joint_scatter_u16_kernel's two
    // source selectors. text_index is built here, not in the layout module, because it is this job's
    // addressing question: the reference builds the joint by repeat_interleave of [ALL VLM rows |
    // zeros] (transformer_qwenimage21.py:915-923), so the s-th non-image joint position holds the
    // s-th non-image VLM row AT ITS OWN VLM INDEX, not a running count -- when the pads sit inside
    // the VLM sequence, a running count points at pad rows and the trailer text becomes pad-token
    // embeddings (the M6 velocity's blackout #19 defect).
    Buf d_target_mask, d_image_ids, d_scatter_row, d_text_index;
    Buf d_target_mask_neg, d_image_ids_neg, d_scatter_row_neg, d_text_index_neg;
    const auto upload_layout = [&](const JointLayout& ly, Buf& target_mask, Buf& image_ids, Buf& scatter,
                                   Buf& text_idx) {
        const std::size_t n = static_cast<std::size_t>(ly.expanded_len);
        if (ly.expanded_image_pad_mask.size() != n || ly.scatter_row.size() != n ||
            ly.target_token_mask.size() != n || ly.image_block_ids.size() != n) {
            throw std::runtime_error("image job: the joint layout's arrays disagree with its length");
        }
        std::vector<std::int32_t> rows(n), ids(n), tix(n, -1);
        // Walk the BASE mask through its repeats: a text base row b occupies the next expanded
        // position and holds d_txt row b (its own VLM index); an image slot expands to four
        // positions and consumes no txt_in row.
        long long text_rows = 0;
        std::size_t ep = 0;
        for (std::size_t b = 0; b < ly.repeats.size(); ++b) {
            const int rep = ly.repeats[b];
            if (rep == 1) { tix[ep] = static_cast<std::int32_t>(b); ++text_rows; }
            ep += static_cast<std::size_t>(rep);
        }
        if (ep != n) {
            throw std::runtime_error("image job: the joint layout's repeats do not sum to its length");
        }
        // The same count the layout derived: if the two disagree, the kernel would read txt_in rows that
        // were never written (or skip written ones), which is exactly the quiet wrongness to avoid.
        if (text_rows != ly.text_tokens) {
            throw std::runtime_error("image job: the joint layout's text rows differ from its mask");
        }
        for (std::size_t s = 0; s < n; ++s) {
            rows[s] = static_cast<std::int32_t>(ly.scatter_row[s]);
            ids[s]  = static_cast<std::int32_t>(ly.image_block_ids[s]);
        }
        target_mask.alloc(n);        h2d(target_mask.d, ly.target_token_mask.data(), n);
        image_ids.alloc(n * 4);      h2d(image_ids.d, ids.data(), n * 4);
        scatter.alloc(n * 4);        h2d(scatter.d, rows.data(), n * 4);
        text_idx.alloc(n * 4);       h2d(text_idx.d, tix.data(), n * 4);
    };
    if (edit_route) {
        upload_layout(layout, d_target_mask, d_image_ids, d_scatter_row, d_text_index);
        if (neg_edit) {
            upload_layout(layout_neg, d_target_mask_neg, d_image_ids_neg, d_scatter_row_neg,
                          d_text_index_neg);
        }
    }

    // Toplevel/front-end weights: resident for the whole loop.
    // These nine (eight here, txt_in_norm beside the shared constants above) are the group resident_weights
    // bills as dit_top_level_bytes, and each is ONE Buf: its own cudaMallocAsync, in the job's own scope, of
    // as much as 134,217,728 bytes on the shipped shape (modulation). They are therefore PEAK SITES, and the
    // reservation is offered to every one of them: the arm that wins the ledger's max is the operand whose
    // upload matches those bytes exactly (image_device_need.h, dit_top_level_max_object_bytes, whose shapes
    // bind_dit has already refused any artifact that stores otherwise), and a claim's bytes BECOME this
    // Uploaded's buffer -- written here, by fill_uploaded_weight and the h2d that fills it, read by every step
    // of the loop, and freed by this scope's RAII. Every one of the nine is OBSERVED whatever the outcome, so
    // require_accounted() sees an upload above the reservation instead of never hearing of it. The site the
    // CLAIM goes to is the arm that won: take() gives a tie to the older arm, so the label says what the price said.
    const PeakClaimSite weight_site = resident_weight_claim_site(peak_res.bytes, dit.max_object_bytes,
                                                                 dit_top_level_max_object_bytes(dit.dims));
    Uploaded Wimg  = upload_ref(reader, dit.img_in, &peak_res, weight_site);
    Uploaded Winl  = upload_ref(reader, dit.txt_in_in, &peak_res, weight_site);
    Uploaded Woutl = upload_ref(reader, dit.txt_in_out, &peak_res, weight_site);
    Uploaded Wtl1  = upload_ref(reader, dit.time_linear_1, &peak_res, weight_site);
    Uploaded Wtl2  = upload_ref(reader, dit.time_linear_2, &peak_res, weight_site);
    Uploaded Wmod  = upload_ref(reader, dit.modulation, &peak_res, weight_site);
    Uploaded Wnolin = upload_ref(reader, dit.norm_out, &peak_res, weight_site);
    Uploaded Wproj = upload_ref(reader, dit.proj_out, &peak_res, weight_site);
    const std::size_t td = Wtl1.w.k; // the time embedder's input width the artifact stores

    // DiT per-block scratch (allocated once, reused every block and every step).
    DiTWorkspace ws{};
    Buf b_ln1, b_mod1, b_dq, b_dk, b_dv, b_dqr, b_dkr, b_dattn, b_dattn_out, b_dx1, b_dln2, b_dmod2, b_dmlp_out;
    for (Buf* b : {&b_ln1, &b_mod1, &b_dq, &b_dk, &b_dv, &b_dqr, &b_dkr, &b_dattn, &b_dattn_out,
                   &b_dx1, &b_dln2, &b_dmod2, &b_dmlp_out}) b->alloc(sD * 2);
    ws.dln1 = b_ln1.d; ws.dmod1 = b_mod1.d; ws.dq = b_dq.d; ws.dk = b_dk.d; ws.dv = b_dv.d;
    ws.dqr = b_dqr.d; ws.dkr = b_dkr.d; ws.dattn = b_dattn.d; ws.dattn_out = b_dattn_out.d;
    ws.dx1 = b_dx1.d; ws.dln2 = b_dln2.d; ws.dmod2 = b_dmod2.d; ws.dmlp_out = b_dmlp_out.d;
    // THE RESERVATION'S OTHER SITE (fix round 2, Open 2). The ledger's max is the widest SINGLE buffer of the
    // job, and on a small canvas with a long joint sequence that buffer is one of these three: a plane here is
    // sMlp*2 = s_max*intermediate*2 bytes, and the loop arm beats the widest plane of the decode above
    // s_max = H*W / 42.667 rows (image_device_need.h, predicted_peak, whose arm this is). So the bytes the
    // admission booked are handed HERE as well, and the Buf that is served from them is not allocated a second
    // time: the job then holds THREE planes of that size and total() bills three, where it held four and billed
    // three before this site existed -- the under-bill of exactly the arm (198.75 MiB on the 256 floor with an
    // 8,480-row joint sequence). ONE claim makes the two sites mutually exclusive: whichever asks for exactly
    // the reserved size first takes the bytes and the other allocates its own, and the graph's
    // require_peak_reservation_accounted() accounts for the site that won, claimed or not.
    Buf b_proj, b_gate, b_hidden;
    const std::size_t smlp_plane = sMlp * 2;
    peak_res.observe(smlp_plane);  // the reservation bounds this site too
    void* const d_proj = peak_res.take(smlp_plane, PeakClaimSite::kLoopPlane);
    b_gate.alloc(smlp_plane);
    b_hidden.alloc(smlp_plane);
    if (d_proj == nullptr) { b_proj.alloc(smlp_plane); }
    // THE REFUSAL AT THE SITE (fix round 3, Open B). Round 2 observed this plane and handed its bytes, but the
    // only require_accounted() was the graph's, at the end of the decode: on a row whose loop plane is over the
    // reservation -- the ledger's s_max model (image_device_need.h:544-550, one vision_tokens field for both
    // passes, disclosed at :536-546) falling under this function's layout.expanded_len (:706, sMlp :711), the
    // reviewer's case being a negative prompt with fewer pad rows than the positive's -- the lane allocated the
    // fourth plane, ran every step (the deployed row: 40 steps, ~17 minutes) and threw only then, as a FAILED
    // job. Here is the first second: the same arithmetic the graph runs at its own site, no CUDA call, before
    // the per-step buffers, before the loop, before the first step is issued. The graph's guard stays: it
    // accounts for the decode's planes, which are not visible from here.
    peak_res.require_accounted();
    ws.dproj   = d_proj != nullptr ? d_proj : b_proj.d;
    ws.dgate   = b_gate.d;
    ws.dhidden = b_hidden.d;

    // Per-step buffers.
    Buf d_lat, d_hs_img, d_txt, d_txt2, d_joint, d_hb;
    Buf d_tproj, d_temb_a, d_temb_a_silu, d_temb, d_temb_silu, d_mod, d_nlin;
    Buf d_ln, d_norm_out, d_sample, d_pe;
    d_lat.alloc(all_img * Cin * 2);
    // the evolving target latent lives AFTER the constant reference block: [ref, target] exactly like
    // the reference pipeline's cat([input_images_latents, latents]); d_latent points at its first byte.
    void* d_latent = static_cast<char*>(d_lat.d) + ref_tokens * Cin * 2;
    if (ref_tokens) { h2d(d_lat.d, inputs.ref_latents.data(), ref_tokens * Cin * 2); }
    d_hs_img.alloc(all_img * D * 2);
    d_txt.alloc(tp_max * D * 2);
    d_txt2.alloc(tp_max * D * 2);
    d_joint.alloc(sD * 2);
    d_hb.alloc(sD * 2);
    d_tproj.alloc(2 * td * 2);
    const std::size_t s2 = 2 * D;
    d_temb_a.alloc(s2 * 2);
    d_temb_a_silu.alloc(s2 * 2);
    d_temb.alloc(s2 * 2);
    d_temb_silu.alloc(s2 * 2);
    d_mod.alloc(4 * D * 2 * 2);
    d_nlin.alloc(s2 * 2);
    d_ln.alloc(sD * 2);
    d_norm_out.alloc(sD * 2);
    d_sample.alloc(s_max * Cin * 2);
    h2d(d_latent, inputs.init_latent.data(), img_tokens * Cin * 2);
    d_pe.alloc(tp_max * D * 2);
    h2d(d_pe.d, inputs.prompt_embeds.data(), tp * D * 2);
    Buf d_pe_neg, d_txt_neg;
    if (use_cfg) {
        d_pe_neg.alloc(tp_neg * D * 2);
        h2d(d_pe_neg.d, inputs.negative_prompt_embeds.data(), tp_neg * D * 2);
        d_txt_neg.alloc(tp_neg * D * 2);
    }
    log_mem("pre-loop resident");

    // Bring up the copy lane (non-blocking copy stream + two device block slots + events) for the
    // DiT loop; ~CopyLane (:150) frees them at the return (:1482), after the decode; qi::PeakReservation is the shared peak.
    //
    // THE SLOTS ARE A PEAK SITE, and the largest one of the whole job on the shipped shape: one slot is
    // allocated as ONE Buf of the entire block plan (CopyLane::start's slot loop), image_block_bytes(dims) =
    // 218,194,432 bytes at the certified dims, and it is asked for at the 256 floor where the widest plane any
    // stage of the decode allocates is 37,748,736 -- the exact under-bill the review of this branch named, in
    // the direction the deployed job died of. The lane hands the reservation to the slot that matches its size
    // (the first) and REFUSES at the site: alloc_accounted calls require_accounted() after every slot, so a
    // plan wider than the admission booked fails in the first second, before the per-step buffers and before
    // the first step is issued -- the same first-second rule the loop's and the graph's sites hold. The roles
    // the slot is written with are OBSERVED HERE TOO, the peak's block-object arm, at the figure the plan
    // itself carries: a role has no Buf, so the slot's alloc is the claim and resident_weights bills the slots.
    peak_res.observe(max_block_role_device_bytes(block_plan));
    lane.start(stream, block_plan.total, &peak_res);

    // txt_in front-end, computed once per prompt (it depends only on the embeds, not on t or the
    // latent): ZeroCenterRMSNorm -> in_layer -> gelu(Tanh) -> out_layer. Separate in/out buffers: an
    // in-place GEMM is run-to-run non-deterministic (#33).
    const auto txt_in = [&](void* d_pe_p, void* d_txt_p, int tp_p) {
        Tensor pe_v = view(d_pe_p, Di, tp_p), tn_v = view(d_txt_p, Di, tp_p);
        Tensor tn2_v = view(d_txt2.d, Di, tp_p);
        ops::rmsnorm(pe_v, view(d_tnorm.d, Di, 1), eps, /*unit_offset=*/true, tn_v, stream);
        ops::linear(tn_v, Winl.w, tn2_v, stream);
        ops::gelu(tn2_v, ops::GeluMode::Tanh, stream);
        ops::linear(tn2_v, Woutl.w, tn_v, stream);
    };
    txt_in(d_pe.d, d_txt.d, tp_i);
    if (use_cfg) { txt_in(d_pe_neg.d, d_txt_neg.d, static_cast<int>(tp_neg)); }

    // The AdaLN output modulation depends only on t, so both CFG passes share it.
    Tensor nlin_v = view(d_nlin.d, Di, 2);

    // The edit route's per-pass device arrays. Every member is null on the text-to-image route (its
    // Bufs were never allocated), and null is what keeps run_block and the final modulation on the
    // prefix forms the certified assembly has always used.
    struct EditArrays {
        void* target_mask = nullptr;  // device U8  [S,1,1,1], 1 on the target block only
        void* image_ids   = nullptr;  // device I32 [S,1,1,1], the img_shapes block of that position
        void* scatter_row = nullptr;  // device I32 [S], packed img_in row, -1 on a text position
        void* text_index  = nullptr;  // device I32 [S], txt_in row on a text position
    };
    const EditArrays edit_pos{d_target_mask.d, d_image_ids.d, d_scatter_row.d, d_text_index.d};
    const EditArrays edit_neg{d_target_mask_neg.d, d_image_ids_neg.d, d_scatter_row_neg.d,
                              d_text_index_neg.d};

    // ---- INFERNIX_IMAGE_TRACE_DIR: the edit route's one-off diagnostic trace -------------------
    // Blackout #21 measured the edit step's velocity as wrong by ~0.69 on EVERY target row. A uniform
    // error of that size is a SHARED input every target row reads -- the modulation source (temb and the
    // two rows causal_condition splits between), the assembled joint as block 0 receives it, or the block
    // chain -- and all four are internal to dit_velocity below, so the test that has to name the culprit
    // asks for them. When the variable names a directory, the FIRST DiT call of the job writes raw
    // float32 files (temb.f32, nlin.f32, mod.f32, joint_in.f32, block_<l>.f32) in the token-major
    // [rows, C] order the tensors already sit in, which is the order the torch dump's hooks produce.
    // Unset -- the only setting a serving process ever has -- the two pointers below stay null and every
    // dump branch is a single null test outside the compute; the certified routes are untouched.
    const char* trace_dir = std::getenv("INFERNIX_IMAGE_TRACE_DIR");
    if (trace_dir != nullptr && *trace_dir == '\0') { trace_dir = nullptr; }
    bool traced = false;
    auto trace_write = [&](const std::string& name, const std::uint16_t* bits, std::size_t n) {
        std::vector<float> f(n);
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint32_t u = static_cast<std::uint32_t>(bits[i]) << 16;  // BF16 -> FP32 bits
            float v;
            std::memcpy(&v, &u, sizeof(v));
            f[i] = v;
        }
        const std::string path = std::string(trace_dir) + "\\" + name;
        std::FILE* h = std::fopen(path.c_str(), "wb");
        if (h == nullptr) { throw std::runtime_error("trace: cannot open " + path); }
        const std::size_t written = std::fwrite(f.data(), sizeof(float), n, h);
        std::fclose(h);
        if (written != n) { throw std::runtime_error("trace: short write of " + path); }
    };

    // ONE DiT forward: img_in over the [ref+target] latent, the joint [text + image] sequence, the
    // 32-block chain, norm_out + proj_out, then the target tokens' velocity to the host. The text
    // front-end, rope table and extents are parameters because true CFG runs this twice per step with
    // different text (the reference pipeline builds a separate negative rope the same way). `ed` is that
    // pass's layout: the negative pass of an edit carries the same references and its own prompt rows,
    // so it needs its own mask, ids and scatter rows exactly as it needs its own rope table.
    const auto dit_velocity = [&](void* d_txt_p, void* d_rot_p, int tp_p, std::size_t S_p,
                                  const EditArrays& ed) -> T {
        const bool do_trace = trace_dir != nullptr && !traced;   // declared here: the latent trace below
                                                                   // is taken before the blocks run
        Tensor hs_img_v = view(d_hs_img.d, Di, static_cast<int>(all_img));
        ops::linear(view(d_lat.d, static_cast<int>(Cin), static_cast<int>(all_img)), Wimg.w, hs_img_v,
                    stream);
        if (do_trace) {
            // The packed img_in input and its output, BOTH halves. The gate that existed only ever looked
            // at the reference half, so blackout #23's uncorrelated target rows (1.42, the distance two
            // independent tensors sit at) could not say which of the three stages lost them: the upload
            // of init_latent into d_lat, the GEMM's rows, or the scatter's indices. The synchronous null
            // stream copy is ordered after the GEMM on the blocking image stream, exactly as the joint
            // copy below is.
            std::vector<std::uint16_t> hlat(static_cast<std::size_t>(all_img) * Cin);
            cuda_ok(cudaMemcpy(hlat.data(), d_lat.d, hlat.size() * 2, cudaMemcpyDeviceToHost),
                    "trace packed latent");
            trace_write("latent_packed.f32", hlat.data(), hlat.size());
            std::vector<std::uint16_t> himg(static_cast<std::size_t>(all_img) * Di);
            cuda_ok(cudaMemcpy(himg.data(), d_hs_img.d, himg.size() * 2, cudaMemcpyDeviceToHost),
                    "trace img_in");
            trace_write("hs_img.f32", himg.data(), himg.size());
        }

        // assemble the joint token-major buffer (txt_in is stable in d_txt_p; only hs_img changes per
        // step). Text-to-image is the plain [text + image(all_img)] concatenation; the edit route
        // SCATTERS the same two row sets onto the expanded sequence, because its reference tokens belong
        // on the <|image_pad|> slots inside the text rather than behind it. The kernel writes every one
        // of the S_p positions, so no row of d_joint reaches the blocks uninitialised.
        if (ed.scatter_row != nullptr) {
            joint_scatter_u16_kernel<<<static_cast<unsigned>(S_p), 256, 0, stream>>>(
                static_cast<const std::uint16_t*>(d_hs_img.d),
                static_cast<const std::uint16_t*>(d_txt_p), static_cast<const int*>(ed.scatter_row),
                static_cast<const int*>(ed.text_index), static_cast<std::uint16_t*>(d_joint.d), Di);
            cuda_ok(cudaGetLastError(), "joint scatter");
        } else {
            const std::size_t tpB = static_cast<std::size_t>(tp_p) * D * 2, imgB = all_img * D * 2;
            cuda_ok(cudaMemcpy(d_joint.d, d_txt_p, tpB, cudaMemcpyDeviceToDevice), "joint memcpy txt");
            cuda_ok(cudaMemcpy(static_cast<char*>(d_joint.d) + tpB, d_hs_img.d, imgB,
                               cudaMemcpyDeviceToDevice),
                    "joint memcpy img");
        }

        // Taken before the first block overwrites the ping-pong buffers: the joint exactly as block 0
        // receives it (txt_in rows, scattered img_in rows) -- the torch dump hooks the same boundary.
        std::vector<std::uint16_t> host_joint;
        if (do_trace) {
            host_joint.resize(S_p * static_cast<std::size_t>(Di));
            cuda_ok(cudaMemcpy(host_joint.data(), d_joint.d, host_joint.size() * 2,
                               cudaMemcpyDeviceToHost), "trace joint");
        }

        // 32-block chain: d_joint in, ping-pong with d_hb; after an even block count the result is
        // back in d_joint. The nine weights of each block land on the copy stream into one of two
        // device slots; block l+1's copy is issued before block l's compute so the transfer runs
        // while the SM computes (fas 2). Events carry the ordering: copy_done[p] gates compute on
        // slot p, freed[p] gates the next copy into slot p. INFERNIX_IMAGE_OVERLAP=0 disables the
        // lookahead (copy -> wait -> compute, serialized) to isolate the overlap from the pinned/async
        // change. Two blocks are resident during the loop, so the peak rises by ~one block.
        const int Si_p = static_cast<int>(S_p);
        void* hin = d_joint.d;
        void* hout = d_hb.d;
        const std::size_t NB = dit.blocks.size();

        const auto issue_copy = [&](std::size_t l, int p) {
            const auto issue_t0 = std::chrono::steady_clock::now();
            const BlockBytes& cc = cache[l];
            const std::byte* host[9] = {cc.q.h, cc.k.h, cc.v.h, cc.out.h, cc.gate.h, cc.up.h,
                                        cc.down.h, cc.query_norm.h, cc.key_norm.h};
            const bool sample = !cp0_sampled && l == 0;
            if (sample) { cuda_ok(cudaEventRecord(lane.cp0s, lane.stream), "copy timing start"); }
            upload_block_async(lane.stream, lane.slot_p[p], block_plan, host, block_w[p]);
            if (sample) { cuda_ok(cudaEventRecord(lane.cp0e, lane.stream), "copy timing end");
                          cp0_sampled = true; }
            cuda_ok(cudaEventRecord(lane.copy_done[p], lane.stream), "copy done record");
            upload_bytes += cc.q.n + cc.k.n + cc.v.n + cc.out.n + cc.gate.n + cc.up.n + cc.down.n +
                            cc.query_norm.n + cc.key_norm.n;
            issue_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - issue_t0).count();
        };

        if (overlap_prefetch) { // prologue copy of block 0
            cuda_ok(cudaStreamWaitEvent(lane.stream, lane.freed[0], 0), "slot 0 free wait");
            issue_copy(0, 0);
        }
        for (std::size_t l = 0; l < NB; ++l) {
            const int p = static_cast<int>(l & 1U);
            if (!overlap_prefetch) {
                cuda_ok(cudaStreamWaitEvent(lane.stream, lane.freed[p], 0), "slot free wait");
                issue_copy(l, p);
            } else if (l + 1 < NB) { // prefetch the next block into the other slot
                const int pn = static_cast<int>((l + 1) & 1U);
                cuda_ok(cudaStreamWaitEvent(lane.stream, lane.freed[pn], 0), "next slot free wait");
                issue_copy(l + 1, pn);
            }
            cuda_ok(cudaStreamWaitEvent(stream, lane.copy_done[p], 0), "copy done wait");
            Weight* W = block_w[p];
            // The head-norm operands are BF16 Contiguous objects; their device address is the slot
            // base plus that role's offset (Weight::qdata is const, and run_block takes void*).
            auto* slot_base = static_cast<char*>(lane.slot_p[p]);
            // The two trailing arrays are the edit route's layout (see dit_block.h): with them the block
            // takes its modulation row from the target mask and its attention mask from the image block
            // ids instead of one prefix boundary, which is what lets the reference rows behave like the
            // text (t = 0 modulation, strictly causal to the target) while each image block stays
            // internally bidirectional. On the text-to-image route both are null -- the values run_block
            // defaults them to -- so that route's blocks are the certified ones.
            const auto run_t0 = std::chrono::steady_clock::now();
            run_block(hin, hout, W[0], W[1], W[2], W[3], W[5], W[4], W[6],
                      slot_base + block_plan.offset[7], slot_base + block_plan.offset[8],
                      d_mod.d, d_rot_p, d_ones.d, d_zeros.d, ws, Si_p, Di, Hi, Mi, tp_p, eps, stream,
                      ed.target_mask, ed.image_ids);
            run_ms += std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - run_t0).count();
            cuda_ok(cudaEventRecord(lane.freed[p], stream), "slot freed record");
            if (do_trace && (l == 0 || l == 1 || l == 2 || l == 4 || l == 8 || l == 16 || l == 24 ||
                             l + 1 == NB)) {
                std::vector<std::uint16_t> hb(host_joint.size());
                cuda_ok(cudaMemcpy(hb.data(), hout, hb.size() * 2, cudaMemcpyDeviceToHost),
                        "trace block");
                // Two digits, the same names the torch dump uses (block_00_joint_f32.npy): blackout #23
                // wrote block_0.f32 while the test opened block_00.f32, so five of the eight taps were
                // silently never compared.
                trace_write("block_" + (l < 10 ? std::string("0") : std::string()) +
                                std::to_string(l) + ".f32",
                            hb.data(), hb.size());
            }
            ++upload_blocks;
            std::swap(hin, hout);
        }
        void* h_final = hin;

        // norm_out: layer_norm(affine=False) -> adaln_scale(scale-only) -> proj_out.
        Tensor hfinal_v = view(h_final, Di, Si_p), ln_v = view(d_ln.d, Di, Si_p);
        ops::layer_norm(hfinal_v, view(d_ones.d, Di, 1), view(d_zeros.d, Di, 1), eps, ln_v, stream);
        Tensor norm_out_v = view(d_norm_out.d, Di, Si_p);
        if (ed.target_mask != nullptr) {
            // The same target mask the blocks modulated with: the reference's final norm is
            // norm_out(joint_hidden_states, temb, modulation_mask) with that mask, so the non-target
            // rows -- text AND the reference image -- read the t = 0 row of the [D,2] table while only
            // the target block reads the sampled one. Its non-target set is not a prefix, which is
            // exactly why the prefix form below cannot express it.
            ops::adaln_scale_masked(ln_v, nlin_v, 0, Tensor(ed.target_mask, DType::U8, {Si_p, 1, 1, 1}),
                                    norm_out_v, stream);
        } else {
            ops::adaln_scale(ln_v, nlin_v, 0, tp_p, norm_out_v, stream);
        }
        Tensor sample_v = view(d_sample.d, static_cast<int>(Cin), Si_p);
        ops::linear(norm_out_v, Wproj.w, sample_v, stream);
        const auto drain_t0 = std::chrono::steady_clock::now();
        cuda_ok(cudaStreamSynchronize(stream), "DiT step did not complete");
        drain_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - drain_t0).count();

        if (do_trace) {
            // The step is synchronized, so these reads see finished work. Row order is the token-major
            // order the buffers already hold: temb/nlin carry the sampled row then the t=0 row, mod the
            // same two rows of the shared 4D modulation, joint_in the S assembled positions.
            traced = true;
            std::vector<std::uint16_t> h2(s2);
            cuda_ok(cudaMemcpy(h2.data(), d_temb.d, s2 * 2, cudaMemcpyDeviceToHost), "trace temb");
            trace_write("temb.f32", h2.data(), s2);
            cuda_ok(cudaMemcpy(h2.data(), d_nlin.d, s2 * 2, cudaMemcpyDeviceToHost), "trace nlin");
            trace_write("nlin.f32", h2.data(), s2);
            const std::size_t nmod = 4 * s2;
            std::vector<std::uint16_t> hm(nmod);
            cuda_ok(cudaMemcpy(hm.data(), d_mod.d, nmod * 2, cudaMemcpyDeviceToHost), "trace mod");
            trace_write("mod.f32", hm.data(), nmod);
            trace_write("joint_in.f32", host_joint.data(), host_joint.size());
            // the velocity head's input: layer_norm + masked adaln_scale, before proj_out
            std::vector<std::uint16_t> hnoss(S_p * static_cast<std::size_t>(Di));
            cuda_ok(cudaMemcpy(hnoss.data(), d_norm_out.d, hnoss.size() * 2, cudaMemcpyDeviceToHost),
                    "trace norm_out");
            trace_write("norm_out.f32", hnoss.data(), hnoss.size());
        }

        // noise_pred = the target image tokens (last img_tokens) of the [S,Cin] velocity, token-major:
        // the reference block's velocity exists in the [S,Cin] output but is discarded (it is constant).
        // The edit route's target really is the LAST img_tokens positions of the joint sequence (the
        // pipeline slices noise_pred[:, -latents.size(1):]), while the concatenated route addresses it
        // behind the text prefix and the reference block.
        const std::size_t noise_off =
            (ed.scatter_row != nullptr ? S_p - img_tokens : static_cast<std::size_t>(tp_p) + ref_tokens) *
            Cin * 2;
        std::vector<std::uint16_t> noise_bits(img_tokens * Cin);
        cuda_ok(cudaMemcpy(noise_bits.data(), static_cast<char*>(d_sample.d) + noise_off,
                           noise_bits.size() * 2, cudaMemcpyDeviceToHost), "velocity D2H");
        return from_bits(noise_bits);
    };

    // ---- the flow-match denoise loop ----
    const auto loop_t0 = std::chrono::steady_clock::now();
    // The lane opens its own stall window here and nowhere earlier. From this line on, a step is overdue
    // and a job that stops reporting has wedged with the interlude still holding the yielded VRAM; before
    // it, the same silence is the prompt enhancer's sidecar call, the weight upload or the text tower
    // doing legitimate work with no DiT unit to report. serve/http_transport.h's ticker is the only reader
    // of this, and it measures nothing until it is armed.
    if (progress) {
        progress->arm();
    }
    const std::size_t n_steps = inputs.timesteps.size();
    for (std::size_t i = 0; i < n_steps; ++i) {
        const double sigma = inputs.sigmas[i], sigma_next = inputs.sigmas[i + 1];
        const float model_input_t = static_cast<float>(inputs.timesteps[i] / 1000.0);

        // timestep embedding -> temb -> modulation + nlin (all depend on t, recomputed each step)
        const std::vector<float> tproj = temporal_timesteps({model_input_t, 0.0F}, td, kTimeFactor);
        { const auto bits = bits_of(tproj); h2d(d_tproj.d, bits.data(), bits.size() * 2); }
        Tensor tproj_v = view(d_tproj.d, static_cast<int>(td), 2), temb_a_v = view(d_temb_a.d, Di, 2);
        ops::linear(tproj_v, Wtl1.w, temb_a_v, stream);
        Tensor temb_a_silu_v = view(d_temb_a_silu.d, Di, 2);
        ops::silu_mul(temb_a_v, view(d_ones.d, Di, 2), temb_a_silu_v, stream);
        Tensor temb_v = view(d_temb.d, Di, 2);
        ops::linear(temb_a_silu_v, Wtl2.w, temb_v, stream);
        Tensor temb_silu_v = view(d_temb_silu.d, Di, 2);
        ops::silu_mul(temb_v, view(d_ones.d, Di, 2), temb_silu_v, stream);
        Tensor mod_v = view(d_mod.d, 4 * Di, 2);
        ops::linear(temb_silu_v, Wmod.w, mod_v, stream);
        ops::linear(temb_silu_v, Wnolin.w, nlin_v, stream);

        T noise_f = dit_velocity(d_txt.d, drot.d, tp_i, S, edit_pos);
        if (use_cfg) {
            const T noise_neg = dit_velocity(d_txt_neg.d, drot_neg.d, static_cast<int>(tp_neg), S_neg,
                                             neg_edit ? edit_neg : EditArrays{});
            // neg + scale * (cond - neg), as the reference's true_cfg branch. Its model_output is
            // BF16, so the steered velocity is rounded to BF16 here instead of carried in float.
            T steered(noise_f.size());
            for (std::size_t p = 0; p < steered.size(); ++p) {
                steered[p] = static_cast<float>(
                    static_cast<double>(noise_neg[p]) +
                    static_cast<double>(inputs.true_cfg_scale) *
                        (static_cast<double>(noise_f[p]) - static_cast<double>(noise_neg[p])));
            }
            noise_f = from_bits(bits_of(steered));
        }

        // scheduler: new_lat = lat + (sigma_next - sigma) * noise, rounded to bf16, back to
        // d_latent (the reference upcasts to f32, steps, casts back to bf16).
        std::vector<std::uint16_t> lat_bits(img_tokens * Cin);
        cuda_ok(cudaMemcpy(lat_bits.data(), d_latent, lat_bits.size() * 2, cudaMemcpyDeviceToHost),
                "latent D2H");
        const T lat_f = from_bits(lat_bits);
        T new_lat(img_tokens * Cin);
        const double ds = sigma_next - sigma;
        for (std::size_t p = 0; p < new_lat.size(); ++p) {
            new_lat[p] = static_cast<float>(static_cast<double>(lat_f[p]) + ds * static_cast<double>(noise_f[p]));
        }
        { const auto bits = bits_of(new_lat); h2d(d_latent, bits.data(), bits.size() * 2); }
        cuda_ok(cudaStreamSynchronize(stream), "scheduler upload did not complete");
        step(i + 1);
    }

    log_mem("DiT loop done");
    if (log_line) {
        // The loop wall is the honest total; the copy estimate is one block's transfer time (a device
        // event pair around the first block's H2D on the copy stream) scaled over the uniform block
        // count. asyncEngineCount/deviceOverlap say whether copy+compute overlap is even possible on
        // this GPU -- if overlap is on yet the loop wall does not fall vs a serialized run, the copy
        // is not actually hiding behind compute and that is reported rather than dressed as a win.
        const double loop_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - loop_t0).count();
        double copy_ms = 0.0;
        if (cp0_sampled) {
            float ms = 0.0F;
            // The transfer time of ONE block (the first H2D on the copy stream, so cold and
            // representative of the worst per-block copy). Reported as-is, NOT scaled: the loop-wall
            // reduction vs the §8 baseline is what shows the copy is hidden behind compute.
            if (cudaEventSynchronize(lane.cp0e) == cudaSuccess &&
                cudaEventElapsedTime(&ms, lane.cp0s, lane.cp0e) == cudaSuccess) {
                copy_ms = static_cast<double>(ms);
            }
        }
        // asyncEngineCount is the number of independent copy engines: >= 1 means an H2D on the copy
        // stream can run concurrently with the SM compute. (CUDA 13 dropped cudaDeviceProp's
        // deviceOverlap flag; asyncEngineCount is the surviving copy-overlap signal.)
        static int s_async_engine = -1;
        if (s_async_engine < 0) {
            cudaDeviceProp prop{};
            s_async_engine = (cudaGetDeviceProperties(&prop, stream_scope.device()) == cudaSuccess)
                                 ? prop.asyncEngineCount
                                 : 0;
        }
        char loopb[32], copyb[32], fillb[32], issueb[32], runb[32], drainb[32];
        std::snprintf(loopb, sizeof(loopb), "%.0f", loop_ms);
        std::snprintf(copyb, sizeof(copyb), "%.0f", copy_ms);
        std::snprintf(fillb, sizeof(fillb), "%.0f", fill_ms);
        std::snprintf(issueb, sizeof(issueb), "%.0f", issue_ms);
        std::snprintf(runb, sizeof(runb), "%.0f", run_ms);
        std::snprintf(drainb, sizeof(drainb), "%.0f", drain_ms);
        log_line("image job: timing | block uploads " + std::to_string(upload_blocks) +
                 " x 9 objects, bytes " + std::to_string(upload_bytes / (1024 * 1024)) +
                 " MiB, loop wall " + loopb + " ms, block0 copy " + copyb + " ms, host cache fill " +
                 fillb + " ms, copy enqueue " + issueb + " ms, compute enqueue " + runb +
                 " ms, step drain " + drainb + " ms (" +
                 std::string(overlap_prefetch ? "overlap" : "serialized") + ", asyncEngineCount " +
                 std::to_string(s_async_engine) + ", host cache unpinned " +
                 std::to_string(unpinned_cache_objects().load()) + " objects" +
                 // The three quantities of the host cache (image_device_util.h's
                 // HostCacheAccounting): a cache whose pinned bytes reach the required bytes, with
                 // no pageable object, is the condition the copy stream overlaps the DiT math.
                 ", pinned " + std::to_string(host_cache_accounting().pinned_bytes / (1024 * 1024)) +
                 " MiB, pageable " + std::to_string(host_cache_accounting().pageable_bytes / (1024 * 1024)) +
                 " MiB of " + std::to_string(host_cache_accounting().required_bytes / (1024 * 1024)) +
                 " MiB needed, objects " + std::to_string(host_cache_accounting().pinned_objects) +
                 "/" + std::to_string(host_cache_accounting().objects) +
                 (host_cache_accounting().complete() ? ", complete" : ", INCOMPLETE") + ")");
    }
    // ---- the VAE decode of the final latent ----
    // unpack [img_tokens,Cin] token-major (token h*Wl+w, feature c) -> [Cin,Hl,Wl] channel-major,
    // denormalize with the VAE latents mean/std.
    std::vector<std::uint16_t> lat_bits(img_tokens * Cin);
    cuda_ok(cudaMemcpy(lat_bits.data(), d_latent, lat_bits.size() * 2, cudaMemcpyDeviceToHost), "final latent D2H");
    out.latent = lat_bits;
    const T lat_got = from_bits(lat_bits);
    T vae_in(Cin * Hl * Wl);
    for (std::size_t c = 0; c < Cin; ++c) {
        for (std::size_t h = 0; h < Hl; ++h) {
            for (std::size_t w = 0; w < Wl; ++w) {
                const double u = static_cast<double>(lat_got[(h * Wl + w) * Cin + c]);
                vae_in[c * (Hl * Wl) + h * Wl + w] =
                    static_cast<float>(u * static_cast<double>(inputs.latents_std[c]) +
                                       static_cast<double>(inputs.latents_mean[c]));
            }
        }
    }
    Buf d_vae;
    {
        const auto bits = bits_of(vae_in);
        d_vae.alloc(bits.size() * 2);
        h2d(d_vae.d, bits.data(), bits.size() * 2);
    }

    // VAE device decode. All primitives/scratch management live in the shared VaeGraph (also used
    // by encode_reference_image, #75).
    VaeGraph vg{reader, vae, stream};
    // The handover (Task 3): the bytes the admission priced and the drot site took become the decode's
    // widest plane, so the job pays for the planes it writes and the early take is a reservation, not a
    // hoard. The graph owns them from the claim on -- it moves d_peak into its scratch and retires the plane
    // when its last consumer is enqueued -- and this scope frees them only if no site ever claimed them.
    vg.offer_peak_reservation(peak_res, d_peak);

    // run the decode: [Cin,Hl,Wl] -> post_quant -> conv_in -> mid -> the artifact's up chain -> norm_out ->
    // conv_out.
    //
    // Every channel width below is a field of the topology the binding read from the artifact's own "vae"
    // component document and verified against the bound weights (check_vae_topology, image_weights.cpp) --
    // the same object the VRAM ledger charged (image_device_need.h), so a stage's width can no longer be
    // 1152 here and something else there, and a VAE of another geometry decodes at the widths its own
    // checkpoint declares. The 1152-channel deepest level, its halving to 144 and the 4-channel conv_out
    // were the literals this replaced; they are the shipped artifact's declaration, read through
    // read_vae_topology (tests/convert/fixtures/qwen_image_vae_config.json carries the same document the
    // live artifact packs, which is what the host gate checks). What stays code-owned is what THIS build
    // runs and the artifact is only allowed to CONFIRM: the per-block resnet count, the single mid-block
    // attention, the doubling pattern, and dupup3d's shortcut factor (kQwenImageVaeUpBlockTemporal, whose
    // encoder-side claim the reader verified against the artifact's "temperal_downsample").
    const int mid_channels = static_cast<int>(topo.mid_stage.channels_out);
    const int final_in     = static_cast<int>(topo.up_stages.back().channels_out);
    const int final_out    = static_cast<int>(topo.final_channels) - final_in;
    const int Hli          = static_cast<int>(Hl), Wli = static_cast<int>(Wl);
    int Hh = Hli, Ww = Wli;
    void* vx = d_vae.d; // [Cin,Hl,Wl] channel-major
    {
        // post_quant_conv is a linear on the token-major view (the qualified bridge: transpose to
        // [P,C], linear, transpose back). Cin is the DiT's latent plane, which the guard above proved is
        // the very plane the artifact's z_dim says post_quant_conv takes.
        void* xt = vg.alloc(Cin * (Hl * Wl) * 2);
        vg.xT(vx, xt, static_cast<int>(Cin), static_cast<int>(Hl * Wl));
        d_vae.retire(stream);
        void* x1t = vg.alloc(Cin * (Hl * Wl) * 2);
        Tensor x1t_v = view(x1t, static_cast<int>(Cin), static_cast<int>(Hl * Wl));
        ops::linear(view(xt, static_cast<int>(Cin), static_cast<int>(Hl * Wl)), vg.dl("vae/post_quant_conv.weight"),
                    x1t_v, stream);
        vg.retire(xt);
        ops::add_bias(vg.d3("vae/post_quant_conv.bias", static_cast<int>(Cin), 1, 1, 1), x1t_v, stream);
        void* x1 = vg.alloc(Cin * (Hl * Wl) * 2);
        vg.xT(x1t, x1, static_cast<int>(Hl * Wl), static_cast<int>(Cin));
        vg.retire(x1t);
        vx = x1;
        void* x2 = vg.alloc(static_cast<std::size_t>(mid_channels) * Hl * Wl * 2);
        Tensor x2_v = view(x2, mid_channels, Hli, Wli);
        ops::conv2d(view(x1, static_cast<int>(Cin), Hli, Wli),
                    vg.d3("vae/decoder.conv_in.weight", mid_channels, static_cast<int>(Cin), 3, 3),
                    vg.d3("vae/decoder.conv_in.bias", mid_channels, 1, 1, 1), nullptr, x2_v, stream);
        vg.retire(x1);
        vx = x2;
        // The mid block: the route's one spatial attention, between the resnets, at the deepest level's
        // width -- the number of resnets is the chain fact the reader verified the artifact's
        // "num_res_blocks" against.
        vx = vg.dresnet(vx, mid_channels, mid_channels, Hli, Wli, "vae/decoder.mid_block.resnets.0.", false,
                        true);
        vx = vg.att(vx, mid_channels, "vae/decoder.mid_block.attentions.0.", Hli, Wli);
        for (std::uint32_t r = 1; r < kQwenImageVaeMidBlockResnets; ++r) {
            vx = vg.dresnet(vx, mid_channels, mid_channels, Hli, Wli,
                            "vae/decoder.mid_block.resnets." + std::to_string(r) + ".", false, true);
        }
        for (std::size_t b = 0; b < topo.up_stages.size(); ++b) {
            const infernix::image::VaeStage& stage = topo.up_stages[b];
            const std::string pre = "vae/decoder.up_blocks." + std::to_string(b) + ".";
            vx = vg.dup_up(vx, static_cast<int>(stage.channels_in), static_cast<int>(stage.channels_out), Hh,
                           Ww, kQwenImageVaeUpBlockTemporal[b], stage.doubles_side, pre);
            if (stage.doubles_side) { Hh *= 2; Ww *= 2; }
        }
        // norm_out normalizes and conv_out convolves at the shallowest level's width, writing the RGBA the
        // route hands back: both are the topology's, and the graph charges the same planes the ledger
        // enumerated for them.
        void* n = vg.drms(vx, final_in, Hh * Ww, "vae/decoder.norm_out.gamma");
        vg.retire(vx);
        Tensor n_flat = view(n, final_in, Hh * Ww);
        ops::silu(n_flat, stream);
        void* fin = vg.alloc(static_cast<std::size_t>(final_out) * static_cast<std::size_t>(Hh) * Ww * 2);
        Tensor fin_v = view(fin, final_out, Hh, Ww);
        ops::conv2d(view(n, final_in, Hh, Ww), vg.d3("vae/decoder.conv_out.weight", final_out, final_in, 3, 3),
                    vg.d3("vae/decoder.conv_out.bias", final_out, 1, 1, 1), nullptr, fin_v, stream);
        vg.retire(n);
        cuda_ok(cudaStreamSynchronize(stream), "VAE decode did not complete");
        log_mem("VAE decode done");
        step(progress_units);
        const std::size_t fout = static_cast<std::size_t>(final_out) * static_cast<std::size_t>(Hh) * Ww;
        std::vector<std::uint16_t> fin_bits(fout);
        cuda_ok(cudaMemcpy(fin_bits.data(), fin, fout * 2, cudaMemcpyDeviceToHost), "image D2H");
        vg.retire(fin);
        // Every plane the decode allocated now exists, so the reservation is accounted for: it was handed to
        // the plane of its size, and no plane of this graph is bigger than the bytes the admission booked.
        // A refusal here is a ledger arm that drifted under a site, and it arrives as a failed job, not as the
        // deployed late cudaMallocAsync.
        vg.require_peak_reservation_accounted();
        publish_peak_claim(peak_res);  // the claim the decode left, for the cert's check
        out.channels = from_bits(fin_bits);
        for (auto& v : out.channels) v = std::max(-1.0F, std::min(1.0F, v));
    }
    out.height = static_cast<std::uint32_t>(Hh);
    out.width  = static_cast<std::uint32_t>(Ww);
    return out; // every image allocation is freed with this scope
}

// #75 reference-image encode: the same VAE's ENCODER as the exact mirror of the qualified decode.
// Image path = pure 2D (a fresh feat_cache makes every time_conv take its first-call skip, so the
// time weights never run); CausalConv3d degenerates to the qualified symmetric pad-1 conv2d. Chain
// per the reference Encoder3d: conv_in 4->96; five ResidualDownBlocks dims [96,96,192,384,768,768]
// (each: 2 resnets on the main path, and for the first four a stride-2 resample conv on the resnet
// output PLUS AvgDown3D of the BLOCK INPUT, factor_t = 1 for b0 and 2 for b1-b3; b4 has no
// downsample and its factor-1 avg_shortcut is the identity, so it is a plain +input); mid block
// resnet -> full single-head attention C=768 -> resnet; norm_out + silu + conv_out 768->128;
// quant_conv as a token-major linear; the argmax sample is the first 64 channels; per-channel
// (x-mean)/std in the BF16 operation order; the token-major [P,128] slice IS the packed layout.
EncodedReference encode_reference_image(artifact::Reader& reader, const VaeWeights& vae,
                                        const ReferenceEncodeInputs& in, cudaStream_t stream) {
    ImageStreamScope stream_scope(stream);
    const std::uint32_t H = in.height_px, W = in.width_px;
    // The same artifact-owned geometry the decode runs from, and the same reason it is checked: this
    // route samples the first `latent_channels` of quant_conv's [mean | logvar] pair and normalizes each
    // plane by the caller's statistics, so the plane width, the statistics pair and the pixels per latent
    // row all have to be what the bound artifact declares -- and the pair the route allocates has to be
    // twice the plane it samples, or the slice reads past the tensor. What stays the route's own literal
    // is the encoder's per-block channel list (96/192/384/768) and the quant_conv/conv_out width it
    // writes: the published VaeTopology describes the DECODER, which is what the ledger and the decode
    // graph share, and the encoder's geometry is not a claim the image route adopts (disclosed). That
    // literal lives where it is bound, in image_weights.cpp's bind_image_vae under the marker
    // "RETAINED COMPILED LITERAL", which says the same thing at the other end of this route.
    const infernix::image::VaeTopology& topo = vae.topology;
    constexpr std::size_t kEncoderLatentRows = 128; // [mean | logvar]: twice the plane this route samples
    if (topo.latent_channels == 0 || topo.spatial_downscale == 0 || topo.denorm_elements == 0 ||
        topo.denorm_elements != topo.latent_channels || topo.weight_resident_bytes == 0 ||
        static_cast<std::size_t>(topo.latent_channels) * 2ULL != kEncoderLatentRows) {
        throw std::runtime_error("reference encode: the bound VAE topology does not describe the latent "
                                 "plane this route samples");
    }
    if (H == 0 || W == 0 || H % topo.spatial_downscale || W % topo.spatial_downscale ||
        in.pixels.size() != static_cast<std::size_t>(kImageOutputChannels) * H * W ||
        in.latents_mean.size() != topo.denorm_elements || in.latents_std.size() != topo.denorm_elements) {
        throw std::runtime_error("reference encode: image size must be a positive multiple of the VAE's "
                                 "spatial downscale, with [4,H,W] pixels and one latent statistics pair per "
                                 "declared latent channel");
    }
    int Hs = static_cast<int>(H), Ws = static_cast<int>(W);
    VaeGraph vg{reader, vae, stream};

    // Debug (#75): INFERNIX_VAE_STAGE_STATS prints each stage's magnitude so an encoder-stage
    // defect is localized from one device run. Inert unless the variable is set.
    const bool stage_stats = std::getenv("INFERNIX_VAE_STAGE_STATS") != nullptr;
    auto stats = [&](const char* tag, void* p, std::size_t n) {
        if (!stage_stats) { return; }
        cuda_ok(cudaStreamSynchronize(stream), "stage stats sync");
        std::vector<std::uint16_t> bits(n);
        cuda_ok(cudaMemcpy(bits.data(), p, n * 2, cudaMemcpyDeviceToHost), "stage stats D2H");
        double sum = 0.0, mx = 0.0;
        for (const std::uint16_t b : bits) {
            const double v = from_bf16(b);
            sum += v * v;
            mx = std::max(mx, std::fabs(v));
        }
        std::printf("VAESTAGE %s n=%zu rms=%.6g absmax=%.6g\n", tag, n,
                    n ? std::sqrt(sum / static_cast<double>(n)) : 0.0, mx);
        std::fflush(stdout);
    };

    Buf d_img;
    {
        const auto bits = bits_of(in.pixels);
        d_img.alloc(bits.size() * 2);
        h2d(d_img.d, bits.data(), bits.size() * 2);
    }
    void* x = d_img.d; // [4,H,W] channel-major BF16
    {
        void* xc = vg.alloc(96ULL * Hs * Ws * 2);
        Tensor xc_v = view(xc, 96, Hs, Ws);
        ops::conv2d(view(x, 4, Hs, Ws), vg.d3("vae/encoder.conv_in.weight", 96, 4, 3, 3),
                    vg.d3("vae/encoder.conv_in.bias", 96, 1, 1, 1), nullptr, xc_v, stream);
        stats("conv_in", xc, 96ULL * Hs * Ws);
        d_img.retire(stream);
        x = xc;
    }

    static constexpr int kCin[5] = {96, 96, 192, 384, 768}, kCout[5] = {96, 192, 384, 768, 768};
    for (int b = 0; b < 5; ++b) {
        const std::string pre = "vae/encoder.down_blocks." + std::to_string(b) + ".";
        const int ci = kCin[b], co = kCout[b];
        void* block_in = x; // the avg_shortcut re-reads it after the resnets -> owns_input=false
        void* r = vg.dresnet(block_in, ci, co, Hs, Ws, pre + "resnets.0.", ci != co, false);
        r = vg.dresnet(r, co, co, Hs, Ws, pre + "resnets.1.", false, true);
        if (b < 4) {
            const int H2 = Hs / 2, W2 = Ws / 2; // even extents: stride-2 floor formula == /2 here
            void* cs = vg.alloc(static_cast<std::size_t>(co) * H2 * W2 * 2);
            Tensor cs_v = view(cs, co, H2, W2);
            ops::conv2d_stride2(view(r, co, Hs, Ws),
                                vg.d3(pre + "downsampler.resample.1.weight", co, co, 3, 3),
                                vg.d3(pre + "downsampler.resample.1.bias", co, 1, 1, 1), cs_v, stream);
            stats((pre + "resample").c_str(), cs, static_cast<std::size_t>(co) * H2 * W2);
            vg.retire(r);
            void* av = vg.alloc(static_cast<std::size_t>(co) * H2 * W2 * 2);
            Tensor av_v = view(av, co, H2, W2);
            ops::avg_down(view(block_in, ci, Hs, Ws), b == 0 ? 1 : 2, av_v, stream);
            stats((pre + "avg_shortcut").c_str(), av, static_cast<std::size_t>(co) * H2 * W2);
            void* x2 = vg.alloc(static_cast<std::size_t>(co) * H2 * W2 * 2);
            Tensor x2_v = view(x2, co, H2, W2);
            ops::add(view(cs, co, H2, W2), view(av, co, H2, W2), x2_v, stream);
            stats((pre + "out").c_str(), x2, static_cast<std::size_t>(co) * H2 * W2);
            vg.retire(cs);
            vg.retire(av);
            vg.retire(block_in);
            x = x2;
            Hs = H2;
            Ws = W2;
        } else {
            // b4: downsampler absent, avg_shortcut = identity(factor 1) -> plain + block input.
            void* x2 = vg.alloc(static_cast<std::size_t>(co) * Hs * Ws * 2);
            Tensor x2_v = view(x2, co, Hs, Ws);
            ops::add(view(r, co, Hs, Ws), view(block_in, ci, Hs, Ws), x2_v, stream);
            stats("down_4.out", x2, static_cast<std::size_t>(co) * Hs * Ws);
            vg.retire(r);
            vg.retire(block_in);
            x = x2;
        }
    }

    x = vg.dresnet(x, 768, 768, Hs, Ws, "vae/encoder.mid_block.resnets.0.", false, true);
    stats("mid_resnets.0", x, 768ULL * Hs * Ws);
    x = vg.att(x, 768, "vae/encoder.mid_block.attentions.0.", Hs, Ws);
    stats("mid_attn", x, 768ULL * Hs * Ws);
    x = vg.dresnet(x, 768, 768, Hs, Ws, "vae/encoder.mid_block.resnets.1.", false, true);
    stats("mid", x, 768ULL * Hs * Ws);

    void* n = vg.drms(x, 768, Hs * Ws, "vae/encoder.norm_out.gamma");
    vg.retire(x);
    Tensor n_flat = view(n, 768, Hs * Ws);
    ops::silu(n_flat, stream);
    stats("norm_out_silu", n, 768ULL * Hs * Ws);
    void* z = vg.alloc(128ULL * Hs * Ws * 2);
    Tensor z_v = view(z, 128, Hs, Ws);
    ops::conv2d(view(n, 768, Hs, Ws), vg.d3("vae/encoder.conv_out.weight", 128, 768, 3, 3),
                vg.d3("vae/encoder.conv_out.bias", 128, 1, 1, 1), nullptr, z_v, stream);
    stats("conv_out", z, 128ULL * Hs * Ws);
    vg.retire(n);

    // quant_conv is a 1x1 conv = the token-major linear bridge; stay token-major [P,128] so the
    // first-64-channel mode slice is exactly the packed [tokens,64] the DiT consumes.
    const int P = Hs * Ws;
    void* qt = vg.alloc(static_cast<std::size_t>(P) * 128 * 2);
    vg.xT(z, qt, 128, P);
    vg.retire(z);
    void* qo = vg.alloc(static_cast<std::size_t>(P) * 128 * 2);
    Tensor qo_v = view(qo, 128, P);
    ops::linear(view(qt, 128, P), vg.dl("vae/quant_conv.weight"), qo_v, stream);
    vg.retire(qt);
    ops::add_bias(vg.d3("vae/quant_conv.bias", 128, 1, 1, 1), qo_v, stream);
    stats("quant_conv", qo, static_cast<std::size_t>(P) * 128);
    cuda_ok(cudaStreamSynchronize(stream), "reference encode did not complete");
    std::vector<std::uint16_t> qbits(static_cast<std::size_t>(P) * 128);
    cuda_ok(cudaMemcpy(qbits.data(), qo, qbits.size() * 2, cudaMemcpyDeviceToHost), "reference latent D2H");
    vg.retire(qo);

    EncodedReference out;
    out.height_lat = static_cast<std::uint32_t>(Hs);
    out.width_lat  = static_cast<std::uint32_t>(Ws);
    // mode sample = the first `latent_channels` of the [mean | logvar] pair -- the artifact's own plane
    // width, which the guard above proved is exactly half of what quant_conv writes -- normalized in the
    // reference's BF16 operation order: bf16(x - mean) then bf16(that / std), x already the represented
    // BF16 value. The statistics pair is the caller's, already length-checked against denorm_elements.
    const int latent_planes = static_cast<int>(topo.latent_channels);
    out.latents.resize(static_cast<std::size_t>(P) * latent_planes);
    for (int t = 0; t < P; ++t) {
        for (int c = 0; c < latent_planes; ++c) {
            const std::uint16_t raw = qbits[static_cast<std::size_t>(t) * kEncoderLatentRows + c];
            const float d = from_bf16(to_bf16(from_bf16(raw) - in.latents_mean[c]));
            out.latents[static_cast<std::size_t>(t) * latent_planes + c] = to_bf16(d / in.latents_std[c]);
        }
    }
    if (stage_stats) {
        double sum = 0.0, mx = 0.0;
        for (const std::uint16_t b : out.latents) {
            const double v = from_bf16(b);
            sum += v * v;
            mx = std::max(mx, std::fabs(v));
        }
        std::printf("VAESTAGE packed n=%zu rms=%.6g absmax=%.6g\n", out.latents.size(),
                    std::sqrt(sum / static_cast<double>(out.latents.size())), mx);
        std::fflush(stdout);
    }
    return out; // every reference-encode allocation is freed with this scope
}

} // namespace infernix::models::qwen_image

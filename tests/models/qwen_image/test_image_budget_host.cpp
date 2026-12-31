// Coexistence-feasibility bound for the Qwen-Image-2.1 DiT image lane, measured through the PRODUCTION
// admission ledger (task #13 step-4 admission).
//
// WHAT THIS SUITE CALLS, and what it compares, stated because the file used to be arithmetic on its own
// literals -- a row printed a number this file computed from constants this file declares, so no change
// to the engine could move it. It now calls the production budget code the file is named for:
//   * infernix::models::qwen_image::image_device_need (src/models/qwen_image/image_device_need.h) --
//     the one function the serving layer asks for before the LLM yields any VRAM, and the number a job
//     is refused on. Every row builds an ImageDeviceNeedRequest from the production VaeTopology (the
//     committed artifact document, through read_vae_topology) and the production ResidentLedger (the
//     fixture the resident-ledger suite uses), and reads need.dit_activations, need.rope_and_tables,
//     need.resident_weights, need.vae_peak and need.total() out of the ledger.
//   * infernix::models::qwen_image::image_block_bytes (same header) for the streamed block's device
//     bytes, and qi::kImageResidentBlocks for how many slots the shipped route keeps resident.
//   * infernix::models::qwen_image::ImageGeometry::derive for the canvas -> latent token count, so the
//     token count the schedule and the ledger both key on is the production one.
// The assertions are then of two kinds, and both are listed so neither is mistaken for the other:
//   (A) NEVER UNDER-PRICE, TERM BY TERM: the ledger's dit_activations must be >= this file's
//       INDEPENDENT model of the block run's activation workspace -- the 16 [S,D] + 3 [S,MLP] BF16
//       buffers enumerated in test_image_depth_fp8_prod_cuda.cu plus the [2,4D] modulation table, which
//       the ledger prices inside that same term (its time-embedder group) -- AND its rope_and_tables
//       must be >= the model of the rope side alone (the [S,128] rotary table, 256 bytes a row, plus the
//       affine ones/zeros). The gate is per term, not on the sum: measured, a summed gate stayed green
//       at every row with the rotary table priced at 1 byte a row instead of 256, because the three
//       [S,MLP] planes dominate any total. A ledger term that lost a plane, a scale plane or a rope row
//       -- the exact defect class this header has a written history of -- fails here, naming the term.
//   (B) THE COEXISTENCE CONSTRAINT, an EXTERNAL figure, not an implementation mirror: the lane's
//       per-step footprint (production's own terms, above) plus the resident block slots production
//       prices, at the block bytes production computes, must fit inside ONE increment-2 yield. That
//       bound -- 8192 MiB -- is MEASURED, from the yield test's own log (image_yield_test.out.log), and
//       is a property of the scheduler on this machine, not of this file.
//
// WHAT IS NOT COMPARED HERE, and where it lives: the serving layer's admission gate is
// `available >= need + kInterludeMarginBytes + fit.headroom_bytes`
// (src/serve/image_generation_service.cpp:1036), and `need` there is `need.total()` -- the full
// admission price, whose resident half is the 3072 MiB-scale weight account and whose decode half is
// the widest VAE plane. total() is PRINTED per row below, and it is deliberately NOT gated against the
// single-yield bound: at the large canvases the full price exceeds one yield by construction, which is
// why the serving layer walks the canvas down (the p30/p31 walk) and why the single-yield premise is a
// statement about the lane's transient per-step bytes, not about the whole admission. The rows the
// single yield is promised to cover are the per-step terms, and they are the rows gated. The measured
// high-water of the real jobs against this model is the on-device cert's contract
// (infernix_image_need_ledger_real_test), which cannot run in a host process; the certified rows and
// their measured peaks are that suite's, not this one's.
//
// Pure published-dimension arithmetic + the production ledger: no oracle .npy, no artifact, no GPU, no
// server. Always runs.

#include "models/qwen_image/image_device_need.h"
#include "vae_topology_fixture.h"

#include <cstdint>
#include <cstdio>
#include <exception>

namespace qi = infernix::models::qwen_image;
namespace tq = infernix::tests::qwen_image;

namespace {

constexpr std::uint64_t D = 4096;        // hidden size
constexpr std::uint64_t MLP = 12288;     // mlp inner dim per block
constexpr std::uint64_t CIN = 64;        // the packed latent width (z_dim 64)
constexpr std::uint64_t BF16 = 2;
constexpr std::uint64_t FP8 = 1;
constexpr std::uint64_t ALIGN = 256;     // RowScale code->scale pad (matches the converter/framing)

std::uint64_t align_up256(std::uint64_t v) { return (v + (ALIGN - 1)) & ~(ALIGN - 1); }

// Device bytes held for one row-scaled FP8 E4M3 [n,k] weight: codes, pad-to-256, then n BF16 row scales.
std::uint64_t fp8_weight_bytes(std::uint64_t n, std::uint64_t k) {
    const std::uint64_t codes = n * k;
    return align_up256(codes) + n * BF16;
}

// One DiT block's seven FP8 projections resident at once (single-streamed-block device weight cost).
std::uint64_t one_block_weight_bytes() {
    std::uint64_t b = 0;
    b += 4 * fp8_weight_bytes(D, D);            // attention q, k, v, out
    b += 2 * fp8_weight_bytes(MLP, D);          // mlp proj, gate
    b += fp8_weight_bytes(D, MLP);              // mlp out
    return b;
}

// Activation workspace for S image+text tokens: the 16 S*D and 3 S*MLP BF16 buffers of the block run.
std::uint64_t workspace_bytes(std::uint64_t S) {
    return (16 * S * D + 3 * S * MLP) * BF16;
}

// The modulation table [2,4D], BF16 -- which the ledger prices inside its ACTIVATION term (the
// time-embedder group's d_mod buffer, image_device_need.h), so it joins the activation side below
// rather than the table side, and the two sides of the gate stay comparable.
std::uint64_t modulation_bytes() {
    return 2ULL * 4ULL * D * BF16;
}

// The per-run rope/affine tables: the rotary [S,128] and the affine ones [D] + zeros [D], all BF16 --
// the side the ledger prices in rope_and_tables.
std::uint64_t rope_table_bytes(std::uint64_t S) {
    return (S * 128 + 2 * D) * BF16;
}

} // namespace

int main() {
    // One increment-2 yield frees 8192 MiB toward the image job (image_yield_test.out.log). The image
    // lane's per-step device peak must fit inside a single such yield at every size below.
    const std::uint64_t YIELD_BYTES = 8192ULL * 1024ULL * 1024ULL;

    // The production geometry, the production topology and the production resident inventory. The
    // request's references must outlive image_device_need(), so both are bound to names, as every host
    // suite in this lane does.
    const infernix::image::VaeTopology topo = [] {
        try {
            return tq::qwen_image_2_1_topology();
        } catch (const std::exception& error) {
            std::printf("  topology FAIL (%s)\n", error.what());
            std::printf("IMAGE_BUDGET_HOST_TEST: FAIL\n");
            std::fflush(stdout);
            return infernix::image::VaeTopology{};
        }
    }();
    if (topo.up_stages.empty()) {
        std::printf("IMAGE_BUDGET_HOST_TEST: FAIL (the committed VAE document is unreadable)\n");
        std::fflush(stdout);
        return 1;
    }
    infernix::image::DiTDims dims{};
    dims.layers = 32;
    dims.heads = 32;
    dims.head_dim = 128;
    dims.hidden = static_cast<std::uint32_t>(D);
    dims.intermediate = static_cast<std::uint32_t>(MLP);
    dims.image_in = static_cast<std::uint32_t>(CIN);
    dims.image_out = static_cast<std::uint32_t>(CIN);
    dims.context_in = static_cast<std::uint32_t>(D);
    dims.eps = 1e-6F;
    const infernix::image::ResidentLedger ledger = tq::shipped_resident_ledger(dims, topo);

    // Representative joint sequences, each realized as a REAL canvas plus the prompt rows that fill it
    // to the joint length: the T=72 oracle probe (a 128x128 canvas, 8 text rows), a 256x256 draw with
    // the oracle's 11-row prompt (267), a 512x512 draw (1024), a 512x512 draw behind a 1024-row prompt
    // (2048), and a 1024x1024 draw (4096).
    struct Row { std::uint32_t h_px, w_px, text; };
    const Row rows[] = {{128, 128, 8}, {256, 256, 11}, {512, 512, 0}, {512, 512, 1024}, {1024, 1024, 0}};

    bool ok = true;
    const std::uint64_t mib = 1024ULL * 1024ULL;
    std::printf("image-lane device peak vs one yield (%llu MiB), priced by the production ledger:\n",
                (unsigned long long)(YIELD_BYTES / mib));
    std::printf("  one streamed block weight = %llu MiB (image_block_bytes: %llu bytes), slots resident = %u\n",
                (unsigned long long)(one_block_weight_bytes() / mib),
                (unsigned long long)qi::image_block_bytes(dims),
                static_cast<unsigned>(qi::kImageResidentBlocks));

    std::uint64_t prev = 0;
    bool first_row = true;
    for (const Row& r : rows) {
        const qi::ImageGeometry g = qi::ImageGeometry::derive(r.h_px, r.w_px);
        const std::uint64_t S = static_cast<std::uint64_t>(g.tokens) + r.text;
        const qi::ImageDeviceNeedRequest req{g, dims, r.text, 0, 0, qi::kImageResidentBlocks,
                                             0, infernix::image::VisionLaneDims{}, 0, 0, topo, ledger};
        const qi::ImageDeviceNeed need = qi::image_device_need(req);

        // (A) NEVER UNDER-PRICE, TERM BY TERM: the ledger's dit_activations against this file's model of
        // the activation workspace, and its rope_and_tables against the model of the shared tables. The
        // comparison is deliberately not a sum: a summed gate is dominated by the three [S,MLP] planes
        // and cannot see one of the other terms collapse (measured: pricing the rope table at 1 byte a
        // row instead of 256 left a summed gate green at every row below). The direction is the ledger's
        // certified property -- it is a reservation, never under a site.
        const std::uint64_t model_workspace = workspace_bytes(S) + modulation_bytes();
        const std::uint64_t model_tables = rope_table_bytes(S);
        const std::uint64_t model_transient = model_workspace + model_tables;
        const std::uint64_t prod_transient = need.dit_activations + need.rope_and_tables;
        const bool covers = need.dit_activations >= model_workspace &&
                            need.rope_and_tables >= model_tables &&
                            prod_transient >= model_transient;
        // (B) the coexistence bound, on production's own figures: per-step transient + the resident
        // block slots the ledger prices, at the block bytes the ledger computes.
        const std::uint64_t per_step =
            prod_transient + static_cast<std::uint64_t>(qi::kImageResidentBlocks) *
                                 qi::image_block_bytes(dims);
        const bool fits = per_step < YIELD_BYTES;
        // The rows ascend in joint length, so the ledger's transient must ascend with them: a term
        // that stopped tracking S (a constant substituted for the token count) fails here.
        const bool grows = first_row || (prod_transient > prev);
        ok = ok && covers && fits && grows;
        std::printf("  %ux%u S=%-5llu (tokens=%u text=%u)  ledger transient=%-8llu MiB (model %llu)  "
                    "per-step=%-8llu MiB  fits_one_yield=%s  total(admission)=%llu MiB\n",
                    r.h_px, r.w_px, (unsigned long long)S, g.tokens, r.text,
                    (unsigned long long)(prod_transient / mib),
                    (unsigned long long)(model_transient / mib),
                    (unsigned long long)(per_step / mib), (fits ? "yes" : "NO"),
                    (unsigned long long)(need.total() / mib));
        if (!covers) {
            if (need.dit_activations < model_workspace) {
                std::printf("      FAIL: the ledger prices dit_activations at %llu bytes where this "
                            "file's model of the block run's activation workspace needs %llu bytes (S=%llu: "
                            "16 [S,D] + 3 [S,MLP] BF16 planes + the [2,4D] modulation table) -- the "
                            "ledger under-prices the activations\n",
                            (unsigned long long)need.dit_activations,
                            (unsigned long long)model_workspace, (unsigned long long)S);
            }
            if (need.rope_and_tables < model_tables) {
                std::printf("      FAIL: the ledger prices rope_and_tables at %llu bytes where this "
                            "file's model of the rope tables needs %llu bytes (the [S,128] rotary table "
                            "at 256 bytes a row, plus the affine ones/zeros) -- the ledger under-prices "
                            "the rope tables\n",
                            (unsigned long long)need.rope_and_tables,
                            (unsigned long long)model_tables);
            }
        }
        prev = prod_transient;
        first_row = false;
    }

    // Streaming keeps ONE block resident instead of all 32, on the ledger's OWN block byte figure: the
    // comparison is production's image_block_bytes against 32 times itself, and the per-step figure that
    // must clear one yield is production's, taken above. The 32-slot alternative is what a route without
    // the CopyLane would hold, and it is the number the streaming claim is measured against.
    const std::uint64_t one_slot = qi::image_block_bytes(dims);
    const std::uint64_t all_blocks = 32ULL * one_slot;
    const qi::ImageGeometry g4096 = qi::ImageGeometry::derive(1024, 1024);
    const qi::ImageDeviceNeedRequest req4096{g4096, dims, 0, 0, 0, qi::kImageResidentBlocks,
                                             0, infernix::image::VisionLaneDims{}, 0, 0, topo, ledger};
    const qi::ImageDeviceNeed need4096 = qi::image_device_need(req4096);
    const std::uint64_t prod_step_4096 =
        need4096.dit_activations + need4096.rope_and_tables +
        static_cast<std::uint64_t>(qi::kImageResidentBlocks) * one_slot;
    const bool streamed_reduces = (all_blocks > one_slot * qi::kImageResidentBlocks) &&
                                  (prod_step_4096 < all_blocks) && (prod_step_4096 < YIELD_BYTES);
    ok = ok && streamed_reduces;
    std::printf("  all 32 blocks resident = %llu MiB; the ledger's 1024x1024 per-step (blocks %u x %llu "
                "bytes + activations + tables) = %llu MiB, clears one yield = %s\n",
                (unsigned long long)(all_blocks / mib),
                static_cast<unsigned>(qi::kImageResidentBlocks),
                (unsigned long long)one_slot,
                (unsigned long long)(prod_step_4096 / mib),
                (streamed_reduces ? "yes" : "NO"));

    std::printf(ok ? "IMAGE_BUDGET_HOST_TEST: PASS\n" : "IMAGE_BUDGET_HOST_TEST: FAIL\n");
    std::fflush(stdout);
    return ok ? 0 : 1;
}

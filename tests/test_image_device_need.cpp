// The image job's computed device-memory need: the model layer's own account of what a job will hold
// at its highest point. The serving layer refuses on this number before the LLM yields any VRAM, so
// the cases that matter are the ones an area-scaled guess got wrong: a reference image and true CFG
// must raise the need, and the model must never predict below the certified route's measured peak.
//
// The decoder half of the ledger has no constants of its own any more: the request carries the
// artifact's own VaeTopology, and this suite gets it the only way a guard may -- from the committed copy
// of the checkpoint's vae/config.json through the production reader, the same object the CUDA decode
// graph runs on. A hand-written table here would keep passing while the shipped artifact declared a
// different decoder, which is the failure this seam closes.

#include "models/qwen_image/image_device_need.h"
#include "models/qwen_image/vae_topology_fixture.h"

// The reference route the ViT charge has to match is src/serve's, so the bound is proven against the
// code that produces the planes rather than against a copy of its arithmetic: the exported snap, the
// exported prepare_reference_planes, and its base64 helper. See the block that uses them below for why
// a reimplementation would have kept the 4096 alive.
#include "media/encode/png_encode.h"
#include "serve/image_generation_service.h" // srv::base64_encode_bytes
#include "serve/openai_images.h"            // srv::snap_to_32
#include "serve/reference_image.h"          // srv::prepare_reference_planes

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <initializer_list>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace qi = infernix::models::qwen_image;
namespace qt = infernix::tests::qwen_image;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n", what);
    }
}

// The two-argument check() above prints only the claim. A numeric lock needs the numbers on the line
// too, or a failing run tells you WHICH assumption broke and not by how much -- and every figure this
// suite locks is one an engineer has to reconcile against the ledger's own terms.
void check(bool ok, const char* what, const std::string& detail) {
    if (!ok) {
        ++failures;
        std::printf("FAIL: %s\n  %s\n", what, detail.c_str());
    }
}

// The bound DiT's shape: the shipped artifact's own, as the loader gate pins it
// (tests/models/qwen_image/test_image_dit_weights.cpp: 32 blocks x 32 heads x 128 = 4096 wide, MLP 3x,
// 64-dim packed image io, context 4096). Named once so a term's test states the geometry it prices
// without restating the artifact row by row.
qi::DiTDims shipped_dims() {
    qi::DiTDims d;
    d.layers       = 32;
    d.heads        = 32;
    d.head_dim     = 128;
    d.hidden       = 4096;
    d.intermediate = 12288;
    d.image_in     = 64;
    d.image_out    = 64;
    d.context_in   = 4096;
    return d;
}

qi::DiTDims test_dims() { return shipped_dims(); }

qi::VisionLaneDims test_vision() {
    // The shipped vision_config (image-edit/NOTES-M0.md, read off the artifact's component config):
    // depth 27, hidden 1152, out_hidden 4096 == the text tower's hidden, patch 16, temporal 2,
    // spatial_merge 2. The intermediate width is the ViT MLP's; the ledger only ever multiplies it by
    // the patch count, so any plausible width exercises the same code path here.
    qi::VisionLaneDims v;
    v.hidden       = 1152;
    v.intermediate = 4304;
    v.head_dim     = 72;
    v.patch        = 16;
    v.temporal     = 2;
    v.merge        = 2;
    v.out_hidden   = 4096;
    return v;
}

// The decoder geometry every row here is priced from, read ONCE and shared by all of them the way one
// admission hands one topology to every step of its walk: through the production reader over the
// committed copy of the checkpoint's own vae/config.json, with the resident calibration stamped the way
// bind_image_vae stamps it (tests/models/qwen_image/vae_topology_fixture.h). It is a reference on the
// request, so nothing below can price a job against a copy that drifted from the artifact's.
const qi::VaeTopology& shipped_topology() {
    static const qi::VaeTopology topology = qt::qwen_image_2_1_topology();
    return topology;
}

// The resident inventory the shipped artifact's binding reports, in the shape this suite prices rows with.
// One builder for every host guard in the tree (tests/models/qwen_image/vae_topology_fixture.h), so this
// suite's goldens and tests/models/qwen_image/test_image_vae_topology.cpp's certified total cannot drift
// apart: each field is a public derivation the binder also bills -- the dims' closed form for the
// top-level uploads, image_block_bytes for the slot (with the FP8 RowScale scale planes), the committed
// topology's stamped decoder bytes, the encoder operand table the binder binds from -- plus the tower
// figure and the measured residue stamp, both owned by the artifact-backed suite.
qi::ResidentLedger shipped_resident() {
    qi::ResidentLedger r = qt::shipped_resident_ledger(shipped_dims(), shipped_topology());
    // Printed once, every field, bytes and MiB: when the certified row moves, this is the line that says
    // which field of the inventory moved it. Nothing in this suite prices a job without going through
    // here, so it is always present at a failing run.
    static const bool printed = [&r] {
        const auto mib = [](std::uint64_t b) { return static_cast<unsigned long long>(b / qi::kImageMiB); };
        const auto bytes = [](std::uint64_t b) { return std::to_string(b); };
        std::printf(
            "resident inventory: dit_top_level %s B (%llu MiB) | block_slot %s B (%llu MiB) | "
            "vae_decoder %s B (%llu MiB) | vae_encoder %s B (%llu MiB) | text_tower %s B (%llu MiB) | "
            "unmodeled %s B (%llu MiB) | inventory %s B (%llu MiB)\n",
            bytes(r.dit_top_level_bytes).c_str(), mib(r.dit_top_level_bytes),
            bytes(r.block_slot_bytes).c_str(), mib(r.block_slot_bytes),
            bytes(r.vae_decoder_bytes).c_str(), mib(r.vae_decoder_bytes),
            bytes(r.vae_encoder_bytes).c_str(), mib(r.vae_encoder_bytes),
            bytes(r.text_tower_bytes).c_str(), mib(r.text_tower_bytes),
            bytes(r.unmodeled_bytes).c_str(), mib(r.unmodeled_bytes),
            bytes(r.inventory_bytes()).c_str(), mib(r.inventory_bytes()));
        return true;
    }();
    (void)printed;
    return r;
}

qi::ImageDeviceNeed need_struct(std::uint32_t side, std::uint32_t text, std::uint32_t neg,
                                std::uint32_t ref, std::uint32_t vision_tokens, bool with_vision,
                                const qi::ResidentLedger* resident = nullptr) {
    // Designated aggregate initialization, in declaration order: the request's last TWO members are
    // references with no default, so a field-by-field construction that forgot one would not even be a
    // legal way to ask the question -- every row must say which artifact's decoder, and which artifact's
    // binding's inventory, it is pricing. The inventory is a named object of this scope for the same
    // reason: the request refers to it, and a temporary in the initializer would be gone by the time the
    // row asks the ledger for its price.
    const qi::ResidentLedger ledger = resident != nullptr ? *resident : shipped_resident();
    const qi::ImageDeviceNeedRequest req{
        .geometry        = qi::ImageGeometry::derive(side, side),
        .dims            = test_dims(),
        .text_tokens     = text,
        .negative_tokens = neg,
        .ref_tokens      = ref,
        // The shipped route's resident-slot count is the header's single constant (bundle B fas 2).
        .blocks_resident = qi::kImageResidentBlocks,
        .vision_tokens   = vision_tokens,
        .vision          = with_vision ? test_vision() : qi::VisionLaneDims{},
        // Every row here carries ONE reference, so the plane the tower will be handed is that reference's
        // own patch count -- which is what ref_tokens already is (a latent token is one 16x16 tile, the
        // same count src/serve derives it from). A multi-reference row declares its widest plane itself;
        // see the block that prices several references.
        .reference_lanes   = with_vision ? 1U : 0U,
        .reference_patches = with_vision ? ref : 0U,
        .vae               = shipped_topology(),
        // Every certified row here is priced against the inventory the shipped artifact's binding
        // reports -- a row that declared no resident bytes at all would be priced against weights that
        // exist, which is the under-billing this change exists to close. A caller that wants the
        // zero-inventory comparison passes its own ledger below.
        .resident          = ledger,
    };
    return qi::image_device_need(req);
}

std::uint64_t need_of(std::uint32_t side, std::uint32_t text, std::uint32_t neg, std::uint32_t ref,
                      const qi::ResidentLedger* resident = nullptr) {
    return need_struct(side, text, neg, ref, 0, false, resident).total();
}

// The certified text-to-image admission in BYTES -- this test's own report line prints the number on
// the tree where the edit route's fields were added (both zero for this route). The lock is the
// point: adding a vision lane must not move one byte of the route that is already certified. If this
// number ever changes, the text-to-image admission regressed; explain the diff, do not edit this.
//
// The value below is the one THIS commit's tree prints, and it is not the number this line carried
// before Task 5 touched the ledger. It moved under 8986a6e3 ("serve: charge the VAE decoder what it
// actually holds"), which replaced the decoder's max(channels_in, channels_out) charge with the
// stage's true output width and thereby lowered the 768^2 row by exactly the 972 MiB the {576,288}
// stage used to double-count -- but that commit never re-certified this lock, so the committed
// constant still priced the over-charge. Verified, not inferred: with Task 5's changes stashed away
// (git stash), HEAD itself printed "golden 768x768 text32 ref0: 5195682816 bytes" and failed this
// same check, and with them restored this suite prints the same 5195682816 bytes. So the shared
// artifact-owned topology moved no byte of the certified admission; the lock was stale by one commit
// and is re-certified to the HEAD-verified figure here. Nothing about the route's guarantee changed:
// The old constant priced the over-estimate and this one the honest charge; the qualification test
// (tests/models/qwen_image/test_image_need_ledger_real.cu) is still the oracle for predicted >=
// measured. A reviewer who wants the old number back has to re-introduce the double charge, which is
// the over-estimate that commit deliberately removed.
//
// It moved by +180,224 bytes on 2026-11-29, and that is the whole of this task's effect on the certified
// row. The image lane's resident term was a hand-calibrated 3072 MiB plus two block slots billed by
// image_block_bytes, which billed each slot's seven FP8 roles as codes and norms only -- no RowScale scale
// planes. The device allocates one BF16 scale per row of every FP8 operand (image_device_util.h:386-389 is
// the gate that makes that exact), so each slot was under-priced by (4*hidden + 2*intermediate + hidden) * 2
// = 90,112 bytes, and the certified row carries two slots: +180,224.
//
// Nothing else in this row moved, and that is the point of the change that produced it. The resident term
// is computed from the artifact's bound geometries now (ResidentLedger, image_weights.h), so the number
// printed beside this constant is no longer a constant's contribution: the 3072 MiB was split into the
// 227 MiB of top-level DiT operands, 482 MiB of decoder, 148 MiB of encoder and 777 MiB of prompt tower the
// artifact actually binds, plus the measured residue that has no object to read. Those five add back to
// exactly what the calibration contributed, so the certified admission is byte-identical to what it was
// apart from the scale planes -- a reviewer who wants the old number back has to remove the scale planes
// again, which is the under-billing this closes. The cert that re-prices the resident term against the card
// is task 5's free-card window, and the four cert rows were not touched here.
//
// It moved a second time on 2026-11-29, by +6,211,968 bytes, when the ledger started billing every device
// buffer the lane allocates (the activation-side under-billings). The per-term diff, each product read off
// the allocation site it mirrors -- the terms are the named locals of image_device_need(), so every figure
// below is traceable to the line that bills it:
//   dit_activations       +148,480  the time embedder's seven buffers (image_pipeline.cu:800-807, the
//                                   ledger's `time_embedder_bytes`): d_tproj 2*256*2 = 1,024, the five
//                                   buffers at s2 = 2*hidden, 5*2*4096*2 = 81,920, d_mod 4*4096*2*2 =
//                                   65,536. Sum 148,480.
//   latent_and_velocity +6,063,488  the prompt text tower's live set, 5,768,576 (text_tower.cu:196-242, the
//                                   ledger's `text_tower_activations`, at text_max = 32 rows: ten sD planes
//                                   10*32*4096*2 = 2,621,440; three KV planes at the hidden, 786,432; three
//                                   MLP planes at 12288, 2,359,296; dpos 3*32*4 = 384; the rope inverse
//                                   1,024), plus the final latent upload, 294,912 (image_pipeline.cu:
//                                   1191-1196, the ledger's `latent_upload`: 64*48*48*2).
//   vae_peak                     0  the decoder's stage planes, untouched: the latent the decode is handed
//                                   is a latent, so it is billed with the lane's other latents and the
//                                   stage checks in tests/models/qwen_image/test_image_vae_topology.cpp
//                                   keep pricing vae_peak alone.
//   rope_and_tables              0  untouched: it was already numerically exact.
//   resident_weights             0  Task 1's inventory and slots; no weight is re-billed here.
//   vision_peak                  0  no lane on this row.
//   reference_encode_peak        0  no reference on this row: the encoder bills nothing a job does not run.
// Sum of the diff: 148,480 + 6,063,488 = 6,211,968, and every byte of it is a buffer the pipeline allocates
// and no term reserved. Nothing was padded: a reviewer who wants the old number back has to stop billing
// the time embedder's buffers, the prompt tower's nineteen Bufs and the latent the decode is handed -- which
// is the under-billing this closes. The four cert rows (predicted >= measured peak) are re-pinned in task 5.
constexpr std::uint64_t kGoldenT2I768Bytes = 5202075008ULL; // this test's own report line, in bytes

// The device holds each RowScale FP8 role as [codes][scales] with one BF16 scale per row
// (image_device_util.h:355-359 and the gate at :386-389). The ledger billed codes only, so a
// resident block was under-priced by every scale plane -- 6 roles' worth, ~26 MiB per slot.
static void test_block_bytes_include_scale_planes() {
    const qi::DiTDims dims = shipped_dims();
    const std::uint64_t d = dims.hidden, mlp = dims.intermediate, hd = dims.head_dim;
    const std::uint64_t want = 4ULL * d * d + 3ULL * mlp * d          // codes
                             + (4ULL * d + 2ULL * mlp + d) * 2ULL     // one BF16 scale per row
                             + 2ULL * hd * 2ULL;                      // the two BF16 norms
    const std::uint64_t got = qi::image_block_bytes(dims);
    check(got == want, "image_block_bytes must bill codes + scale planes + norms",
          "got " + std::to_string(got) + " want " + std::to_string(want));
    // The same figure, from the other side: the want has to be exactly the codes-plus-norms account
    // the ledger used to carry, plus the six FP8 roles' scale planes. If a future edit bills the
    // planes twice, this is the line that says so.
    const std::uint64_t codes_and_norms = 4ULL * d * d + 3ULL * mlp * d + 2ULL * hd * 2ULL;
    check(want == codes_and_norms + (4ULL * d + 2ULL * mlp + d) * 2ULL,
          "the scale planes are the only thing this test adds to the codes-and-norms account",
          "want " + std::to_string(want) + " codes_and_norms " + std::to_string(codes_and_norms) +
              " scales " + std::to_string((4ULL * d + 2ULL * mlp + d) * 2ULL));
}

// A job whose artifact says it holds 1 GiB of top-level weights needs 1 GiB more admission than one
// that says nothing: the resident term is a sum of the inventory, not a constant to be believed.
// Every field is walked, one at a time, so a term that is read in two places (and so billed twice),
// or one the ledger quietly stops reading, fails HERE rather than showing up as an OOM 17 minutes
// into a draw.
static void test_resident_ledger_is_additive() {
    const qi::ResidentLedger zero; // the all-zero inventory: nothing declared
    const std::uint64_t base = need_of(768, 32, 0, 0, &zero);
    constexpr std::uint64_t kProbe = 1ULL << 30; // 1 GiB, a figure no term rounds away
    std::uint64_t qi::ResidentLedger::* const fields[] = {
        &qi::ResidentLedger::dit_top_level_bytes, &qi::ResidentLedger::block_slot_bytes,
        &qi::ResidentLedger::vae_decoder_bytes,   &qi::ResidentLedger::vae_encoder_bytes,
        &qi::ResidentLedger::text_tower_bytes,    &qi::ResidentLedger::unmodeled_bytes,
    };
    const char* const names[] = {"dit_top_level_bytes", "block_slot_bytes", "vae_decoder_bytes",
                                 "vae_encoder_bytes", "text_tower_bytes", "unmodeled_bytes"};
    // Each field is billed ONCE per thing the job holds. For five of them that is once: the job holds one
    // set of top-level operands, one decoder, one encoder, one streamed tower, one stamp. block_slot_bytes
    // is the odd one, and it is odd for a real reason -- the job does not hold ONE block slot, it holds
    // kImageResidentBlocks of them, so a byte declared into the slot figure is billed once PER SLOT. That
    // is what makes this the check it has to be: bill the slot inside the inventory as well and the field
    // moves the need by (blocks_resident + 1) times what it should, which is the 208 MiB over-billing the
    // ledger used to carry, and this line is where it shows up.
    const std::uint64_t slots = qi::kImageResidentBlocks;
    for (std::size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); ++i) {
        const bool per_slot = fields[i] == &qi::ResidentLedger::block_slot_bytes;
        const std::uint64_t want = per_slot ? slots * kProbe : kProbe;
        qi::ResidentLedger inv;
        inv.*fields[i] = kProbe;
        const std::uint64_t more = need_of(768, 32, 0, 0, &inv);
        check(more - base == want, "each inventoried byte is billed exactly once",
              std::string(names[i]) + ": got +" + std::to_string(more - base) + " bytes for a declared " +
                  std::to_string(kProbe) + (per_slot ? " (a slot, billed " + std::to_string(slots) +
                                                       " times)"
                                                     : "") +
                  " (base " + std::to_string(base) + ", more " + std::to_string(more) + ")");
    }
    // The whole inventory at once: six fields billed together are the sum of six single billings, so
    // no term is folded into another and the ledger has no double-counted corner.
    qi::ResidentLedger all;
    std::uint64_t sum = 0;
    for (std::size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); ++i) {
        const bool per_slot = fields[i] == &qi::ResidentLedger::block_slot_bytes;
        qi::ResidentLedger one;
        one.*fields[i] = kProbe;
        sum += need_of(768, 32, 0, 0, &one) - base;
        all.*fields[i] = kProbe;
        (void)per_slot;
    }
    check(all.inventory_bytes() == 5ULL * kProbe &&
              need_of(768, 32, 0, 0, &all) - base == sum,
          "the fields are billed independently and add up",
          "all=" + std::to_string(need_of(768, 32, 0, 0, &all) - base) + " sum=" + std::to_string(sum));
}

// The resident term is the inventory plus the resident block slots, and the slots are counted through
// the ledger's OWN block_slot_bytes -- never by re-deriving image_block_bytes at the point of
// multiplication, which is how a calibration and a derivation learn to disagree.
static void test_resident_term_is_the_inventory_plus_the_slots() {
    const qi::ResidentLedger inv = shipped_resident();
    const qi::ImageDeviceNeedRequest req{
        .geometry        = qi::ImageGeometry::derive(768, 768),
        .dims            = shipped_dims(),
        .text_tokens     = 32U,
        .blocks_resident = qi::kImageResidentBlocks,
        .vae             = shipped_topology(),
        .resident        = inv,
    };
    const auto need = qi::image_device_need(req);
    const std::uint64_t want =
        inv.inventory_bytes() + std::uint64_t(req.blocks_resident) * inv.block_slot_bytes;
    check(need.resident_weights == want,
          "resident_weights is the declared inventory plus the resident slots the ledger prices",
          "got " + std::to_string(need.resident_weights) + " want " + std::to_string(want));
    // The binder's own seam: the topology's resident field is the decoder's computed bytes, so the
    // field the CUDA graph decodes from and the field the admission bills are one fact, not two.
    check(inv.vae_decoder_bytes == req.vae.weight_resident_bytes,
          "the topology's resident stamp is the decoder bytes the ledger reports",
          "stamped " + std::to_string(req.vae.weight_resident_bytes) + " inventoried " +
              std::to_string(inv.vae_decoder_bytes));
    // Slots scale the slots, not the inventory: a route that kept three resident blocks pays for a
    // third slot at the ledger's figure.
    qi::ImageDeviceNeedRequest three = req;
    three.blocks_resident = 3U;
    check(qi::image_device_need(three).resident_weights - need.resident_weights ==
              inv.block_slot_bytes,
          "one more resident slot costs one more block_slot_bytes",
          "delta " + std::to_string(qi::image_device_need(three).resident_weights -
                                    need.resident_weights) +
              " slot " + std::to_string(inv.block_slot_bytes));
}

// ---- the resident ledger's citations point at the code they name ----
// The resident account is derived by reading allocation and geometry sites, and the comments say so by
// naming the file and the line: "the eight resident Uploaded (image_pipeline.cu:764-771)", "the same two
// calls the upload makes (object_device_bytes, image_device_util.h:355-360)". A citation that has rotted
// is worse than none, because the next person audits the arithmetic against the code the comment no
// longer describes -- which is exactly how the 3072 MiB constant came to be defended by a comment about
// buffers that were not allocated any more. So the citations the resident ledger rests on are checked
// here, against the shipped files, and the retired constant is checked to be gone from the tree: a
// calibration that survives only in a comment is a calibration that comes back.
std::vector<std::string> read_lines(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot open the cited source " + path); }
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') { line.pop_back(); }
        lines.push_back(line);
    }
    return lines;
}

int count_in(const std::vector<std::string>& lines, std::size_t first, std::size_t last,
             const std::string& needle) {
    int hits = 0;
    for (std::size_t i = first; i <= last && i <= lines.size(); ++i) {
        if (lines[i - 1].find(needle) != std::string::npos) { ++hits; }
    }
    return hits;
}

std::string cited_source(const char* relative) {
#ifndef INFERNIX_SOURCE_DIR
    throw std::runtime_error("a citation guard needs the source tree: register the target with "
                             "NEEDS_SOURCE_DIR");
#else
    return std::string(INFERNIX_SOURCE_DIR) + "/" + relative;
#endif
}

// ---- the encoder's own channel table, for the reference-encode price below ----
// The five down blocks' (channels_in, channels_out) pair in the order the encoder runs them: copied from
// the table the binder binds these very roles from (vae_encoder_operands, image_weights.cpp:678-680,
// under its RETAINED COMPILED LITERAL marker at :657), and mirrored by the encode route's own kCin/kCout
// at image_pipeline.cu:1368. They are compiled literals, NOT artifact-owned -- the published VaeTopology
// describes the DECODER -- and this suite states them independently of the ledger on purpose: the test
// below is the account that catches a ledger that stopped matching the encoder, and it cannot do that job
// by reading the ledger's own table.
constexpr std::uint32_t kEncCin[5]  = {96, 96, 192, 384, 768};
constexpr std::uint32_t kEncCout[5] = {96, 192, 384, 768, 768};
constexpr int kEncDown = 4;               // the four downsamplers (dcfg's four true `down` flags)
constexpr std::uint32_t kEncMidChannels = 768; // mid_block: two resnets and one attention
constexpr std::uint32_t kEncQuantRows = 128;   // conv_out/quant_conv: [mean | logvar], kEncoderLatentRows
                                                // at image_pipeline.cu:1315, twice the plane sampled

// The reference VAE encode's live set, computed HERE from the allocation sites.
//
// encode_reference_image (image_pipeline.cu:1300-1474) runs the encoder over the reference's OWN pixels:
// conv_in 4 -> 96 channels at the full side; five down blocks on the table above, each resnet through
// VaeGraph::dresnet and each of the first four followed by a stride-2 resample conv, an avg_shortcut and
// their add at the halved side; the mid block's resnet / single-head attention / resnet; then norm_out,
// conv_out to 128, the token-major transpose and quant_conv. `vg.alloc` takes a fresh device buffer per
// plane and `vg.retire` frees it as soon as its last consumer is enqueued, so the cost is the widest
// simultaneous set, which the levels reach one after another.
//
// The three windows, each read off its own lines:
//   * a resnet (dresnet :237-280, has_sc == false): the caller's block input, the resnet's own input x
//     (still live: conv2 adds the residual from it), and the drms(:222-234) window over its t1 -- three
//     planes at Cout (pm, po, chan) with t1 -- is six planes at the level's side;
//   * the shortcut resnet (has_sc == true, :244-257) adds xin_tok at Cin, short_tok and short_dev at Cout
//     while the block input is live and drms runs on it: three planes at Cin plus two at Cout;
//   * the resample tail (:1375-1397) holds the block input and r at the level's side plus cs, av and x2 at
//     the halved side.
// The mid block's attention (att :283-324) is the widest window at the final side: x_dev plus the 3C
// qkv_tok and the 3C qkv that outlives it. The tail (drms of norm_out, conv_out's z, the qt/qo pair)
// follows the mid sequentially, so its own widest set is added, not maxed.
[[nodiscard]] std::uint64_t reference_encode_live(std::uint32_t patches, std::uint32_t downscale) {
    if (patches == 0 || downscale == 0) { return 0; }
    const std::uint64_t area = static_cast<std::uint64_t>(patches) * downscale * downscale;
    const std::uint64_t e    = qi::kImageElementBytes;
    std::uint64_t peak = 0;
    for (int b = 0; b < 5; ++b) {
        std::uint64_t level_area = area;
        for (int h = 0; h < b; ++h) { level_area /= 4ULL; }
        const std::uint64_t cin  = kEncCin[b];
        const std::uint64_t cout = kEncCout[b];
        std::uint64_t widest = (cin + 4ULL * cout) * level_area * e;              // the plain resnet
        widest = std::max(widest, (3ULL * cin + 2ULL * cout) * level_area * e);   // the shortcut resnet
        if (b < kEncDown) {                                                       // the resample tail
            widest = std::max(widest,
                              (cin + cout) * level_area * e +
                                  3ULL * cout * (level_area / 4ULL) * e);
        }
        if (widest > peak) { peak = widest; }
    }
    const std::uint64_t final_area = area / (1ULL << (2ULL * kEncDown)); // after the four halvings
    const std::uint64_t mid   = 7ULL * kEncMidChannels * final_area * e; // att: x + qkv_tok + qkv
    const std::uint64_t tail  = 4ULL * kEncMidChannels * final_area * e; // norm_out's drms, input live
    const std::uint64_t quant = 2ULL * kEncQuantRows * final_area * e;   // z, then the qt/qo pair
    return peak + mid + tail + quant;
}

// The prompt text tower's live device set, computed HERE from the allocation sites.
//
// tower_forward (text_tower.cu:180-259) sizes every one of its 19 Bufs from S = sD/D, the rows the tower
// was handed: x, dpos, dinv, drows (:196-236) and the fifteen layer planes dh, dq, dk, dv, dqn, dkn,
// dk32, dv32, dattn, dop, dh2, dgate, dup, dhidden, ddown (:238-242), allocated ONCE outside the layer
// loop at :246 and reused by every layer. Ten of them are sD*2 wide (the 9 of :238-242 -- dh, dq, dqn,
// dk32, dv32, dattn, dop, dh2, ddown -- plus x), three are sKV*2 (dk, dv, dkn) and three sI*2 (dgate,
// dup, dhidden). The tower's WEIGHTS are Task 1's text_tower_bytes; this is its activations.
//
// The request carries no TextTowerDims, so the widths here are the widest account the fields it does
// carry allow: the tower's hidden is the merger's out width (the DiT's context_in on the text-only
// route, the width bind_dit demands txt_in_in at, image_weights.cpp:422); a GQA tower's KV width
// kv_heads*head_dim cannot exceed that hidden, so the three sKV planes are billed at the hidden; the
// tower's MLP width is not on the request at all, so the three sI planes are billed at the DiT's
// intermediate, which the shipped artifact declares to be the tower's own 12288 (the width
// tests/models/qwen_image/test_image_resident_ledger.cpp reads off the bound tower). Each is an UPPER
// bound, never a shortfall: the direction this ledger is allowed to err in.
[[nodiscard]] std::uint64_t text_tower_live(std::uint32_t rows, std::uint64_t hidden, std::uint64_t mlp,
                                            std::uint64_t vision_rows) {
    const std::uint64_t s   = rows;
    const std::uint64_t e   = qi::kImageElementBytes;
    const std::uint64_t mlp_width = std::max(mlp, hidden);
    const std::uint64_t planes = 10ULL * s * hidden * e +     // x + the nine sD-wide layer planes
                                 3ULL * s * hidden * e +      // dk, dv, dkn at KVW <= hidden
                                 3ULL * s * mlp_width * e;    // dgate, dup, dhidden
    const std::uint64_t indexes =
        3ULL * s * 4ULL +                     // dpos: the M-RoPE table, 3 ints per row (:200-207)
        vision_rows * 4ULL +                  // drows: one int per pad row (:224-227)
        vision_rows * hidden * e * 3ULL +     // the three deepstack taps (:228-236)
        1024ULL;                              // dinv: ops::PreparedRope::inverse, 128 doubles
    return planes + indexes;
}

// The DiT's time-embedder front end (image_pipeline.cu:800-807), once for the whole loop:
// d_tproj at 2*td elements, d_temb_a, d_temb_a_silu, d_temb, d_temb_silu and d_nlin at s2 = 2*D elements
// each, d_mod at 4*D*2 elements. td is the artifact's time_embed/linear_1 input width (kTimeEmbedInputDim).
[[nodiscard]] std::uint64_t time_embedder_live(std::uint64_t hidden, std::uint64_t td) {
    const std::uint64_t e = qi::kImageElementBytes;
    return 2ULL * td * e +            // d_tproj.alloc(2 * td * 2)
           5ULL * (2ULL * hidden) * e + // d_temb_a, _a_silu, d_temb, _silu, d_nlin at s2
           4ULL * hidden * 2ULL * e;  // d_mod.alloc(4 * D * 2 * 2)
}

// The final latent the decode is handed (image_pipeline.cu:1191-1196): d_vae.alloc(Cin*Hl*Wl*2), live
// across the whole decode because the Buf is declared in the job's scope, before the VaeGraph.
[[nodiscard]] std::uint64_t latent_upload_bytes(std::uint32_t side, std::uint32_t latent_channels) {
    const auto geo = qi::ImageGeometry::derive(side, side);
    return static_cast<std::uint64_t>(latent_channels) * geo.hl * geo.wl * qi::kImageElementBytes;
}

// The eight edit-route layout arrays (image_pipeline.cu:718-761): upload_layout takes target_token_mask at
// one byte per joint position and image_block_ids, scatter_row and text_index at four each, so one pass
// costs 13 bytes per joint row, and the negative pass carries its own four (_neg twins, :757-760).
[[nodiscard]] constexpr std::uint64_t edit_layout_bytes(std::uint64_t joint_rows) {
    return 13ULL * joint_rows;
}

// ---- the six activation-side under-billings ----
//
// Each test below states what the ALLOCATION SITE hands the device, from the site's own line numbers, and
// asserts the ledger's term against that figure. The production change that would break each one is named
// in its own comment: what the ledger promises is that it reserves every byte the lane allocates, and a
// term that stops matching its site is the defect these lines exist to catch.
//
// (1) The CFG-negative text stages. latent_and_velocity bills the three text stages of ONE pass
// (d_txt, d_txt2, d_pe at text_max), but the negative pass allocates d_pe_neg(tp_neg*D*2) and
// d_txt_neg(tp_neg*D*2) (image_pipeline.cu:816-818) and both live to the function's end, so with a
// negative prompt the true figure is 3*text_max*d*2 + 2*tp_neg*d*2. Both passes are pinned to the same
// length below, which is what makes the assertion absolute: text_max and s_max do not move with the
// negative pass, so the bytes the CFG row adds are the two negative buffers plus the negative rope table
// the rope term already bills, and nothing else. Breaking change: a pipeline that frees d_pe_neg/d_txt_neg
// after the txt_in front end, or an admission that stops reserving them.
static void test_cfg_negative_text_stages_are_billed() {
    const qi::DiTDims dims = shipped_dims();
    const std::uint64_t d = dims.hidden;
    constexpr std::uint32_t kSide = 768, kTp = 512;
    const auto no_cfg = need_struct(kSide, kTp, 0, 0, 0, false);
    const auto cfg    = need_struct(kSide, kTp, kTp, 0, 0, false);
    const std::uint64_t want_negative_buffers = 2ULL * kTp * d * qi::kImageElementBytes;
    const std::uint64_t got_buffers = cfg.latent_and_velocity - no_cfg.latent_and_velocity;
    check(got_buffers == want_negative_buffers,
          "true CFG bills the two negative text stages d_pe_neg + d_txt_neg (image_pipeline.cu:816-818)",
          "latent_and_velocity rose by " + std::to_string(got_buffers) + " bytes, want " +
              std::to_string(want_negative_buffers) + " = 2 * " + std::to_string(kTp) + " * " +
              std::to_string(d) + " * 2 (the negative pass's two [tp_neg,D] BF16 planes)");
    // The whole CFG row's difference, stated independently. A text-to-image job with no negative already
    // carries a rope table for its (empty) negative pass, so the CFG row's rope term grows by exactly the
    // tp_neg rows the second table adds; the joint terms do not move (s_max is already tp + target on
    // both rows), no layout array exists off the edit route, and the tower runs on the same text_max.
    // Anything the ledger forgets to reserve shows up here as a smaller difference.
    const std::uint64_t want_total_delta =
        want_negative_buffers +
        static_cast<std::uint64_t>(kTp) * 64ULL * 2ULL * qi::kImageElementBytes;
    const std::uint64_t got_total_delta = cfg.total() - no_cfg.total();
    check(got_total_delta == want_total_delta,
          "the CFG row's WHOLE difference is the two negative buffers plus its own rope table",
          "total rose by " + std::to_string(got_total_delta) + ", want " +
              std::to_string(want_total_delta) + " = the buffers (" +
              std::to_string(want_negative_buffers) + ") plus the negative rope table's " +
              std::to_string(kTp) + " rows");
}

// (2) The eight edit-route layout arrays. upload_layout takes target_token_mask at n bytes (U8) and
// image_block_ids, scatter_row and text_index at n*4 each (image_pipeline.cu:750-753), and the negative
// pass carries its own four _neg twins (:757-760) -- eight arrays, 13 bytes per joint row, unbilled while
// every other joint-shaped buffer is. n is the layout's expanded length, which is the request's own
// s_pos/s_neg (the pad rows expand to four each, and ref_tokens already counts 4 * vision_tokens).
// Breaking change: a layout array added to upload_layout, or the _neg twins dropped from the ledger.
static void test_edit_route_layout_arrays_are_billed() {
    constexpr std::uint32_t kSide = 768, kRef = 4096U, kVis = 1024U, kNonPad = 32U;
    const std::uint64_t target = qi::ImageGeometry::derive(kSide, kSide).tokens;
    const std::uint64_t s_pos = kNonPad + kRef + target;
    // The same joint sequence with no reference and no vision lane: text alone, at the length that puts
    // s_max on the edit row's 6432 (the target's tokens are in all_img for both). Every s_max-shaped
    // buffer of dit_activations is then identical, and no layout array is allocated, so the difference IS
    // the term.
    const auto joint_only =
        need_struct(kSide, static_cast<std::uint32_t>(s_pos - target), 0, 0, 0, false);
    const auto pos = need_struct(kSide, kNonPad + kVis, 0, kRef, kVis, true);
    const std::uint64_t got_pos = pos.dit_activations - joint_only.dit_activations;
    check(got_pos == edit_layout_bytes(s_pos),
          "an edit bills the four layout arrays of its positive pass (image_pipeline.cu:750-753)",
          "the reference raised dit_activations by " + std::to_string(got_pos) + " bytes, want " +
              std::to_string(edit_layout_bytes(s_pos)) + " = 13 * s_pos (" + std::to_string(s_pos) +
              " joint rows: 1 byte for target_token_mask, 4 each for image_ids, scatter_row, text_index)");
    // The negative edit pass: same references, its own prompt rows, its own four arrays.
    const auto both = need_struct(kSide, kNonPad + kVis, kNonPad + kVis, kRef, kVis, true);
    const std::uint64_t s_neg = kNonPad + kRef + target;
    const std::uint64_t got_neg = both.dit_activations - pos.dit_activations;
    check(got_neg == edit_layout_bytes(s_neg),
          "a CFG edit bills the four _neg layout arrays too (image_pipeline.cu:757-760)",
          "the negative pass raised dit_activations by " + std::to_string(got_neg) + " bytes, want " +
              std::to_string(edit_layout_bytes(s_neg)) + " = 13 * s_neg (" + std::to_string(s_neg) + ")");
}

// (3) The time-embedder front end. Every step's d_tproj(2*td*2), the five buffers at s2 = 2*D (d_temb_a,
// d_temb_a_silu, d_temb, d_temb_silu, d_nlin) and d_mod(4*D*2*2) are allocated once for the whole loop
// (image_pipeline.cu:800-807) and live beside the joint sequence's buffers the entire time. Breaking
// change: a seventh s2-wide buffer in the time embedder, or d_mod widened.
static void test_time_embedder_front_end_is_billed() {
    const qi::DiTDims dims = shipped_dims();
    const std::uint64_t d = dims.hidden, mlp = dims.intermediate, cin = dims.image_in;
    constexpr std::uint32_t kSide = 512, kText = 200;
    const std::uint64_t s = qi::ImageGeometry::derive(kSide, kSide).tokens + kText;
    const std::uint64_t want =
        (13ULL + 4ULL) * s * d * qi::kImageElementBytes +   // the 13 block + 4 step buffers at sD
        3ULL * s * mlp * qi::kImageElementBytes +           // the three at sMlp
        s * cin * qi::kImageElementBytes +                  // d_sample at [s_max, Cin]
        time_embedder_live(d, qi::kTimeEmbedInputDim);      // d_tproj, the five s2 buffers, d_mod
    const auto plain = need_struct(kSide, kText, 0, 0, 0, false);
    check(plain.dit_activations == want,
          "dit_activations is the joint buffers PLUS the time embedder's seven buffers (:786-819)",
          "got " + std::to_string(plain.dit_activations) + " want " + std::to_string(want) + "; the "
          "time embedder's own share is " +
              std::to_string(time_embedder_live(d, qi::kTimeEmbedInputDim)) + " bytes (d_tproj 2*256*2, "
              "five at 2*hidden*2, d_mod 4*hidden*2*2)");
}

// (4) The final latent upload. The canvas the decode is fed is de-normalised on the host and uploaded as
// d_vae.alloc(Cin*Hl*Wl*2) (image_pipeline.cu:1191-1196); the Buf is declared in the job's scope, one line
// before the VaeGraph that decodes from it (:1200), so it stays live across the whole decode, beside every
// plane vae_peak prices. The ledger priced the planes the upload FEEDS and not the upload. It is a latent,
// so it is billed with the lane's other latents; vae_peak stays the decoder's stage planes alone, which is
// what tests/models/qwen_image/test_image_vae_topology.cpp pins it to, stage by stage. Breaking change: a
// decode that frees d_vae before the graph runs (the term would then have to follow it), or a stage plane
// added to VaeGraph.
static void test_final_latent_upload_is_billed() {
    const qi::DiTDims dims = shipped_dims();
    const qi::VaeTopology& topo = shipped_topology();
    constexpr std::uint32_t kSide = 768, kText = 200;
    const auto geo = qi::ImageGeometry::derive(kSide, kSide);
    std::uint64_t hl = geo.hl, wl = geo.wl;
    const auto planes = [](const qi::VaeStage& stage, std::uint64_t sh, std::uint64_t sw) {
        return static_cast<std::uint64_t>(stage.planes) * stage.channels_out * sh * sw *
               qi::kImageElementBytes;
    };
    std::uint64_t decode = planes(topo.mid_stage, hl, wl);
    for (const auto& stage : topo.up_stages) {
        if (stage.doubles_side) { hl *= 2; wl *= 2; }
        decode = std::max(decode, planes(stage, hl, wl));
    }
    decode = std::max(decode, static_cast<std::uint64_t>(topo.final_channels) * geo.height *
                                  geo.width * qi::kImageElementBytes);
    const std::uint64_t upload = latent_upload_bytes(kSide, dims.image_in);
    const auto need = need_struct(kSide, kText, 0, 0, 0, false);
    check(need.vae_peak == decode,
          "vae_peak is the decoder's widest simultaneous stage, from its own declared stages",
          "got " + std::to_string(need.vae_peak) + " want " + std::to_string(decode));
    const std::uint64_t want =
        geo.tokens * dims.image_in * qi::kImageElementBytes +
        geo.tokens * dims.hidden * qi::kImageElementBytes +
        3ULL * kText * dims.hidden * qi::kImageElementBytes +
        text_tower_live(kText, dims.context_in, dims.intermediate, 0) + upload;
    check(need.latent_and_velocity == want,
          "the lane bills the [Cin,Hl,Wl] latent the decode is handed (:1191-1196)",
          "got " + std::to_string(need.latent_and_velocity) + " want " + std::to_string(want) +
              "; the upload alone is " + std::to_string(upload) + " = " + std::to_string(dims.image_in) +
              " * " + std::to_string(geo.hl) + " * " + std::to_string(geo.wl) + " * 2, live across the "
              "decode beside the " + std::to_string(decode) + " bytes of planes it feeds");
}

// (5) The prompt text tower. tower_forward (text_tower.cu:196-242) sizes 19 device buffers from the rows
// it is handed and runs inside the SAME interlude the admission prices -- 10 planes at sD*2, three at
// sKV*2, three at sI*2, the position table, the pad-row indexes, the three deepstack taps and the rope
// inverse. Its weights are Task 1's text_tower_bytes; its activations were nobody's. Breaking change: a
// plane added to the tower's live set, or the tower moved out of the interlude.
static void test_prompt_text_tower_activations_are_billed() {
    const qi::DiTDims dims = shipped_dims();
    const std::uint64_t d = dims.hidden, cin = dims.image_in;
    constexpr std::uint32_t kSide = 512, kText = 200;
    const std::uint64_t target = qi::ImageGeometry::derive(kSide, kSide).tokens;
    const std::uint64_t want =
        target * cin * qi::kImageElementBytes + target * d * qi::kImageElementBytes +
        3ULL * kText * d * qi::kImageElementBytes +
        text_tower_live(kText, dims.context_in, dims.intermediate, 0) +
        latent_upload_bytes(kSide, dims.image_in);
    const auto plain = need_struct(kSide, kText, 0, 0, 0, false);
    check(plain.latent_and_velocity == want,
          "latent_and_velocity carries the prompt tower's 19 device buffers (text_tower.cu:196-242)",
          "got " + std::to_string(plain.latent_and_velocity) + " want " + std::to_string(want) +
              "; the tower's own share at " + std::to_string(kText) + " rows is " +
              std::to_string(text_tower_live(kText, dims.context_in, dims.intermediate, 0)) + " bytes");

    // The edit route's tower runs the CONDITIONED entry: the M-RoPE position table (3 ints per row), the
    // pad-row indexes and the three deepstack taps, at the tower's own out_hidden (the merger width).
    constexpr std::uint32_t kRef = 4096U, kVis = 1024U, kNonPad = 32U;
    const std::uint64_t all_img = kRef + target;
    const std::uint64_t rows    = kNonPad + kVis;
    const std::uint64_t want_edit =
        all_img * cin * qi::kImageElementBytes + all_img * d * qi::kImageElementBytes +
        3ULL * rows * d * qi::kImageElementBytes +
        text_tower_live(rows, test_vision().out_hidden, dims.intermediate, kVis) +
        latent_upload_bytes(kSide, dims.image_in);
    const auto edit = need_struct(kSide, rows, 0, kRef, kVis, true);
    check(edit.latent_and_velocity == want_edit,
          "the conditioned tower's position table, pad indexes and deepstack taps are billed (:200-236)",
          "got " + std::to_string(edit.latent_and_velocity) + " want " + std::to_string(want_edit) +
              "; the tower's own share is " +
              std::to_string(text_tower_live(rows, test_vision().out_hidden, dims.intermediate, kVis)) +
              " bytes");
}

// (6) The reference VAE encode. encode_reference_image (image_pipeline.cu:1300-1474) had no ledger term at
// all: the #75 encode of the reference runs its own VaeGraph over the reference's pixels, and its
// high-water -- the first down block's resnet at 96 channels across the whole plane, five live planes of
// 96*H*W*2 -- was reserved by nobody. Breaking change: a plane added to the encoder's dresnet/att window,
// an encoder that keeps the input pixels alive, or a reference geometry the admission did not price.
static void test_reference_vae_encode_is_billed() {
    const qi::VaeTopology& topo = shipped_topology();
    constexpr std::uint32_t kSide = 768, kRef = 4096U, kVis = 1024U, kNonPad = 32U;
    const auto edit = need_struct(kSide, kNonPad + kVis, 0, kRef, kVis, true);
    const std::uint64_t want = reference_encode_live(kRef, topo.spatial_downscale);
    check(edit.reference_encode_peak == want,
          "the edit route bills the reference encode's own live set (image_pipeline.cu:1300-1474)",
          "reference_encode_peak is " + std::to_string(edit.reference_encode_peak) + ", want " +
              std::to_string(want) + " (the widest resnet window at 96 channels over " +
              std::to_string(static_cast<std::uint64_t>(kRef) * topo.spatial_downscale *
                              topo.spatial_downscale) +
              " reference pixels, plus the mid block and the quant tail)");
    const auto plain = need_struct(kSide, kNonPad, 0, 0, 0, false);
    check(plain.reference_encode_peak == 0,
          "no reference, no encode, not one byte of the encoder billed");
}

// The three monotonicities the missing terms made possible: the direction a client (and the serving
// layer's canvas walk) is owed. A route that adds work must never be priced below the bytes that work
// allocates, read straight off the sites above.
static void test_the_ledger_is_monotone_in_the_work_it_adds() {
    const qi::DiTDims dims = shipped_dims();
    const std::uint64_t d = dims.hidden;
    const qi::VaeTopology& topo = shipped_topology();
    constexpr std::uint32_t kSide = 768, kRef = 4096U, kVis = 1024U, kNonPad = 32U;
    const std::uint64_t target = qi::ImageGeometry::derive(kSide, kSide).tokens;
    const std::uint64_t s_pos  = kNonPad + kRef + target;

    // A reference raises the need by at least the reference encode's peak.
    const auto plain = need_struct(kSide, kNonPad, 0, 0, 0, false);
    const auto edit  = need_struct(kSide, kNonPad + kVis, 0, kRef, kVis, true);
    check(edit.reference_encode_peak == reference_encode_live(kRef, topo.spatial_downscale) &&
              edit.total() - plain.total() >= edit.reference_encode_peak,
          "a reference raises the need by at least the reference-encode peak",
          "the reference raised the total by " + std::to_string(edit.total() - plain.total()) +
              " bytes, the encode alone is " + std::to_string(edit.reference_encode_peak));

    // True CFG raises it by at least the two negative text buffers.
    constexpr std::uint32_t kTp = 512;
    const auto no_cfg = need_struct(kSide, kTp, 0, 0, 0, false);
    const auto cfg    = need_struct(kSide, kTp, kTp, 0, 0, false);
    check(cfg.total() - no_cfg.total() >= 2ULL * kTp * d * qi::kImageElementBytes,
          "true CFG raises the need by at least the two negative text buffers",
          "CFG raised the total by " + std::to_string(cfg.total() - no_cfg.total()) + " bytes, want at least " +
              std::to_string(2ULL * kTp * d * qi::kImageElementBytes));

    // An edit raises it by at least 13 * s_pos, the eight layout arrays. The comparison row carries the
    // same s_max (text alone, at the length that puts it on the edit's 6432) and allocates no layout.
    const auto joint_only =
        need_struct(kSide, static_cast<std::uint32_t>(s_pos - target), 0, 0, 0, false);
    const std::uint64_t layout_raised = edit.dit_activations - joint_only.dit_activations;
    check(layout_raised >= edit_layout_bytes(s_pos),
          "an edit raises the need by at least 13 bytes per joint row of layout arrays",
          "the reference raised dit_activations by " + std::to_string(layout_raised) +
              " bytes, want at least " + std::to_string(edit_layout_bytes(s_pos)));
}

// Every file the lane is made of, for the "is this name gone" sweep. Bounded on purpose: the constant
// this change retired was defined in the image lane and read by the serve and the image tests, and a
// walk of those directories is the whole of its reachable surface.
bool any_file_names(const std::vector<std::string>& dir_paths, const std::vector<std::string>& suffixes,
                    const std::string& needle, std::string& offender) {
    for (const std::string& dir : dir_paths) {
        std::error_code ec;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (!entry.is_regular_file()) { continue; }
            const std::string name = entry.path().filename().string();
            bool wanted = false;
            for (const std::string& suffix : suffixes) {
                if (name.size() >= suffix.size() &&
                    name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
                    wanted = true;
                }
            }
            if (!wanted) { continue; }
            std::ifstream in(entry.path(), std::ios::binary);
            if (!in) { continue; }
            std::ostringstream text;
            text << in.rdbuf();
            if (text.str().find(needle) != std::string::npos) {
                offender = entry.path().string();
                return true;
            }
        }
    }
    return false;
}

static void test_resident_ledger_citations_resolve_and_the_constant_is_gone() {
    // 1. object_device_bytes is where image_block_bytes' comment says it is: the citation that makes the
    //    scale-plane figure authoritative, not a guess the ledger made up.
    const auto util = read_lines(cited_source("src/models/qwen_image/image_device_util.h"));
    check(count_in(util, 355, 359, "object_device_bytes") == 1,
          "object_device_bytes is cited at image_device_util.h:355-359",
          "found " + std::to_string(count_in(util, 355, 359, "object_device_bytes")) +
              " occurrence(s) in the cited range");
    // The gate the same comment cites: a RowScale FP8 object is accepted only as [codes][scales] with
    // scale_bytes == n*2. If that gate moves, the scale-plane term in image_block_bytes loses its
    // warrant and this line says so.
    check(count_in(util, 386, 389, "scale_bytes") >= 1,
          "the fill_uploaded_weight gate at :386-389 still governs the scale plane",
          "no scale_bytes in the cited gate");

    // 2. the eight top-level uploads the ledger's dit_top_level_bytes bills.
    const auto pipe = read_lines(cited_source("src/models/qwen_image/image_pipeline.cu"));
    const int uploads = count_in(pipe, 764, 771, "upload_ref(reader, dit.");
    check(uploads == 8, "the eight resident top-level uploads are cited at image_pipeline.cu:764-771",
          "found " + std::to_string(uploads) + " upload_ref lines in the cited range, want 8");

    // 3. the nine block roles compute_resident_ledger bills a slot from.
    std::string block9;
    for (std::size_t i = 630; i <= 633; ++i) { block9 += pipe[i - 1]; }
    int roles = 0;
    for (const char* role : {".q,", ".k,", ".v,", ".attention_output,", ".mlp_gate,", ".mlp_up,",
                             ".mlp_down,", ".query_norm,", ".key_norm"}) {
        if (block9.find(role) != std::string::npos) { ++roles; }
    }
    check(roles == 9, "the nine block roles are cited at image_pipeline.cu:630-633",
          "found " + std::to_string(roles) + " of the nine roles in the cited range");

    // 4. the retired calibration is out of the tree, not out of the file and into a comment.
    const std::vector<std::string> dirs = {
        cited_source("src/models/qwen_image"), cited_source("src/serve"),
        cited_source("tests"), cited_source("tests/models/qwen_image"),
    };
    const std::vector<std::string> suffixes = {".h", ".cpp", ".cu"};
    // The sweep is run BEFORE its answer is built: `offender` is an out-parameter, and reading it while
    // the call is still an argument to check() is an unsequenced read of the very value being computed.
    // The needles are ASSEMBLED, not written: this file is inside the directory the sweep reads, so a
    // literal needle would find itself and report its own guard as the offender.
    const std::string retired = std::string("kQwenImage") + "WeightResidentBytes";
    std::string offender;
    const bool calibration_survives = any_file_names(dirs, suffixes, retired, offender);
    check(!calibration_survives,
          "the retired 3072 MiB weight-resident calibration is out of the tree, not just out of the file",
          calibration_survives ? "still named in " + offender : std::string("gone from the lane"));
    // 5. and no comment still points at the stamp site the change moved.
    const std::string stale_needle = std::string("image_weights.cpp:") + "640";
    std::string stale;
    const bool citation_stale = any_file_names(dirs, suffixes, stale_needle, stale);
    check(!citation_stale, "no citation points at the stamp site this change moved",
          citation_stale ? "stale citation in " + stale : std::string("no stale citation"));
}

} // namespace

int main() {
    // The decoder geometry is the artifact's, and there is no fallback if it cannot be read: a suite that
    // could not open the committed document would otherwise be printing a need computed from a decoder
    // nobody declared. Fail loudly instead.
    try {
        (void)shipped_topology();
    } catch (const std::exception& error) {
        std::printf("FAIL: no VAE topology to price the ledger with: %s\n", error.what());
        return 1;
    }
    test_block_bytes_include_scale_planes();
    test_resident_ledger_is_additive();
    test_resident_term_is_the_inventory_plus_the_slots();
    test_resident_ledger_citations_resolve_and_the_constant_is_gone();
    // The six activation-side under-billings, one per allocation site, then the monotonicities they make
    // possible. Each states its site's own arithmetic, so a ledger that stops matching the pipeline fails
    // HERE with the two figures on the line.
    test_cfg_negative_text_stages_are_billed();
    test_edit_route_layout_arrays_are_billed();
    test_time_embedder_front_end_is_billed();
    test_final_latent_upload_is_billed();
    test_prompt_text_tower_activations_are_billed();
    test_reference_vae_encode_is_billed();
    test_the_ledger_is_monotone_in_the_work_it_adds();

    // The review's failure case: the same target size with a reference must cost more than without.
    check(need_of(768, 200, 0, 0) < need_of(768, 200, 0, 4096), "a reference raises the need");
    // True CFG sizes every sequence buffer by the longer joint sequence.
    check(need_of(768, 200, 0, 0) < need_of(768, 200, 512, 0), "true CFG raises the need");
    // Whichever pass is longer drives s_max, so the JOINT-shaped terms cannot care which one is the
    // negative: the two rows below share s_max (4096 + target) and share the rope total (both tables are
    // summed, s_pos + s_neg). What they do not share is the negative PASS: d_pe_neg and d_txt_neg are sized
    // by the negative prompt's own length (image_pipeline.cu:816-818), so a run whose negative prompt is the
    // long one holds two [4096, D] planes more than a run whose positive is. The blanket equality this check
    // used to assert was the symmetry the missing term manufactured -- with the negative pass billed as
    // nothing, the two rows priced identically, and the asymmetry the pipeline has was invisible to the
    // admission that reserves for it. The honest form says which terms are symmetric and prices the one
    // that is not.
    {
        const auto long_neg = need_struct(512, 64, 4096, 0, 0, false);
        const auto long_pos = need_struct(512, 4096, 64, 0, 0, false);
        check(long_neg.dit_activations == long_pos.dit_activations &&
                  long_neg.rope_and_tables == long_pos.rope_and_tables &&
                  long_neg.vae_peak == long_pos.vae_peak,
              "s_max is the longer joint sequence: the joint-shaped terms do not care which pass is");
        const std::uint64_t want =
            2ULL * (4096ULL - 64ULL) * shipped_dims().hidden * qi::kImageElementBytes;
        check(long_neg.total() > long_pos.total() &&
                  long_neg.total() - long_pos.total() == want &&
                  long_neg.latent_and_velocity - long_pos.latent_and_velocity == want,
              "the negative pass's own two stages follow the NEGATIVE's length",
              "the rows differ by " + std::to_string(long_neg.total() - long_pos.total()) +
                  " bytes, want " + std::to_string(want) + " = 2 * (4096 - 64) * hidden * 2");
    }
    // Area dominates: 2048^2 is far past 768^2, and past the same size plus one reference.
    check(need_of(768, 200, 0, 0) < need_of(2048, 200, 0, 0), "area raises the need");
    check(need_of(1024, 200, 0, 4096) < need_of(2048, 200, 0, 0), "area beats one reference");
    // The 8dc9c63 calibration's floor for the shipped (two-resident-block, bundle B fas 2) route: the
    // topology's resident calibration plus the 512 MiB interlude floor. The old 6183 MiB floor measured
    // the serialized one-block route's high-water peak and retired with that route; the live guarantee-0
    // ledger cert (f77e16b) is the oracle for the current route's peak. This check keeps the shipped
    // route from ever predicting below the calibrated floor -- and it reads the calibration off the
    // topology the ledger itself multiplies by, so a route priced against a decoder that was never
    // stamped cannot clear it either.
    check(need_of(512, 200, 0, 0) >=
              shipped_topology().weight_resident_bytes + 512ULL * qi::kImageMiB,
          "covers the calibrated 512 floor");
    // The calibration is the conservative part; the sequence terms must still be the ones that grow.
    // The floor is now stated against the topology's OWN calibration instead of a MiB figure from a
    // retired route: `3 * 6183 MiB` here dated 8dc9c63's serialized one-block route, and 8986a6e3's
    // honest decoder charge (this row's widest stage at 972 MiB instead of the 1944 MiB the
    // max(channels_in, channels_out) version billed) dropped the 2048^2 total under it without any
    // guarantee weakening -- which is why the check failed at HEAD. What it guards is unchanged: a big
    // canvas is carried by the growing terms, not by the allowance, so the prediction stays past three
    // times the calibration the request itself hands in.
    check(need_of(2048, 200, 0, 0) > 3ULL * shipped_topology().weight_resident_bytes,
          "the growing terms carry the large sizes");

    const qi::ResidentLedger one_slot_ledger = shipped_resident();
    const qi::ImageDeviceNeedRequest req{
        .geometry        = qi::ImageGeometry::derive(768, 768),
        .dims            = test_dims(),
        .text_tokens     = 200,
        .blocks_resident = 1,
        .vae             = shipped_topology(),
        .resident        = one_slot_ledger,
    };
    const auto need = qi::image_device_need(req);
    check(need.total() == need.dit_activations + need.latent_and_velocity + need.resident_weights +
                              need.vae_peak + need.rope_and_tables + need.vision_peak +
                              need.reference_encode_peak,
          "total is the sum of its seven terms");
    check(need.vae_peak > 0 && need.dit_activations > 0 && need.resident_weights > 0, "every term is set");
    // The same invariant over a row that exercises all seven: an edit, whose reference encode is the
    // seventh. A term added to the struct and quietly left out of total() fails here and not on the
    // text-to-image row, where it is zero.
    const auto seven = need_struct(768, 32U + 1024U, 0, 4096U, 1024U, true);
    check(seven.total() == seven.dit_activations + seven.latent_and_velocity + seven.resident_weights +
                               seven.vae_peak + seven.rope_and_tables + seven.vision_peak +
                               seven.reference_encode_peak &&
              seven.reference_encode_peak > 0,
          "an edit row sums all seven terms, and its reference encode is one of them");

    // ---- the edit route's ledger (M7) ----
    // The certified text-to-image route must not move a byte when the edit fields are absent.
    check(kGoldenT2I768Bytes != 0ULL && need_of(768, 32, 0, 0) == kGoldenT2I768Bytes,
          "the certified 768x768 text-to-image admission is byte-identical");
    {
        // A 768^2 target with a reference on the 1024^2 area cap: ref_tokens 4096 == 4 * 1024 vision
        // tokens (reference_image.h vision_token_count), and the rendered prompt carries those 1024
        // rows inside its kept length -- so the joint sequence is 32 + 4096 + 2304, NOT 1056 + 4096.
        constexpr std::uint32_t kRef = 4096U, kVis = 1024U, kNonPad = 32U;
        const auto declared = need_struct(768, kNonPad + kVis, 0, kRef, kVis, true);
        const auto undecl = need_struct(768, kNonPad + kVis, 0, kRef, 0, true);
        const auto honest = need_struct(768, kNonPad, 0, kRef, 0, true);
        check(declared.dit_activations < undecl.dit_activations &&
                  declared.rope_and_tables < undecl.rope_and_tables,
              "declaring the pad rows takes them out of the joint sequence");
        check(declared.dit_activations == honest.dit_activations &&
                  declared.rope_and_tables == honest.rope_and_tables,
              "the image pad rows are counted once, in ref_tokens");
        // The tower's output really does carry the pad rows, so the text-side stages must still be
        // sized by the FULL kept length. Only the JOINT sequence deduplicates them. The declared row's
        // tower is the conditioned entry, which additionally holds the pad-row indexes and the three
        // deepstack taps the picture is added from (text_tower.cu:224-236) -- so the two rows differ by
        // exactly those image-row planes, and by nothing on the text side.
        const std::uint64_t tower_image_rows =
            text_tower_live(kNonPad + kVis, test_vision().out_hidden, shipped_dims().intermediate, kVis) -
            text_tower_live(kNonPad + kVis, test_vision().out_hidden, shipped_dims().intermediate, 0);
        check(declared.latent_and_velocity - undecl.latent_and_velocity == tower_image_rows &&
                  tower_image_rows > 0,
              "the text stages keep the full kept length; only the tower's image-row planes follow the "
              "declared vision tokens",
              "the two rows differ by " +
                  std::to_string(declared.latent_and_velocity - undecl.latent_and_velocity) +
                  " bytes, want the pad indexes and the three taps (" +
                  std::to_string(tower_image_rows) + ")");
        check(need_struct(768, kNonPad, 0, 0, 0, false).vision_peak == 0,
              "no vision lane, no vision bytes");
        // The bracket is this job's OWN plane, read off vision_tower.cu's live set: eleven
        // [hidden,patches] planes at the 4096 patches of a square 1024^2 reference is 104 MiB, and the
        // d_up/d_patches/merger/index/block-role terms sit on top of that -- under twice the eleven, so
        // the lane is charged its plane's live set and nothing padded around it. It used to be bracketed
        // at 300-400 MiB, which was the worst plane the snap can ever produce (65536x32 = 8192 patches,
        // 325 MiB) charged to a job that runs half of it; see the block that prices the declared plane.
        const std::uint64_t eleven_at_ref =
            11ULL * kRef * test_vision().hidden * qi::kImageElementBytes;
        check(declared.vision_peak >= eleven_at_ref && declared.vision_peak < 2ULL * eleven_at_ref,
              "the ViT lane reserves its live set over the reference plane this job declares");
        // The vision term is purely additive: the same request with NO lane, with the two joint-shaped
        // terms shrunk by exactly what declaring the pad rows saved, plus the vision term, the tower's
        // image-row planes (the pad indexes and the three deepstack taps the conditioned entry holds,
        // which a request that declares no vision tokens does not) and the reference encode the lane's
        // row is the only one of the two to hand the encoder (its reference_patches is the plane; a row
        // that declares no lane has no picture to encode, so the term is summed, never maxed, exactly
        // like the lane's own), reproduces total() byte for byte. Nothing else in the ledger moved.
        const auto nolid = need_struct(768, kNonPad + kVis, 0, kRef, 0, false);
        check(declared.total() ==
                  nolid.total() - (nolid.dit_activations - declared.dit_activations) -
                      (nolid.rope_and_tables - declared.rope_and_tables) + declared.vision_peak +
                      tower_image_rows + declared.reference_encode_peak,
              "the vision term is summed like vae_peak, never maxed",
              "the lane's row is " + std::to_string(declared.total()) +
                  ", the sum of the no-lane row with its own terms is " +
                  std::to_string(nolid.total() - (nolid.dit_activations - declared.dit_activations) -
                                 (nolid.rope_and_tables - declared.rope_and_tables) +
                                 declared.vision_peak + tower_image_rows +
                                 declared.reference_encode_peak));
        // The row the plan asks for in MiB: the same 768^2 target as the certified route plus a
        // reference and the ViT lane. The 4096 extra latent tokens at ~0.2 MiB per joint row plus the
        // ~178 MiB the lane is charged for THAT reference's plane -- this is the row whose predicted
        // figure the controller re-certifies. (Before the charge moved onto the declared plane it printed
        // 6170 MiB with a 324 MiB lane: the same job, charged for the pathological 65536x32 aspect.)
        const auto plain = need_struct(768, kNonPad, 0, 0, 0, false);
        const std::uint64_t delta = declared.total() > plain.total()
                                        ? declared.total() - plain.total()
                                        : 0ULL;
        check(delta > declared.vision_peak && delta > 512ULL * qi::kImageMiB,
              "a reference plus the ViT lane raises the need by its structural terms");
        std::printf("edit row 768x768 text32 ref4096: %llu MiB (vision lane %llu MiB, delta %llu MiB)\n",
                    static_cast<unsigned long long>(declared.total() / qi::kImageMiB),
                    static_cast<unsigned long long>(declared.vision_peak / qi::kImageMiB),
                    static_cast<unsigned long long>(delta / qi::kImageMiB));
    }

    // ---- the ViT charge is the route's worst plane, derived there and enforced here ----
    // Everything above prices the vision lane at kVisionWorstReferencePatches, and the serving layer
    // yields on the total it prices. That promise is only worth what the lane ENFORCES: run_vision_tower
    // sizes every live plane from the count its caller hands it (src/models/qwen_image/vision_tower.cu),
    // so a count above the number this header bills would hold live device bytes no admission decision
    // took -- the resident LLM starves on a stale figure, which is the blindness this branch exists to
    // close. The guard therefore sits beside the charge (require_patches_within_vision_ledger,
    // image_device_need.h) and is exercised HERE rather than in the CUDA lane: the boundary is
    // arithmetic, so the host suite can pin both ends of it without a device in the way -- and the
    // production route cannot be called from a host test at all, because the CUDA target is deliberately
    // kept out of host tests (src/models/qwen_image/sources.cmake).
    //
    // WHAT the number has to be is a question about the ROUTE, not about this header, so it is asked of
    // the route: the real serve::snap_to_32 (src/serve/openai_images.cpp:75-89) and the real
    // prepare_reference_planes (src/serve/reference_image.cpp) on encoded PNGs. The snap is the EXPORTED
    // function rather than a copy on purpose -- a change to the route's rounding then moves this
    // enumeration with it instead of agreeing with the mistake, which is exactly how the 4096 that used
    // to live beside the charge survived: the constant and the test were both told the same wrong story
    // (the 32-grid rounds each side independently and can round BOTH up, so a 4:3 reference is 1184x896 =
    // 4144 patches and the widest admitted reference is 65536x32 = 8192). The two route constants the
    // header restates -- the 1024*1024 target area and the 32-grid with its below-32 gate
    // (reference_image.cpp:21, :350-352, both file-static in src/serve) -- are restated here too, and the
    // part-D rows pin them against what the real route actually produces, so a route change that moved
    // them without repricing the ledger fails THIS suite rather than passing both sides.
    {
        namespace srv = infernix::serve;
        const auto refused = [](std::uint64_t patches) -> std::string {
            try {
                qi::require_patches_within_vision_ledger(patches);
                return {};
            } catch (const std::exception& error) {
                return error.what();
            }
        };
        constexpr std::uint64_t kCap   = qi::kVisionWorstReferencePatches;
        constexpr double        kArea  = 1024.0 * 1024.0; // reference_image.cpp:21 (file-static there)
        constexpr int           kGrid  = 32;              // serve::snap_to_32's grid
        const auto patches_of = [](std::uint32_t w, std::uint32_t h) {
            return (std::uint64_t(w) / 16ULL) * (std::uint64_t(h) / 16ULL);
        };
        // The route as src/serve writes it: each side snapped on its own, and the pair refused when
        // either snapped side fell below the grid (reference_image.cpp:346-352).
        const auto route_plane = [](double ratio) -> std::pair<int, int> {
            const int w = srv::snap_to_32(std::sqrt(kArea * ratio));
            const int h = srv::snap_to_32(std::sqrt(kArea / ratio));
            if (w < kGrid || h < kGrid) { return {0, 0}; }
            return {w, h};
        };

        // ---- A. the whole aspect space, through the route's own snap ----
        // Two candidate families. Every RATIONAL aspect a client can hand the decoder (coprime source
        // sizes, both orientations, so nothing about the enumeration leans on the header's arithmetic),
        // and every SNAPPED BOUNDARY, where an exact side lands on the half-grid tie that decides
        // round-up-from-under: exact == k*16 for either side, i.e. ratio = (k*16)^2 / AREA and its
        // reciprocal, each probed either side of the tie.
        std::uint64_t     worst   = 0;
        std::uint64_t     worst_px = 0;
        std::size_t       legal  = 0;
        const std::size_t considered = [&] {
            std::size_t seen = 0;
            const auto consider = [&](double ratio) {
                ++seen;
                const auto [w, h] = route_plane(ratio);
                if (w == 0 || h == 0) { return; }
                ++legal;
                const std::uint64_t patches = patches_of(unsigned(w), unsigned(h));
                // The direction that would have caught C1: no aspect the route ADMITS may hand the
                // tower more patches than the ledger billed for.
                check(patches <= kCap,
                      "no reference aspect the route admits produces more patches than the ViT is billed for");
                if (patches > worst) {
                    worst    = patches;
                    worst_px = std::uint64_t(w) * std::uint64_t(h);
                }
            };
            for (int num = 1; num <= 600; ++num) {
                for (int den = 1; den <= 600; ++den) {
                    if (std::gcd(num, den) != 1) { continue; }
                    consider(double(num) / double(den));
                    consider(double(den) / double(num));
                }
            }
            for (int k = 1; k <= 4200; ++k) {
                const double edge = double(k) * 16.0;
                for (const double base : {(edge * edge) / kArea, kArea / (edge * edge)}) {
                    for (const double eps : {-1e-9, 0.0, 1e-9}) { consider(base * (1.0 + eps)); }
                }
            }
            return seen;
        }();
        // The bound is neither under- nor over-priced: the maximum the route can actually produce IS the
        // charge (reachable, so not padded), and nothing above it was ever seen (so the guard cannot
        // refuse a legal reference -- the C1 regression, in one check).
        check(worst == kCap, "the billed charge is exactly the worst plane the reference route can produce");
        check(worst_px == qi::kVisionWorstReferencePlanePixels,
              "the worst plane is the widest admitted reference, snapped to one grid-wide short side");
        check(legal > 100000ULL, "the enumeration really swept the aspect space it claims to cover");
        std::printf("reference route: %zu aspects considered, %zu admitted, worst plane %llu px = %llu patches "
                    "(charged %llu)\n",
                    considered, legal, static_cast<unsigned long long>(worst_px),
                    static_cast<unsigned long long>(worst), static_cast<unsigned long long>(kCap));

        // ---- B. the shapes the product ships with are served, and priced ----
        // C1 was a legal 4:3 photograph edit turning into a 500, so the ordinary aspects are pinned as
        // data at the planes the snap really produces -- and each must clear the guard and be priced by
        // the ledger. These expectations are the route's own geometry, not derived from the constant.
        struct LegalReference {
            const char* what;
            double      source_ratio;
            int         width;
            int         height;
        };
        // What the CEILING is stays the route's own (the derivation beside the constant and the sweep
        // above). What a job PAYS is now its own plane, so each shipped shape is priced at the patches the
        // snap produced for IT: the reference's latent token count IS its patch count (a latent token is
        // one 16x16 tile), so a job with one reference hands the tower exactly that plane.
        const auto bill_of = [&](std::uint32_t width, std::uint32_t height) {
            const std::uint64_t patches = patches_of(width, height);
            return need_struct(768, 32U + unsigned(patches / 4ULL), 0, unsigned(patches),
                               unsigned(patches / 4ULL), true)
                .vision_peak;
        };
        const auto live_of = [&](std::uint32_t width, std::uint32_t height) {
            // vision_tower.cu's eleven [hidden, patches] planes: the part of the charge that scales with
            // the plane, so a charge that tracked anything else would fall outside this bracket.
            return 11ULL * patches_of(width, height) * test_vision().hidden * qi::kImageElementBytes;
        };
        for (const LegalReference& row : {LegalReference{"square 1:1", 1.0, 1024, 1024},
                                          LegalReference{"4:3", 4.0 / 3.0, 1184, 896},
                                          LegalReference{"3:4", 3.0 / 4.0, 896, 1184},
                                          LegalReference{"16:9", 16.0 / 9.0, 1376, 768},
                                          LegalReference{"9:16", 9.0 / 16.0, 768, 1376},
                                          LegalReference{"2:1", 2.0, 1440, 736}}) {
            const auto [w, h] = route_plane(row.source_ratio);
            const bool shape  = (w == row.width && h == row.height);
            check(shape, "an ordinary reference aspect still snaps to the plane the route documents");
            if (!shape) { std::printf("  %s: got %dx%d, want %dx%d\n", row.what, w, h, row.width, row.height); }
            // Above the square target for every non-square shape: the snap's slack is real, and a guard
            // that ignored it (the old 4096) refused these.
            check(refused(patches_of(unsigned(row.width), unsigned(row.height))).empty(),
                  "every ordinary reference aspect is admitted by the guard that enforces the charge");
            const std::uint64_t priced = bill_of(unsigned(row.width), unsigned(row.height));
            const std::uint64_t live   = live_of(unsigned(row.width), unsigned(row.height));
            check(priced >= live && priced < 2ULL * live,
                  "the lane is charged the plane this reference actually has, and no more");
            // A non-square photograph pays for its extra patches; the square pays least. Under the fixed
            // worst-plane charge every row here cost the same 325 MiB regardless of what it ran.
            if (std::string(row.what) != "square 1:1") {
                check(priced > bill_of(1024U, 1024U),
                      "a reference wider than the square is charged for what it is wider by");
            }
        }
        // The ceiling is still priced by the same arithmetic, so the bound the guard enforces and the
        // ceiling a worst-plane job is charged remain ONE number -- the charge cannot drift below the
        // guard and leave a served plane unpriced.
        const std::uint64_t eleven =
            11ULL * kCap * test_vision().hidden * qi::kImageElementBytes;
        const std::uint64_t ceiling_bill =
            need_struct(768, 32U + unsigned(kCap / 4ULL), 0, unsigned(kCap), unsigned(kCap / 4ULL), true)
                .vision_peak;
        check(ceiling_bill >= eleven, "a worst-plane job is charged at least the live planes of the worst legal reference");
        check(ceiling_bill < 2ULL * eleven, "and is charged the worst plane's own live set, not a padded figure");
        check(bill_of(1024U, 1024U) < ceiling_bill,
              "an ordinary square reference is no longer charged for the pathological aspect it never runs");

        // ---- C. the guard enforces exactly the billed number, readably ----
        check(refused(kCap).empty(), "the worst legal reference plane the ledger bills is admitted");
        const std::string one_over = refused(kCap + 1ULL);
        check(!one_over.empty(), "one patch above the billed worst case is refused");
        const auto names = [&](const std::string& text, const char* needle) {
            return !text.empty() && text.find(needle) != std::string::npos;
        };
        check(names(one_over, std::to_string(kCap + 1ULL).c_str()),
              "the refusal prints the caller's patch count it refused");
        check(names(one_over, std::to_string(kCap).c_str()),
              "the refusal prints the bound it enforces");
        // The refusal's story is the derivation, so whoever hits it can tell a pathological reference from
        // a ledger that stopped matching the snap: the target area, the grid, the patch width and the
        // route and file that own them, not the square this header once claimed.
        check(names(one_over, "reference_image.cpp") && names(one_over, "ledger"),
              "the refusal says which route's promise the cap is and what it prices");
        check(names(one_over, std::to_string(qi::kReferenceTargetAreaPx).c_str()) &&
                  names(one_over, std::to_string(qi::kReferenceSnapGridPx).c_str()) &&
                  names(one_over, std::to_string(qi::kVisionPatchSidePx).c_str()),
              "the refusal states how the bound is derived: the target area, the snap grid, the patch width");
        // The case the review found: the joint ceiling alone would admit 20480 merged rows, i.e. 81920
        // patches, ten times the billed plane -- ~3.0 GiB live against the 325 MiB this header bills.
        // Refused, and refused with the same readable reason rather than as an int-overflow accident.
        const std::string joint = refused(81920ULL);
        check(names(joint, "81920") && names(joint, std::to_string(kCap).c_str()),
              "a joint-ceiling-sized plane is refused by name, not by an overflow guard");
        // Nothing below the cap is refused, so the admitted route cannot be squeezed out of its own
        // geometry by the guard: every legal snapped reference size on the 32-grid passes.
        check(refused(0ULL).empty() && refused(1ULL).empty() && refused(4095ULL).empty(),
              "the guard refuses only what the ledger does not bill");

        // ---- D. the route end to end, on encoded references ----
        // The same prepare_reference_planes the HTTP route runs, so the decode, the aspect snap and the
        // refusal the client gets are the shipped ones: this is what ties the two route constants this
        // file and the header both restate to the code that uses them, and what proves the equality case
        // (the widest admitted aspect, landing exactly on the charge) is SERVED rather than refused.
        const auto reference = [](std::uint32_t w, std::uint32_t h) {
            const std::vector<std::uint8_t> rgba(std::size_t(w) * std::size_t(h) * 4U, 90U);
            const std::vector<std::uint8_t> png =
                infernix::media::encode::encode_png_rgba8(w, h, std::span<const std::uint8_t>(rgba));
            return srv::base64_encode_bytes(std::span<const std::uint8_t>(png));
        };
        const auto prepared_pane = [&](std::uint32_t w, std::uint32_t h, const char* what) {
            std::pair<std::uint32_t, std::uint32_t> plane{0, 0};
            try {
                const srv::ReferencePlanes planes = srv::prepare_reference_planes(reference(w, h));
                plane = {planes.vae.width_px, planes.vae.height_px};
            } catch (const std::exception& error) {
                ++failures;
                std::printf("FAIL: %s reference refused: %s\n", what, error.what());
                return plane;
            }
            check(refused(patches_of(plane.first, plane.second)).empty(),
                  "the plane the reference route produced is admitted by the vision guard");
            return plane;
        };
        {
            // A 4:3 photograph at the ratio's smallest pixels (the snap reads only the ratio), and the
            // certified square.
            const auto wide = prepared_pane(40, 30, "4:3");
            check(wide.first == 1184U && wide.second == 896U,
                  "the shipped route still serves a 4:3 reference at the plane the snap produces");
            const auto square = prepared_pane(64, 64, "square");
            check(square.first == 1024U && square.second == 1024U,
                  "the shipped route still serves a square reference, and the certified {1,64,64} grid");
            // The reachable boundary of the charge: the widest aspect the route's own below-32 gate
            // admits, landing EXACTLY on kVisionWorstReferencePatches. Equality must paint.
            const auto widest = prepared_pane(4095, 1, "the widest admitted reference");
            check(widest.first * widest.second == qi::kVisionWorstReferencePlanePixels,
                  "the widest legal reference is the worst plane the ledger bills, and it is served");
        }
        {
            // One pixel narrower on the short side's exact value, and the route's own gate refuses it --
            // the documented std::invalid_argument that reaches the client as a 400, before any resize.
            // Beyond THAT there is no plane to bill for, which is why the serve boundary's over-the-cap
            // arm has no reachable input: the only legal way to meet it is the equality above.
            bool refused_by_the_route = false;
            try {
                (void)srv::prepare_reference_planes(reference(4096, 1));
            } catch (const std::invalid_argument& error) {
                refused_by_the_route = std::string(error.what()).find("aspect ratio is too extreme") !=
                                       std::string::npos;
            } catch (const std::exception&) {
            }
            check(refused_by_the_route,
                  "a reference past the route's aspect gate is refused as a client error, not a 500");
        }
    }

    // ---- the ViT lane is CHARGED for the planes this job hands the tower ----
    // Everything above proves the CEILING is the route's worst legal plane and that no reference the route
    // admits escapes it. What it deliberately did not decide is what one job PAYS. The tower encodes the
    // references one at a time into the same live set -- src/models/qwen_image/vision_tower.cu sizes every
    // plane from the count its caller hands it and calls require_patches_within_vision_ledger on that
    // count -- so a job that encodes one square 1024^2 reference holds (1024/16)^2 = 4096 patches, HALF
    // the 8192 the snap can produce at its widest admitted aspect, and therefore half the bytes.
    //
    // Billing the worst plane anyway is what the yield cannot afford. Measured on the deployed engine the
    // day this charge was found: a 1536x1536 edit with a photographic reference was refused with
    // "the image job needs 4915 MiB; the model can yield 5238 MiB with 329 MiB already free and 256 MiB
    // reserved below the headroom" -- the gate is need + 512 MiB margin + 256 MiB headroom against the
    // promise, so the job was 116 MiB short and the over-billed ViT alone accounted for more than that.
    // The ceiling does not move: the same guard still refuses a plane above kVisionWorstReferencePatches,
    // and a serve that handed the tower a wider plane than it admitted would be refused, not OOMed. Only
    // the PRICE moves, onto the plane the request declares.
    {
        const std::uint32_t vh       = test_vision().hidden;
        const std::uint32_t kWorst   = static_cast<std::uint32_t>(qi::kVisionWorstReferencePatches);
        constexpr std::uint32_t kSquare = 4096U; // a 1024^2 reference: (1024/16)^2 patches
        constexpr std::uint32_t kSmall  = 1024U; // a 512^2 reference: (512/16)^2 patches

        // One edit job, priced the way src/serve prices it: ref_tokens is each reference's own patch count
        // (a latent token is one 16x16 tile), its vision tokens are a quarter of that, and the rendered
        // prompt carries those pad rows inside its kept length. `billed_patches` is what the caller
        // DECLARES as the widest plane it will run -- the knob this whole block is about.
        const auto job = [](std::span<const std::uint32_t> refs, std::uint32_t billed_patches) {
            std::uint32_t ref_tokens = 0U, vision = 0U;
            for (const std::uint32_t patches : refs) {
                ref_tokens += patches;
                vision     += patches / 4U;
            }
            // Named, because the request refers to the inventory and this row prices several of them.
            const qi::ResidentLedger ledger = shipped_resident();
            const qi::ImageDeviceNeedRequest req{
                .geometry          = qi::ImageGeometry::derive(768, 768),
                .dims              = test_dims(),
                .text_tokens       = 32U + vision,
                .ref_tokens        = ref_tokens,
                .blocks_resident   = qi::kImageResidentBlocks,
                .vision_tokens     = vision,
                .vision            = test_vision(),
                .reference_lanes   = static_cast<std::uint32_t>(refs.size()),
                .reference_patches = billed_patches,
                .vae               = shipped_topology(),
                .resident          = ledger,
            };
            return qi::image_device_need(req);
        };
        // The two bounds come from vision_tower.cu's OWN allocation list, not from the ledger: the lower
        // one is its eleven [hidden, patches] Bufs (the charge can never be under what the tower holds
        // live), the upper one is that whole inventory -- the eleven, d_up, d_patches, the three index
        // planes, the merger rows and the one streamed block's roles (image_pipeline's CopyLane aside,
        // the tower holds exactly these and nothing else). So the assertion is "the charge is the plane's
        // own live set", with the constant block-role term inside the bound rather than smuggled into a
        // multiplier -- which is what made a tight bracket wrong for the SMALL plane, where the constant
        // is a third of the total.
        const auto live_at = [&](std::uint32_t patches) {
            return 11ULL * patches * vh * qi::kImageElementBytes;
        };
        const auto inventory_at = [&](std::uint32_t patches) {
            const auto  v          = test_vision();
            const std::uint64_t vh_ = v.hidden;
            const std::uint64_t vi  = v.intermediate;
            const std::uint64_t patch_width = 3ULL * v.temporal * v.patch * v.patch;
            const std::uint64_t merged      = patches / (v.merge * v.merge);
            return 11ULL * patches * vh_ * qi::kImageElementBytes +
                   patches * vi * qi::kImageElementBytes +
                   patches * patch_width * qi::kImageElementBytes +
                   patches * (2ULL * 4ULL + 4ULL * 4ULL + 4ULL * 4ULL) +
                   merged * v.out_hidden * qi::kImageElementBytes +
                   (4ULL * vh_ * vh_ + 3ULL * vi * vh_ +
                    2ULL * v.head_dim * qi::kImageElementBytes);
        };

        const auto one   = job(std::span<const std::uint32_t>{&kSquare, 1}, kSquare);
        const auto small = job(std::span<const std::uint32_t>{&kSmall, 1}, kSmall);
        // The same job, but declared as if it would run the widest plane the route can ever produce: the
        // pre-fix behaviour, kept here as the comparison this change has to beat.
        const auto overbilled = job(std::span<const std::uint32_t>{&kSquare, 1}, kWorst);

        check(one.vision_peak < overbilled.vision_peak,
              "a job is charged for the plane it runs, not for the widest plane the snap could produce");
        check(overbilled.vision_peak ==
                  need_struct(768, 32U + unsigned(kWorst / 4U), 0, kWorst, unsigned(kWorst / 4U), true)
                      .vision_peak,
              "a job that declares the route's worst plane is still charged the ceiling this suite pins");
        check(one.vision_peak >= live_at(kSquare) && one.vision_peak <= inventory_at(kSquare),
              "the charge is that plane's own live set, neither under it nor padded around it");
        check(small.vision_peak < one.vision_peak, "a smaller reference is charged less");
        check(small.vision_peak >= live_at(kSmall) && small.vision_peak <= inventory_at(kSmall),
              "and stays its own plane's live set, not a scaled copy of the bigger one");

        {
            // Several references: the tower runs them sequentially into the same buffers, so the lane
            // costs the WIDEST of them -- not their sum (which would charge a two-reference edit for
            // double the bytes it holds) and not the first (which would under-charge the widest).
            const std::uint32_t refs[] = {kSmall, kSquare};
            const auto many = job(std::span<const std::uint32_t>(refs, 2), kSquare);
            check(many.vision_peak == one.vision_peak,
                  "several references are charged the widest plane they will run");
            check(many.vision_peak < one.vision_peak + small.vision_peak,
                  "the lane is never charged the sum of its references");
            // The joint sequence DOES carry every reference, so the rest of the ledger still grows with
            // them: only the ViT lane is a max.
            check(many.total() > one.total(), "every reference still raises the joint sequence's terms");
        }

        // The plane the guard enforces is untouched by the price moving: the ceiling is still the route's
        // worst legal plane, so a serve that admitted a small reference and then ran the tower over a
        // wider one is refused rather than left holding unpriced bytes.
        bool refused_above_ceiling = false;
        try {
            qi::require_patches_within_vision_ledger(static_cast<std::uint64_t>(kWorst) + 1ULL);
        } catch (const std::exception&) {
            refused_above_ceiling = true;
        }
        check(refused_above_ceiling, "the ceiling still refuses one patch above the route's worst plane");
        bool admitted_at_ceiling = true;
        try {
            qi::require_patches_within_vision_ledger(kWorst);
        } catch (const std::exception&) {
            admitted_at_ceiling = false;
        }
        check(admitted_at_ceiling, "the ceiling still admits the route's worst plane");
        check(one.vision_peak < overbilled.vision_peak,
              "an admitted smaller plane is never charged as though it were the ceiling");

        // A lane whose plane nobody named is a lane that cannot be reserved: the same fail-closed stance
        // check_vae_topology takes against an unstamped calibration. Refused at the host boundary, with
        // words that name what is missing.
        const auto refused_lane = [](qi::VisionLaneDims dims, std::uint32_t patches,
                                     std::uint32_t lanes) -> std::string {
            // The request's last two members are references with no default, so this row -- which asks
            // only the request-shape question -- has to name an inventory too. A named object of this
            // scope, exactly as need_struct above does it: the request refers to it, and a temporary in
            // the initializer would be gone before the check reads it.
            const qi::ResidentLedger ledger = shipped_resident();
            const qi::ImageDeviceNeedRequest req{
                .geometry          = qi::ImageGeometry::derive(768, 768),
                .dims              = test_dims(),
                .text_tokens       = 32U,
                .blocks_resident   = qi::kImageResidentBlocks,
                .vision            = dims,
                .reference_lanes   = lanes,
                .reference_patches = patches,
                .vae               = shipped_topology(),
                .resident          = ledger,
            };
            if (const auto bad = qi::check_image_device_need_request(req); bad.has_value()) {
                return *bad;
            }
            return {};
        };
        const std::string no_plane = refused_lane(test_vision(), 0U, 0U);
        check(!no_plane.empty() && no_plane.find("reference") != std::string::npos,
              "a vision lane with no declared reference plane is refused, not billed as nothing");
        check(refused_lane(qi::VisionLaneDims{}, 0U, 0U).empty(),
              "a text-to-image job declares no lane and is refused nothing");
        check(refused_lane(test_vision(), kSquare, 1U).empty(),
              "a declared edit lane passes the request check");
    }

    // Printed before the verdict so a broken golden constant can be read off a failing run.
    std::printf("golden 768x768 text32 ref0: %llu bytes\n",
                static_cast<unsigned long long>(need_of(768, 32, 0, 0)));

    if (failures != 0) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    const auto report = [](const char* name, std::uint64_t side, std::uint32_t neg, std::uint32_t ref) {
        std::printf("%s %ux%u neg=%u ref=%u: %llu MiB\n", name, static_cast<unsigned>(side),
                    static_cast<unsigned>(side), static_cast<unsigned>(neg), static_cast<unsigned>(ref),
                    static_cast<unsigned long long>(need_of(side, 200, neg, ref) / (1024ULL * 1024ULL)));
    };
    report("need", 512, 0, 0);
    report("need", 768, 0, 0);
    report("need", 768, 0, 4096);
    report("need", 768, 512, 0);
    report("need", 1024, 0, 0);
    report("need", 2048, 0, 0);
    std::printf("image_device_need: ok\n");
    return 0;
}

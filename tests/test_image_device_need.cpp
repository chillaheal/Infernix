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
#include "serve/openai_images.h"            // srv::snap_to_latent, srv::image_latent_grid_px
#include "serve/reference_image.h"          // srv::prepare_reference_planes
// The rope inverse the prompt tower uploads is this type's member, and its size is the figure the ledger
// bills at 1024 -- taken from the ops contract that allocates it (text_tower.cu:214), not from a number
// this file adopts.
#include "infernix/image/family.h"          // image::qwen_image_2_1_family().constants
#include "infernix/ops/rope.h"              // ops::PreparedRope::inverse
#include "infernix/ops/linear.h"            // infernix::ops::LinearPolicy
#include "core/weight.h"                    // infernix::QType
#include "ops/linear/fp8/fp8_dispatch.h"    // ops::detail::fp8_linear_workspace_capacity_bytes

#include <algorithm>
#include <array>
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

// The family the serve boots with. The route's geometry is this contract's, not the protocol's: the
// snap grid, the dimension range and the reference cap are read from the selected family's
// FamilyConstants (src/serve/openai_images.h states what it owns and what it does not), so the route
// this suite bills against is enumerated over the family's own numbers. A second family would move
// them, and the ledger would be repriced here rather than quietly matched to a stale 16 and 32.
const infernix::image::FamilyConstants& family_constants() {
    return infernix::image::qwen_image_2_1_family().constants;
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
            "unmodeled %s B (%llu MiB) | inventory %s B (%llu MiB) | [peak bound, unbilled] "
            "vae_decoder_max_operand %s B (%llu MiB) | dit_max_object %s B | dit_max_block_object %s B\n",
            bytes(r.dit_top_level_bytes).c_str(), mib(r.dit_top_level_bytes),
            bytes(r.block_slot_bytes).c_str(), mib(r.block_slot_bytes),
            bytes(r.vae_decoder_bytes).c_str(), mib(r.vae_decoder_bytes),
            bytes(r.vae_encoder_bytes).c_str(), mib(r.vae_encoder_bytes),
            bytes(r.text_tower_bytes).c_str(), mib(r.text_tower_bytes),
            bytes(r.unmodeled_bytes).c_str(), mib(r.unmodeled_bytes),
            bytes(r.inventory_bytes()).c_str(), mib(r.inventory_bytes()),
            bytes(r.vae_decoder_max_operand_bytes).c_str(), mib(r.vae_decoder_max_operand_bytes),
            bytes(r.dit_max_object_bytes).c_str(), bytes(r.dit_max_block_object_bytes).c_str());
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
// planes. The device allocates one BF16 scale per row of every FP8 operand (image_device_util.h:540-542 is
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
//   dit_activations       +148,480  the time embedder's seven buffers (image_pipeline.cu:1052-1059, the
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
//   rope_and_tables       -598,016  NOT untouched: the row that called this term "already numerically
//                                   exact" billed a rope table for a pass this row does not run, and a
//                                   weight upload the resident term bills too. The whole-branch review's
//                                   findings 2 and 4, in the round that re-prices the constant below.
//   resident_weights             0  Task 1's inventory and slots; no weight is re-billed here.
//   vision_peak                  0  no lane on this row.
//   reference_encode_peak        0  no reference on this row: the encoder bills nothing a job does not run.
// Sum of the diff: 148,480 + 6,063,488 = 6,211,968, and every byte of it is a buffer the pipeline allocates
// and no term reserved. Nothing was padded: a reviewer who wants the old number back has to stop billing
// the time embedder's buffers, the prompt tower's nineteen Bufs and the latent the decode is handed -- which
// is the under-billing this closes. The four cert rows (predicted >= measured peak) are re-pinned in task 5.
//
// It moved on 2026-11-29 by +339,738,624 bytes (324 MiB) for Task 3's committed peak, and it moved BACK on
// the review of that commit, to the number above, because that 324 MiB was billed twice. The peak is the
// job's LARGEST SINGLE allocation -- on this row the {288-channel} decode stage's plane over the full canvas,
// 288 * 768 * 768 * 2 = 339,738,624, the same product that reads 2304 MiB at 2048 and is the allocation the
// deployed job died on 17 minutes in -- and that plane is ONE OF THE THREE the vae_peak term above already
// bills for that stage (972 MiB = xup, sc and tfin standing together at image_pipeline.cu:399, :403, :407).
// Summing it into total() charged the row 1296 MiB of decode bytes for the 972 MiB of decode planes the route
// ever allocates. The fix is the brief's own last clause: the pipeline hands the reservation to the stage that
// allocates it, so the plane the decode writes IS the bytes taken at the drot site, the job owns three planes,
// and total() keeps its seven terms. test_predicted_peak_is_the_largest_single_allocation pins both halves of
// that: the peak equals the {288} stage's plane exactly, and vae_peak equals EXACTLY three of them, so a row
// that ever pays for a fourth fails there, by name.
//
// What Task 3 keeps, unchanged, is the early take: the reservation is allocated at the drot site before the
// first DiT step, sized from the caller's admitted number and never recomputed in the pipeline, so a job that
// cannot pay for its own peak still fails in its first second -- and the bytes it pays for are now bytes the
// decode writes, not bytes nobody reads. Because the reservation is one of the planes vae_peak bills, the
// lane's high-water does not move: the cert's rows in
// tests/models/qwen_image/test_image_need_ledger_real.cu are back on their pre-Task-3 pins, and their two
// relational gates (measured <= predicted, predicted >= measured + 512 MiB) are the pre-Task-3 clearances.
// It moved a third time on 2026-12-16, by -598,016 bytes, in the pre-tag fix round of the whole-branch
// review, and every byte of it is inside rope_and_tables -- the term the restatement above called "already
// numerically exact", which was true of the positive table only:
//   * -589,824 = 2304 rows at 256 bytes (64 cos/sin pairs x 2 floats x BF16): the NEGATIVE rope table. This
//     row carries no negative prompt, and the job allocates that table only on the edit route and on a true
//     CFG pass -- a request that asks for a negative pass with an empty prompt is refused before the upload
//     -- so the row billed 2304 rows of a plane the route never creates (the review's finding 2). The term
//     now bills the negative table only where req.negative_tokens says the pass exists, at its own joint
//     length, which is what test_the_rope_tables_follow_the_passes_that_exist pins from both sides.
//   * -8,192 = one D-wide plane at hidden 4096 in BF16: the constants of the term billed FIVE D-wide buffers
//     where the rope scope allocates two, d_ones and d_zeros at 2*D elements each. The fifth was the
//     txt_in_norm upload, which resident_weights bills from the bound reference (compute_resident_ledger's
//     nine top-level roles) -- one byte charged in two terms, at a width the binding does not use (finding
//     4, whose gate is the dims check; test_the_txt_in_width_gate_is_in_the_dims_check pins it).
// Sum of the diff: -598,016, which lands the row on 5,201,476,992 bytes -- the figure this file prints on
// its own report line ("golden 768x768 text32 ref0: 5201476992 bytes"), from which the constant below is
// copied and not re-derived. Nothing was padded to keep the old number: a reviewer who wants 5,202,075,008
// back has to bill a rope table the route never allocates and one of the job's weight uploads a second
// time, which is the double-billing this closes. The rows that DO arm a negative pass move with this too,
// in the other direction and by more: the second table is the joint plane, so an armed row gains the
// target's patches it was never charged (test_cfg_negative_text_stages_are_billed states that figure).
constexpr std::uint64_t kGoldenT2I768Bytes = 5201476992ULL; // this test's own report line, in bytes

// The device holds each RowScale FP8 role as [codes][scales] with one BF16 scale per row
// (image_device_util.h:495-499 and the gate at :456-458). The ledger billed codes only, so a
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

    // THE ONE FIELD THAT IS NOT BILLED AT ALL, and must stay that way (whole-branch review, Important 2).
    // ResidentLedger gained vae_decoder_max_operand_bytes: the widest SINGLE operand the decode graph
    // uploads, which the committed peak needs because the peak needs a max where the account needs a sum
    // (image_weights.h, the block above the field). Those bytes are already billed, in full, by
    // vae_decoder_bytes -- so this field must move total(), inventory_bytes() and the row's admission by
    // EXACTLY NOTHING, while still reaching the peak's arm, which is what the second half of the check
    // demands: a field that was neither billed nor armed would be a field nobody reads.
    {
        qi::ResidentLedger only;
        only.vae_decoder_max_operand_bytes = kProbe;
        const auto hi = need_struct(768, 32, 0, 0, 0, false, &only);
        const auto lo = need_struct(768, 32, 0, 0, 0, false, &zero);
        check(only.total() == 0ULL && only.inventory_bytes() == 0ULL &&
                  need_of(768, 32, 0, 0, &only) == base,
              "the decode graph's widest operand is a PEAK BOUND, not a billed byte: it joins neither "
              "total() nor inventory_bytes(), so it cannot double-bill the operands vae_decoder_bytes pays "
              "for",
              "declared " + std::to_string(kProbe) + " bytes: total " + std::to_string(only.total()) +
                  ", inventory " + std::to_string(only.inventory_bytes()) + ", admission moved " +
                  std::to_string(need_of(768, 32, 0, 0, &only) - base) + " bytes (base " +
                  std::to_string(base) + ")");
        check(hi.predicted_peak >= kProbe && hi.predicted_peak_site == qi::PeakClaimSite::kDecodeOperand &&
                  lo.predicted_peak < kProbe,
              "and it is no decoration either: the arm the field feeds is live, so a reservation that stopped "
              "covering the graph's widest upload fails the row that carries one",
              "with the operand declared the peak is " + std::to_string(hi.predicted_peak) + " bytes at site " +
                  std::to_string(static_cast<int>(hi.predicted_peak_site)) + " (want >= " +
                  std::to_string(kProbe) + " at " +
                  std::to_string(static_cast<int>(qi::PeakClaimSite::kDecodeOperand)) + "), without it " +
                  std::to_string(lo.predicted_peak));
    }

    // THE TWO FIELDS THIS ROUND ADDS, held to the same standard (the review's Important 2: the peak's arm list
    // read none of the binder's weight objects). Each is a PEAK BOUND and nothing more -- DiTWeights'
    // high-water marks, whose bytes are already billed in full by the sums above (the top-level group, and one
    // block's nine roles) -- so a declared byte may move total(), inventory_bytes() and the row's admission by
    // EXACTLY NOTHING. And each must still be LIVE: the arm it feeds has to win the max and name its site,
    // because a field that is neither billed nor armed is a field nobody reads, which is precisely what this
    // pair was before the round that added it. The two sites hand their bytes in the two shapes the lane has:
    // kWeightObject is a resident operand with a Buf of its own (claimed at the upload beside the loop),
    // kBlockObject is a role laid into a slot as a range (observed at the streaming site, claimed by the slot).
    // test_peak_reservation_is_claimed_by_the_site_that_wins drives both shapes, and
    // test_every_peak_winner_has_a_site is the gate that refuses an arm that lost its way to a site.
    {
        std::uint64_t qi::ResidentLedger::* const arms[] = {
            &qi::ResidentLedger::dit_max_object_bytes,
            &qi::ResidentLedger::dit_max_block_object_bytes,
        };
        const qi::PeakClaimSite sites[] = {qi::PeakClaimSite::kWeightObject,
                                           qi::PeakClaimSite::kBlockObject};
        const char* const arm_names[] = {"dit_max_object_bytes", "dit_max_block_object_bytes"};
        for (std::size_t i = 0; i < 2; ++i) {
            qi::ResidentLedger only;
            only.*arms[i] = kProbe;
            const auto hi = need_struct(768, 32, 0, 0, 0, false, &only);
            const auto lo = need_struct(768, 32, 0, 0, 0, false, &zero);
            check(only.total() == 0ULL && only.inventory_bytes() == 0ULL &&
                      need_of(768, 32, 0, 0, &only) == base &&
                      hi.predicted_peak >= kProbe && hi.predicted_peak_site == sites[i] &&
                      lo.predicted_peak < kProbe,
                  "the binder's weight-object figures are peak bounds, unbilled and live: a declared byte "
                  "moves the admission by nothing, and moves the reservation's max to the site that owns it",
                  std::string(arm_names[i]) + ": declared " + std::to_string(kProbe) + " bytes, total " +
                      std::to_string(only.total()) + ", inventory " +
                      std::to_string(only.inventory_bytes()) + ", admission moved " +
                      std::to_string(need_of(768, 32, 0, 0, &only) - base) + " bytes; peak with it " +
                      std::to_string(hi.predicted_peak) + " at site " +
                      std::to_string(static_cast<int>(hi.predicted_peak_site)) + " (want >= " +
                      std::to_string(kProbe) + " at " + std::to_string(static_cast<int>(sites[i])) +
                      "), peak without it " + std::to_string(lo.predicted_peak));
        }
    }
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
// naming the file and the line: "the eight top-level operands the loop keeps resident for the whole job
// (image_pipeline.cu:989-996)", "the same two
// calls the upload makes (object_device_bytes, image_device_util.h:495-500)". A citation that has rotted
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
// at image_pipeline.cu:1643. They are compiled literals, NOT artifact-owned -- the published VaeTopology
// describes the DECODER -- and this suite states them independently of the ledger on purpose: the test
// below is the account that catches a ledger that stopped matching the encoder, and it cannot do that job
// by reading the ledger's own table.
constexpr std::uint32_t kEncCin[5]  = {96, 96, 192, 384, 768};
constexpr std::uint32_t kEncCout[5] = {96, 192, 384, 768, 768};
constexpr int kEncDown = 4;               // the four downsamplers (dcfg's four true `down` flags)
constexpr std::uint32_t kEncMidChannels = 768; // mid_block: two resnets and one attention
constexpr std::uint32_t kEncQuantRows = 128;   // conv_out/quant_conv: [mean | logvar], kEncoderLatentRows
                                                // at image_pipeline.cu:1590, twice the plane sampled

// ---- the reference encode, restated from the buffers the kernel allocates ----
//
// encode_reference_image (image_pipeline.cu:1575-1749) runs the encoder over the reference's OWN pixels:
// the input pixels d_img (4 channels at the full side, retired at image_pipeline.cu:1639 the moment
// conv_in's output exists), conv_in 4 -> 96 at the full side (image_pipeline.cu:1634-1637), five
// ResidualDownBlocks on the table above (image_pipeline.cu:1644-1683), the mid block's resnet /
// single-head attention / resnet (image_pipeline.cu:1685-1689), then norm_out, conv_out to 128, the
// token-major transpose and quant_conv (image_pipeline.cu:1692-1715). `vg.alloc` takes a fresh device
// buffer per plane and `vg.retire` frees it as soon as its last consumer is enqueued, so the cost is the
// widest set of planes standing at ONE instant.
//
// WHAT THIS IS, AND WHAT IT IS NOT. Every term below is written off image_pipeline.cu's alloc/retire
// lines: it names the buffer it prices and the line that allocates it, and a moment is the SUM of the
// planes that are up at that instant. Not one expression is copied from image_device_need.h. That is the
// point: the first version of these lines transcribed the ledger's coefficient expressions, so a wrong
// coefficient in the ledger was certified by a test that repeated it verbatim -- which is exactly how a
// shortcut window that mirrors no instant in the kernel (3*ci + 2*co: above resnets.0's norm1 window,
// below its norm2 one, and never the max on this table) survived review. Where a figure has no
// independent source at all, it says so below and is labelled a wiring tripwire, not evidence: the
// tower's WIDTHS, the rope row's 64 cos/sin pairs, and td.
struct EncoderMoments {
    std::uint64_t resnets0_norm1; // dresnet :307 (its norm through drms :271-283), shortcut built
    std::uint64_t resnets_norm2;  // dresnet :315, over conv1's t1 (:310)
    std::uint64_t tail;           // the resample tail :1587-1609, or b4's identity add :1612-1614
};

// One down block's three widest instants, at the level's own area. drms (image_pipeline.cu:286-298)
// allocates pm (image_pipeline.cu:288) and po (image_pipeline.cu:290) together, retires pm at
// image_pipeline.cu:293 and allocates chan (image_pipeline.cu:294), so two of its three planes stand
// with the input at any instant, never three -- that is the plane count every moment below uses.
// The three instants for an ARBITRARY (channels_in, channels_out) pair, so the check that prices the
// ledger's window FORM can also ask about a channel table the shipped encoder does not have -- the case
// where an arm set that carries only (ci + 4*co) under-reserves the block.
[[nodiscard]] EncoderMoments encoder_moments_of(std::uint64_t ci, std::uint64_t co,
                                                std::uint64_t level_area, bool has_resample) {
    const std::uint64_t e = qi::kImageElementBytes;
    EncoderMoments m{};
    // resnets.0's norm1 (:307): the block input -- which IS this resnet's own x_dev, since the caller's
    // block_in at :1372 and the dresnet argument at :1373 name ONE device pointer -- at ci, drms' pm and
    // po at ci, and the shortcut's channel-major plane short_dev (:252, live to the retire at :277) at
    // co. When ci == co the shortcut is never built (has_sc is `ci != co` at :1373) and the instant is co
    // planes narrower, so this moment is an upper bound there.
    m.resnets0_norm1 = (3ULL * ci + 1ULL * co) * level_area * e; // x_dev(=block_in) + pm + po, + short_dev
    // a resnet's norm2 (:315): the caller's block_in at ci (live to :1598, the avg_shortcut reads it at
    // :1598), the resnet's own input at its Cin (resnets.0 shares the block_in plane; resnets.1 at :1586
    // holds its own co-wide r beside it, retired inside dresnet at :327), conv1's t1 (:310) at Cout, and
    // drms' pm + po at Cout. tfin (:319) is allocated only AFTER norm2 returns, and n2 retires at :325,
    // so at most one of that pair stands with the transposes: four planes at Cout, not five.
    m.resnets_norm2 = (1ULL * ci + 4ULL * co) * level_area * e;
    // the resample tail (:1587-1609), the only instant with two widths up at once: r at co -- retired at
    // :1595, after the stride-2 conv at :1591-1593 is enqueued -- and the block_in at ci, both at the
    // FULL level area, plus cs (:1589), av (:1596) and x2 (:1600) at the quartered area (:1588 halves the
    // side). b4 has no downsampler (:1587 guards it); its identity-shortcut add at :1612-1614 holds r at
    // co, the block_in at ci and x2 at co, at the full area.
    m.tail = has_resample
                 ? (1ULL * ci + 1ULL * co) * level_area * e +
                       3ULL * co * (level_area / 4ULL) * e
                 : (1ULL * ci + 2ULL * co) * level_area * e;
    return m;
}

// The same three instants at one level of the shipped encoder table.
[[nodiscard]] EncoderMoments encoder_level_moments(int b, std::uint64_t level_area) {
    return encoder_moments_of(kEncCin[b], kEncCout[b], level_area, b < kEncDown);
}

// A level's high-water is its WIDEST moment, never their sum: the moments are sequential in the kernel's
// own order (the shortcut is built before norm1, norm2 runs after conv1, the tail after both resnets) and
// each one's planes are retired before the next is allocated.
[[nodiscard]] std::uint64_t encoder_level_live(int b, std::uint64_t level_area) {
    const EncoderMoments m = encoder_level_moments(b, level_area);
    return std::max(m.resnets0_norm1, std::max(m.resnets_norm2, m.tail));
}

// One named moment of one named level, so the check below can price every level and every instant of it
// against the ledger's single term.
[[nodiscard]] std::uint64_t encoder_moment(int b, int which, std::uint64_t level_area) {
    const EncoderMoments m = encoder_level_moments(b, level_area);
    return which == 0 ? m.resnets0_norm1 : (which == 1 ? m.resnets_norm2 : m.tail);
}

// The stages that run AFTER the last level, so their own widest sets ADD to it:
//   * the mid block's attention (att :332-373) at 7 planes of C = 768: the caller's x_dev (:332, retired
//     at :371 by the residual add), the 3C qkv_tok (:339, retired at :346) and the 3C qkv (:344), which
//     is allocated while qkv_tok is still up. Every later pair is narrower (att_buf :351 with qkv, ot_tok
//     :356, prj_tok :359, prj :364, xn :367), and the block's two resnets (:1622, :1626) are the level
//     shape at Cin = Cout = 768, whose norm2 instant is 5 planes of C.
//   * norm_out's drms (:1629) at 4 planes of C: the input x (retired at :1630), pm (:273), po (:275) and
//     chan (:279). The instant is 3 (chan takes pm's place, :278/:279), so this is the tail's one
//     disclosed over-bill, a plane of C; it is kept in BOTH accounts, so a norm that gains a plane cannot
//     make the admission short, and the check below never claims the site is 4.
//   * the quant head at 2 planes of the 128 rows: conv_out's z (:1634) with quant_conv's token transpose
//     qt (:1644) -- z retires at :1646 -- then qt with qo (:1647), which retires at :1650. Two 128-wide
//     planes up at a time, exactly.
[[nodiscard]] std::uint64_t encoder_tail_live(std::uint64_t final_area) {
    const std::uint64_t e = qi::kImageElementBytes;
    const std::uint64_t att   = (1ULL + 3ULL + 3ULL) * kEncMidChannels * final_area * e;
    const std::uint64_t norm  = (1ULL + 2ULL + 1ULL) * kEncMidChannels * final_area * e;
    const std::uint64_t quant = 2ULL * kEncQuantRows * final_area * e;
    return att + norm + quant;
}

// The encode's live set: the widest level, plus the sequential tail.
[[nodiscard]] std::uint64_t reference_encode_live(std::uint32_t patches, std::uint32_t downscale) {
    if (patches == 0 || downscale == 0) { return 0; }
    const std::uint64_t area = static_cast<std::uint64_t>(patches) * downscale * downscale;
    std::uint64_t peak = 0;
    for (int b = 0; b < 5; ++b) {
        std::uint64_t level_area = area;
        for (int h = 0; h < b; ++h) { level_area /= 4ULL; } // one stride-2 downsampler each, :1376
        peak = std::max(peak, encoder_level_live(b, level_area));
    }
    return peak + encoder_tail_live(area / (1ULL << (2ULL * kEncDown)));
}

// ---- the prompt text tower's live set, restated buffer by buffer ----
//
// tower_forward (text_tower.cu:180-242) sizes every one of its 19 device buffers from S = sD/D, the rows
// it is handed (:184), and frees them only on return; they are allocated ONCE outside the layer loop
// (:238-242) and reused by every layer (:246). The list, as the file writes it:
//   x (:197), dh, dq, dqn, dk32, dv32, dattn, dop, dh2, ddown (:238-242) -> .alloc(sD * 2),   10 planes
//   dk, dv (:239), dkn (:240)                                            -> .alloc(sKV * 2),   3 planes
//   dgate, dup, dhidden (:242)                                           -> .alloc(sI * 2),    3 planes
//   dpos (:206), drows (:225), the deepstack taps (:230-234), dinv (:214) -> the index/tap set
// with sD = S*D, sKV = S*KVW and sI = S*I (:180-186). The counts the figure uses are the LENGTHS of those
// name lists, so the STRUCTURE -- which plane rides which width, and how many of each -- is stated here
// from the file, and a buffer added to (or dropped from) the tower's list moves this expectation.
//
// THE WIDTHS ARE THE LEDGER'S MODEL, NOT THE SITE'S, so they arrive as arguments and are labelled. The
// request carries no TextTowerDims, and image_device_need.h says why: a field the serving layer does not
// fill is an activation the admission stops reserving. It therefore prices sD at the merger's out width
// (the DiT's context_in on the text-only route), sKV at that same hidden (a GQA tower's
// kv_heads*head_dim cannot exceed its hidden) and sI at the DiT's intermediate. Nothing in this file can
// answer for those three claims -- the evidence for them is block (i) of
// tests/models/qwen_image/test_image_resident_ledger.cpp, which reads the bound tower's hidden,
// kv_heads*head_dim and intermediate off the artifact and refuses the ledger the moment a billed width
// falls under one. The width figures here are a WIRING TRIPWIRE: they catch a term that stops reading the
// widths it claims to read; they do not certify that a width is the tower's.
[[nodiscard]] std::uint64_t text_tower_live(std::uint32_t rows, std::uint64_t hidden, std::uint64_t mlp,
                                            std::uint64_t vision_rows) {
    const std::uint64_t s   = rows;
    const std::uint64_t e   = qi::kImageElementBytes;
    const char* const sd_planes[]  = {"x", "dh", "dq", "dqn", "dk32", "dv32", "dattn", "dop", "dh2",
                                      "ddown"};
    const char* const skv_planes[] = {"dk", "dv", "dkn"};
    const char* const si_planes[]  = {"dgate", "dup", "dhidden"};
    // The enumeration is the assertion: count the names, and the coefficients the ledger bills are the
    // counts this list produces.
    check(sizeof(sd_planes) / sizeof(char*) == 10ULL,
          "the tower's sD-wide set is x plus the nine layer planes of :238-242");
    check(sizeof(skv_planes) / sizeof(char*) == 3ULL, "the tower's sKV-wide set is dk, dv, dkn");
    check(sizeof(si_planes) / sizeof(char*) == 3ULL,
          "the tower's sI-wide set is dgate, dup, dhidden");
    const std::uint64_t mlp_width = std::max(mlp, hidden); // the ledger's upper bound, labelled above
    const std::uint64_t planes =
        (sizeof(sd_planes) / sizeof(char*))  * s * hidden * e +
        (sizeof(skv_planes) / sizeof(char*)) * s * hidden * e +   // billed at the hidden: see above
        (sizeof(si_planes) / sizeof(char*))  * s * mlp_width * e;
    // dpos: the site is dpos.alloc(pos.size() * sizeof(int)) (:206) over a vector sized `mrope ? 3 * S :
    // S` (:200): three ints a row on the conditioned M-RoPE entry, ONE int a row on the text-only entry.
    // The ledger bills three a row on every route, so the text-only route -- the certified row's -- is
    // over-billed by 2 * S * 4 bytes. Mirrored here so the test states the same true thing, and labelled:
    // 3*S*4 is the widest of the tower's two entries, not what the text-only route allocates.
    // drows: drows.alloc(pad_rows->size() * sizeof(int)) (:225), one int per pad row.
    // the deepstack taps: one buffer per tap of rows_bits.size() * sizeof(uint16_t) (:230-234), each tap
    //   [vision_rows, hidden] BF16, and the image route hands three of them.
    // dinv: dinv.alloc(sizeof(prepared.inverse)) (:214). The size is the ops contract's own, not a figure
    //   this file invents -- PreparedRope::inverse is double[128] (include/infernix/ops/rope.h:59-63) --
    //   and the check below pins the ledger's literal 1024 to it.
    const std::uint64_t dinv_bytes =
        sizeof(decltype(std::declval<infernix::ops::PreparedRope>().inverse));
    check(dinv_bytes == 1024ULL,
          "the rope inverse the ledger bills at 1024 bytes is the ops type's own size",
          "sizeof(PreparedRope::inverse) is " + std::to_string(dinv_bytes));
    const std::uint64_t indexes =
        3ULL * s * 4ULL +
        vision_rows * 4ULL +
        vision_rows * hidden * e * 3ULL +
        dinv_bytes;
    return planes + indexes;
}

// ---- the DiT's time-embedder front end, buffer by buffer ----
// Allocated once for the whole step loop (image_pipeline.cu:1052-1059) and live beside every joint buffer
// for all of it: d_tproj.alloc(2 * td * 2) at :1001, then s2 = 2 * D at :1002 with d_temb_a (:1003),
// d_temb_a_silu (:1004), d_temb (:1005), d_temb_silu (:1006) and d_nlin (:1008) at s2 * 2 each, and
// d_mod.alloc(4 * D * 2 * 2) at :1007.
//
// td is the artifact's time_embed/linear_1 input width -- the site reads it as Wtl1.w.k (:946) -- and the
// ledger takes it from the published constant kTimeEmbedInputDim. That pairing is pinned where the
// container is on hand: block (b) of tests/models/qwen_image/test_image_resident_ledger.cpp prices the
// bound time_linear_1 at bf16_bytes(hidden, kTimeEmbedInputDim), so the width is the artifact's, not this
// file's; the value here is a wiring tripwire on the term reading it.
[[nodiscard]] std::uint64_t time_embedder_live(std::uint64_t hidden, std::uint64_t td) {
    const std::uint64_t e = qi::kImageElementBytes;
    const char* const s2_buffers[] = {"d_temb_a", "d_temb_a_silu", "d_temb", "d_temb_silu", "d_nlin"};
    check(sizeof(s2_buffers) / sizeof(char*) == 5ULL,
          "the time embedder holds five buffers at s2 = 2 * hidden (:1003-1008)");
    const std::uint64_t s2 = 2ULL * hidden;
    return /* d_tproj, 2*td elements (:1001) */ 2ULL * td * e +
           (sizeof(s2_buffers) / sizeof(char*)) * s2 * e +
           /* d_mod, 4*D*2 elements (:1007) */ 4ULL * hidden * 2ULL * e;
}

// The rest of dit_activations: the per-block scratch and the per-step buffers that ride the joint
// sequence, each named as image_pipeline.cu:999-1062 names it, with the line that allocates it. The
// coefficients 13, 4, 3 and 1 are the LENGTHS of these lists, not the ledger's numbers repeated.
//   block scratch at sD (:950-952), one allocation for the whole loop: b_ln1, b_mod1, b_dq, b_dk, b_dv,
//     b_dqr, b_dkr, b_dattn, b_dattn_out, b_dx1, b_dln2, b_dmod2, b_dmlp_out;
//   block scratch at sMlp (:966-972): b_proj, b_gate, b_hidden;
//   per step at sD: d_joint (:999), d_hb (:1000), d_ln (:1009), d_norm_out (:1010);
//   per step at [s_max, Cin]: d_sample (:1011).
[[nodiscard]] std::uint64_t joint_buffers(std::uint64_t rows, std::uint64_t hidden, std::uint64_t mlp,
                                          std::uint64_t cin) {
    const std::uint64_t e = qi::kImageElementBytes;
    const char* const block_sd[]   = {"b_ln1", "b_mod1", "b_dq", "b_dk", "b_dv", "b_dqr", "b_dkr",
                                      "b_dattn", "b_dattn_out", "b_dx1", "b_dln2", "b_dmod2",
                                      "b_dmlp_out"};
    const char* const step_sd[]    = {"d_joint", "d_hb", "d_ln", "d_norm_out"};
    const char* const block_smlp[] = {"b_proj", "b_gate", "b_hidden"};
    check(sizeof(block_sd) / sizeof(char*) == 13ULL, "thirteen per-block buffers ride sD (:950-952)");
    check(sizeof(step_sd) / sizeof(char*) == 4ULL, "four per-step buffers ride sD (:996-1010)");
    check(sizeof(block_smlp) / sizeof(char*) == 3ULL, "three per-block buffers ride sMlp (:966-972)");
    return (sizeof(block_sd) / sizeof(char*) + sizeof(step_sd) / sizeof(char*)) * rows * hidden * e +
           (sizeof(block_smlp) / sizeof(char*)) * rows * mlp * e +
           1ULL * rows * cin * e; // d_sample at [s_max, Cin] (:1011)
}

// The final latent the decode is handed. The site: vae_in is the [Cin, Hl, Wl] de-normalised latent -- the
// loop at image_pipeline.cu:1444-1453 writes it as c * (Hl * Wl) + h * Wl + w over Cin channels, Hl rows
// and Wl columns -- Buf d_vae is declared in the job's scope at :1392, d_vae.alloc(bits.size() * 2) at
// :1395 (with the h2d beside it at :1396), and the VaeGraph that decodes from it is constructed at
// :1401, so the plane is
// live across the whole decode, beside every plane vae_peak prices. The check ties the latent sides to
// the artifact's own pixels-per-latent-row, so the upload cannot be priced at a side the decoder does not
// use.
[[nodiscard]] std::uint64_t latent_upload_bytes(std::uint32_t side, std::uint32_t latent_channels,
                                                const qi::VaeTopology& topo) {
    const auto geo = qi::ImageGeometry::derive(side, side);
    check(geo.hl * topo.spatial_downscale == geo.height &&
              geo.wl * topo.spatial_downscale == geo.width,
          "the latent the decode is handed is priced at the artifact's latent sides",
          std::to_string(side) + "x" + std::to_string(side) + ": hl " + std::to_string(geo.hl) + " wl " +
              std::to_string(geo.wl) + " at " + std::to_string(topo.spatial_downscale) +
              " pixels per latent row, height " + std::to_string(geo.height) + " width " +
              std::to_string(geo.width));
    return static_cast<std::uint64_t>(latent_channels) * geo.hl * geo.wl * qi::kImageElementBytes;
}

// The eight edit-route layout arrays, as the four allocs that make them up (image_pipeline.cu:963-966),
// with n = layout.expanded_len (:896): target_mask.alloc(n) -- a U8 [S,1,1,1] mask, one byte a joint
// position (:924); image_ids.alloc(n * 4), scatter.alloc(n * 4) and text_idx.alloc(n * 4), the three I32
// [S,1,1,1] selectors (:925-927). The negative pass carries its own four (_neg twins, declared at :893,
// uploaded at :757-759) at its own expanded length. 13 bytes a joint row is 1 + 4 + 4 + 4 of these, not a
// constant this file adopts.
struct LayoutArrays {
    std::uint64_t target_mask, image_ids, scatter_row, text_index;
};

[[nodiscard]] constexpr LayoutArrays edit_layout_arrays(std::uint64_t joint_rows) {
    return {1ULL * joint_rows, 4ULL * joint_rows, 4ULL * joint_rows, 4ULL * joint_rows};
}

[[nodiscard]] constexpr std::uint64_t edit_layout_bytes(std::uint64_t joint_rows) {
    const LayoutArrays a = edit_layout_arrays(joint_rows);
    return a.target_mask + a.image_ids + a.scatter_row + a.text_index;
}

// True CFG's own two text stages, named as the pipeline allocates them: d_pe_neg.alloc(tp_neg * D * 2)
// (image_pipeline.cu:1068) and d_txt_neg.alloc(tp_neg * D * 2) (image_pipeline.cu:1070), both under
// `if (use_cfg)` (image_pipeline.cu:1067),
// both Bufs declared in the job's scope at :814 and never retired -- the txt_in front end is handed them
// at :838 and the loop reads the projected rows every step. Two [tp_neg, D] BF16 planes; the figure is
// the sum of the two named allocs, each written from its own line.
struct CfgNegativeStages {
    std::uint64_t pe_neg, txt_neg;
};

[[nodiscard]] constexpr CfgNegativeStages cfg_negative_stages(std::uint64_t tp_neg,
                                                               std::uint64_t hidden) {
    const std::uint64_t one = tp_neg * hidden * qi::kImageElementBytes; // [tp_neg, D] BF16
    return {one, one};
}

// ---- the six activation-side under-billings ----
//
// Each test below states what the ALLOCATION SITE hands the device, from the site's own line numbers, and
// asserts the ledger's term against that figure. The production change that would break each one is named
// in its own comment: what the ledger promises is that it reserves every byte the lane allocates, and a
// term that stops matching its site is the defect these lines exist to catch.
//
// THE INDEPENDENCE POLICY, stated exactly, because "independent" is a claim and not a mood. Every
// restater above is written from the kernel's alloc/retire lines: it names the buffer it prices and the
// line that allocates it, and it sums the planes that stand at one instant. None of them is a transcription
// of an expression in image_device_need.h -- the first version of this suite was, and that is how the
// `3*ci + 2*co` window survived review, with the test certifying the ledger's own arithmetic back to it.
// Three figures have NO independent source, and they are labelled where they appear as wiring tripwires
// rather than sold as evidence: the prompt tower's WIDTHS (the request carries no TextTowerDims on
// purpose, so the widths are the ledger's chosen upper bounds -- block (i) of
// tests/models/qwen_image/test_image_resident_ledger.cpp is what pins them against the bound artifact),
// the rope row's 64 cos/sin pairs, and the time embedder's td (pinned to the bound time_linear_1 by block
// (b) of that suite).
//
// (1) The CFG-negative text stages. latent_and_velocity bills the three text stages of ONE pass
// (d_txt, d_txt2, d_pe at text_max), but the negative pass allocates d_pe_neg(tp_neg*D*2) and
// d_txt_neg(tp_neg*D*2) (image_pipeline.cu:1068-1070) and both live to the function's end, so with a
// negative prompt the site allocates those two named planes on top of the stages of the shared text_max.
// Both passes are pinned to the same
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
    // The two buffers, each from its own alloc line: d_pe_neg.alloc(tp_neg * D * 2) (:1017) and
    // d_txt_neg.alloc(tp_neg * D * 2) (:1019), both Bufs of the job's scope (:1015) and neither retired
    // before the function returns.
    const CfgNegativeStages stages = cfg_negative_stages(kTp, d);
    const std::uint64_t want_negative_buffers = stages.pe_neg + stages.txt_neg;
    const std::uint64_t got_buffers = cfg.latent_and_velocity - no_cfg.latent_and_velocity;
    check(got_buffers == want_negative_buffers,
          "true CFG bills the two negative text stages d_pe_neg + d_txt_neg (image_pipeline.cu:1068-1070)",
          "latent_and_velocity rose by " + std::to_string(got_buffers) + " bytes, want " +
              std::to_string(want_negative_buffers) + " = d_pe_neg (" + std::to_string(stages.pe_neg) +
              ", :816) + d_txt_neg (" + std::to_string(stages.txt_neg) +
              ", :818), each [tp_neg,D] BF16 at tp_neg = " + std::to_string(kTp) + ", D = " +
              std::to_string(d));
    // The whole CFG row's difference, stated independently. A text-to-image job with no negative prompt
    // allocates NO second table at all (drot_neg is alloc'd only under neg_edit / use_cfg, and the route
    // that asks for a negative pass with tp_neg == 0 is refused before the upload), so the CFG row's rope
    // term grows by the WHOLE negative table, not by the tp_neg rows on top of an empty one: the table is
    // the joint plane, tp_neg rows plus the target's patches. The joint terms do not move (s_max is
    // already tp + target on both rows), no layout array exists off the edit route, and the tower runs on
    // the same text_max. Anything the ledger forgets to reserve shows up here as a smaller difference.
    //
    // The figure this expectation carried before the whole-branch review's finding 2 was the buffers plus
    // tp_neg rows only -- the arithmetic that billed the negative table on a row that never allocates one,
    // which is the same defect the rope test above pins from the other side. Restated at the joint length,
    // the row is byte-exact: the 768 canvas contributes 2304 target rows beside the 512 negative prompt
    // rows, 2816 rows at 256 bytes.
    //
    // The rope part: the site is drot_neg.alloc(bits.size() * 2) (:867) over the table whose length the
    // job checks at S_neg * rope_row (:873-874), so the bytes are rows * rope_row * 2. The ROW count is
    // the request's own s_neg; the rope_row of 64 cos/sin pairs x 2 floats is the ledger's model (its
    // `64*2` in rope_and_tables) -- the request carries no rope width, and the site reads
    // rope_row_floats(dit.rope) (:845). Labelled a wiring figure, not evidence: the artifact-side pin of
    // the rope width is the lane's own gate at :671/:682, which no host suite can reach.
    const std::uint64_t target_patches = (kSide / 16ULL) * (kSide / 16ULL);  // 16 px = one patch
    const std::uint64_t s_neg          = static_cast<std::uint64_t>(kTp) + target_patches;
    const std::uint64_t want_total_delta =
        want_negative_buffers + s_neg * 64ULL * 2ULL * qi::kImageElementBytes;
    const std::uint64_t got_total_delta = cfg.total() - no_cfg.total();
    check(got_total_delta == want_total_delta,
          "the CFG row's WHOLE difference is the two negative buffers plus its own rope table",
          "total rose by " + std::to_string(got_total_delta) + ", want " +
              std::to_string(want_total_delta) + " = the buffers (" +
              std::to_string(want_negative_buffers) + ") plus the negative rope table's " +
              std::to_string(s_neg) + " rows (" + std::to_string(kTp) + " negative prompt + " +
              std::to_string(target_patches) + " target = the joint plane the table is built for)");
}

// (2) The eight edit-route layout arrays. upload_layout takes target_token_mask at n bytes (U8) and
// image_block_ids, scatter_row and text_index at n*4 each (image_pipeline.cu:963-966), and the negative
// pass carries its own four _neg twins (:893, uploaded at :931-933) -- eight arrays, 13 bytes per joint row,
// unbilled while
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
          "an edit bills the four layout arrays of its positive pass (image_pipeline.cu:963-966)",
          "the reference raised dit_activations by " + std::to_string(got_pos) + " bytes, want " +
              std::to_string(edit_layout_bytes(s_pos)) + " = 13 * s_pos (" + std::to_string(s_pos) +
              " joint rows: 1 byte for target_token_mask, 4 each for image_ids, scatter_row, text_index)");
    // The negative edit pass: same references, its own prompt rows, its own four arrays.
    const auto both = need_struct(kSide, kNonPad + kVis, kNonPad + kVis, kRef, kVis, true);
    const std::uint64_t s_neg = kNonPad + kRef + target;
    const std::uint64_t got_neg = both.dit_activations - pos.dit_activations;
    check(got_neg == edit_layout_bytes(s_neg),
          "a CFG edit bills the four _neg layout arrays too (image_pipeline.cu:970-972)",
          "the negative pass raised dit_activations by " + std::to_string(got_neg) + " bytes, want " +
              std::to_string(edit_layout_bytes(s_neg)) + " = 13 * s_neg (" + std::to_string(s_neg) + ")");
}

// (3) The time-embedder front end. Every step's d_tproj(2*td*2), the five buffers at s2 = 2*D (d_temb_a,
// d_temb_a_silu, d_temb, d_temb_silu, d_nlin) and d_mod(4*D*2*2) are allocated once for the whole loop
// (image_pipeline.cu:1052-1059) and live beside the joint sequence's buffers the entire time. Breaking
// change: a seventh s2-wide buffer in the time embedder, or d_mod widened.
static void test_time_embedder_front_end_is_billed() {
    const qi::DiTDims dims = shipped_dims();
    const std::uint64_t d = dims.hidden, mlp = dims.intermediate, cin = dims.image_in;
    constexpr std::uint32_t kSide = 512, kText = 200;
    const std::uint64_t s = qi::ImageGeometry::derive(kSide, kSide).tokens + kText;
    // The joint part is the named buffer lists of image_pipeline.cu:1001-1003 (the thirteen sD planes),
    // image_pipeline.cu:1017-1023 (the three sMlp planes) and image_pipeline.cu:1047-1062 (the per-step set),
    // d_sample at [s_max, Cin]); the time-embedder part is the seven named buffers of :944-951. Neither
    // is the ledger's expression: the coefficients are the lengths of the lists above.
    const std::uint64_t want =
        joint_buffers(s, d, mlp, cin) +
        time_embedder_live(d, qi::kTimeEmbedInputDim);      // d_tproj, the five s2 buffers, d_mod
    const auto plain = need_struct(kSide, kText, 0, 0, 0, false);
    check(plain.dit_activations == want,
          "dit_activations is the joint buffers PLUS the time embedder's seven buffers (:950-1011)",
          "got " + std::to_string(plain.dit_activations) + " want " + std::to_string(want) + "; the "
          "time embedder's own share is " +
              std::to_string(time_embedder_live(d, qi::kTimeEmbedInputDim)) + " bytes (d_tproj 2*256*2, "
              "five at 2*hidden*2, d_mod 4*hidden*2*2)");
}

// (4) The final latent upload. The canvas the decode is fed is de-normalised on the host and uploaded as
// d_vae.alloc(Cin*Hl*Wl*2) (image_pipeline.cu:1455-1459); the Buf is declared in the job's scope, and the
// VaeGraph that decodes from it is constructed at :1344, so it stays live across the whole decode, beside every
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
    const std::uint64_t upload = latent_upload_bytes(kSide, dims.image_in, topo);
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
          "the lane bills the [Cin,Hl,Wl] latent the decode is handed (:1392-1396)",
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
        latent_upload_bytes(kSide, dims.image_in, shipped_topology());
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
        latent_upload_bytes(kSide, dims.image_in, shipped_topology());
    const auto edit = need_struct(kSide, rows, 0, kRef, kVis, true);
    check(edit.latent_and_velocity == want_edit,
          "the conditioned tower's position table, pad indexes and deepstack taps are billed (:200-236)",
          "got " + std::to_string(edit.latent_and_velocity) + " want " + std::to_string(want_edit) +
              "; the tower's own share is " +
              std::to_string(text_tower_live(rows, test_vision().out_hidden, dims.intermediate, kVis)) +
              " bytes");
}

// (6) The reference VAE encode. encode_reference_image (image_pipeline.cu:1575-1749) had no ledger term at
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
          "the edit route bills the reference encode's own live set (image_pipeline.cu:1575-1749)",
          "reference_encode_peak is " + std::to_string(edit.reference_encode_peak) + ", want " +
              std::to_string(want) + " (the widest resnet window at 96 channels over " +
              std::to_string(static_cast<std::uint64_t>(kRef) * topo.spatial_downscale *
                              topo.spatial_downscale) +
              " reference pixels, plus the mid block and the quant tail)");
    const auto plain = need_struct(kSide, kNonPad, 0, 0, 0, false);
    check(plain.reference_encode_peak == 0,
          "no reference, no encode, not one byte of the encoder billed");

    // THE DRIFT CHECK, which is what the transcribed restater could not be. The ledger keeps ONE figure
    // for the encode -- the max over the five levels, plus the mid/tail that runs after them -- so a
    // window narrowed at a level that is not the widest today is invisible to an equality lock on that
    // figure, and that is precisely how the pair (ci + 4*co, 3*ci + 2*co) sat unchecked. The property
    // that makes the reservation safe is per-instant: the term must clear the live set of EVERY level at
    // EVERY one of its instants, plus the sequential tail. Every number on the right of these checks is
    // summed from the kernel's named buffers above, never from the ledger's arithmetic.
    const std::uint64_t area = static_cast<std::uint64_t>(kRef) * topo.spatial_downscale *
                               topo.spatial_downscale;
    const std::uint64_t tail = encoder_tail_live(area / (1ULL << (2ULL * kEncDown)));
    std::uint64_t widest_moment = 0;
    for (int b = 0; b < 5; ++b) {
        std::uint64_t level_area = area;
        for (int h = 0; h < b; ++h) { level_area /= 4ULL; }
        for (int m = 0; m < 3; ++m) {
            const std::uint64_t moment = encoder_moment(b, m, level_area);
            const char* const name = m == 0
                                         ? "resnets.0's norm1 with the shortcut built (:252, :258)"
                                         : (m == 1 ? "a resnet's norm2 over conv1's t1 (:261, :266)"
                                                   : "the resample tail / the block's add (:1587-1614)");
            check(edit.reference_encode_peak >= moment + tail,
                  "the encode term covers every instant of every level of the encoder",
                  "level " + std::to_string(b) + " (" + name + ") is " + std::to_string(moment) +
                      " bytes at " + std::to_string(level_area) + " pixels; with the sequential tail (" +
                      std::to_string(tail) + ") the encode holds " + std::to_string(moment + tail) +
                      " and the ledger reserves " + std::to_string(edit.reference_encode_peak));
            widest_moment = std::max(widest_moment, moment);
        }
    }
    // THE FORM, CROSS-CHECKED AGAINST THE INSTANTS -- at every (channels_in, channels_out) pair the
    // encoder's own table has, and at pairs it does not. The left side is the header's window function,
    // the one image_device_need() calls (so this checks the arithmetic the reservation is made of, not a
    // copy of it); the right side is the kernel's instants, summed from the named buffers above. The
    // co < ci pairs are the case the retired arm set could not fail: with a narrow output, resnets.0's
    // norm1 instant (3*ci + co) is the widest thing the block does, and a window that carries only
    // ci + 4*co under-reserves the encode. A coefficient that stops covering an instant fails HERE, at
    // any pair, not only where the max happens to sit on today's table.
    {
        struct Pair {
            std::uint32_t ci, co;
            bool resample;
            const char* what;
        };
        const Pair pairs[] = {
            {kEncCin[0], kEncCout[0], true, "the encoder table's level 0"},
            {kEncCin[1], kEncCout[1], true, "the encoder table's level 1"},
            {kEncCin[2], kEncCout[2], true, "the encoder table's level 2"},
            {kEncCin[3], kEncCout[3], true, "the encoder table's level 3"},
            {kEncCin[4], kEncCout[4], false, "the table's last level (no downsampler)"},
            {768U, 384U, true, "a pair the table does not have, co < ci (the shortcut's norm1 rules)"},
            {1024U, 64U, true, "a far narrower output, the same rule further out"},
            {96U, 96U, false, "the identity-shortcut add with no resample"},
        };
        for (const Pair& p : pairs) {
            constexpr std::uint64_t kArea = 4096ULL; // any area: the comparison is between plane counts
            const std::uint64_t reserved = qi::vae_encoder_level_window_bytes(p.ci, p.co, kArea, p.resample);
            const EncoderMoments m = encoder_moments_of(p.ci, p.co, kArea, p.resample);
            const std::uint64_t moments[3] = {m.resnets0_norm1, m.resnets_norm2, m.tail};
            const char* const names[3] = {"resnets.0's norm1 with the shortcut (:252, :258)",
                                          "a resnet's norm2 over conv1's t1 (:261, :266)",
                                          "the resample tail / the block's add (:1587-1614)"};
            for (int i = 0; i < 3; ++i) {
                check(reserved >= moments[i],
                      "the encoder window's FORM covers every instant the block reaches, at every channel "
                      "pair",
                  std::string(p.what) + " at ci = " + std::to_string(p.ci) + ", co = " +
                      std::to_string(p.co) + ", resample = " + std::to_string(p.resample ? 1 : 0) + ": the "
                      "kernel's " + names[i] + " is " + std::to_string(moments[i]) + " bytes and the ledger's "
                      "window is " + std::to_string(reserved));
            }
        }
    }

    // The same figure from the other side: the reservation is the site's widest set, not a padded one.
    // Under it is the under-bill the drift loop above refuses; over twice it is reserving for planes the
    // kernel never allocates, which is the over-bill that makes an ordinary edit a 503.
    check(edit.reference_encode_peak >= widest_moment + tail &&
              edit.reference_encode_peak < 2ULL * (widest_moment + tail),
          "the encode term is the site's own widest simultaneous set, neither under it nor padded",
          "term " + std::to_string(edit.reference_encode_peak) + ", site's widest moment " +
              std::to_string(widest_moment) + " + tail " + std::to_string(tail) + " = " +
              std::to_string(widest_moment + tail));
}

// ITEM 8 (docs/research/2026-11-29-image-lane-open-defects.md, item 8): the reference encode is its OWN
// device scope -- encode_reference_image runs before the ViT, the conditioned tower and the loop
// (plugins/image/families/qwen_image_2_1.cpp:596, before :604) and frees every device allocation before it
// returns, success or throw alike (include/infernix/image/job_helpers.h:55-56). Two sequential windows, so
// its peak joins the admission as the LARGER of the two, not as an addend beside the job: the price is the
// resident inventory (live across both windows) plus max(reference_encode_peak, the job's transient terms).
//
// What licenses that is the card, not the execution order. The cert's gate E
// (tests/models/qwen_image/test_image_need_ledger_real.cu:1207-1230) measures the maximum simultaneous live
// footprint across the whole encode-to-job transition and asserts it under max(P_encode, P_job) with the
// resident bytes counted once. The sanctioned window of 2026-12-02 (.agent/_cardwindow_cert.log) printed
// MAX_LICENSED on all five configs: on the certified edit row encode 960 / job 3634 / transition 3634 MiB,
// bound 3783 MiB, beside the CFG row (960/3652/3652, bound 3801), the 768^2 reference (540/3245/3245), the
// t2i inertness (0/2746/2746) and the cold-and-warm double encode (960/960/3634). The additive total()
// (src/models/qwen_image/image_device_need.h:546-549 before the flip) booked the edit row at 7239 MiB,
// 3456 MiB above the bound the card measured, and the row's own comment called that "1028 MiB of a 32 GB
// card for a concurrency the code proves cannot occur".
static void test_reference_encode_peak_joins_the_admission_as_a_maximum() {
    constexpr std::uint64_t MiB = 1024ULL * 1024ULL;
    // The certified edit request, row for row with the cert's Case at
    // tests/models/qwen_image/test_image_need_ledger_real.cu:276.
    const auto edit = need_struct(768, 1024, 0, 4096, 1024, true);
    const std::uint64_t transient_job = edit.dit_activations + edit.latent_and_velocity + edit.vae_peak +
                                        edit.rope_and_tables + edit.vision_peak;
    const std::uint64_t six      = transient_job + edit.resident_weights;
    const std::uint64_t additive = six + edit.reference_encode_peak;
    std::printf("item 8 row 768x768 ref=4096 patches, 1024 pad rows, ViT lane: total %s bytes (%llu MiB)\n"
                "  six terms %s (%llu MiB), additive %s (%llu MiB), the encode term alone %s (%llu MiB), "
                "resident %s (%llu MiB), the job's transient terms %s (%llu MiB)\n",
                std::to_string(edit.total()).c_str(),
                static_cast<unsigned long long>(edit.total() / MiB),
                std::to_string(six).c_str(), static_cast<unsigned long long>(six / MiB),
                std::to_string(additive).c_str(), static_cast<unsigned long long>(additive / MiB),
                std::to_string(edit.reference_encode_peak).c_str(),
                static_cast<unsigned long long>(edit.reference_encode_peak / MiB),
                std::to_string(edit.resident_weights).c_str(),
                static_cast<unsigned long long>(edit.resident_weights / MiB),
                std::to_string(transient_job).c_str(),
                static_cast<unsigned long long>(transient_job / MiB));
    // The shape the card measured: on this row the encode's window is the NARROWER one, so the row pays the
    // six terms and the encode costs the admission nothing beside the job.
    check(edit.reference_encode_peak < transient_job,
          "the certified edit row's encode window sits under the job's transient peak, the shape gate E measured",
          "encode " + std::to_string(edit.reference_encode_peak / MiB) + " MiB vs the job's transient " +
              std::to_string(transient_job / MiB) + " MiB");
    check(edit.total() == six,
          "a sequential reference encode is not an addend: the certified edit row pays the six terms",
          "total " + std::to_string(edit.total() / MiB) + " MiB, want the six terms " +
              std::to_string(six / MiB) + " MiB (the additive price " + std::to_string(additive / MiB) +
              " MiB charges the concurrency the card refuses: bound 3783 MiB measured, 2026-12-02)");
    // THE SAFETY SIDE OF THE SAME CHANGE: the price never falls under what the card measured. Gate E's bound
    // for this row is the measured job peak (3634 MiB) plus the 155,833,408 bytes the encode lazily uploads
    // into the resident map and gate C bills exactly once in resident_weights.
    check(edit.total() >= 3634ULL * MiB + 155833408ULL,
          "the maxed price stays above the certified encode-to-job bound, so the flip under-bills nothing",
          "total " + std::to_string(edit.total()) + " bytes (" +
              std::to_string(edit.total() / MiB) + " MiB) vs the certified bound 3634 MiB + 155833408 bytes (" +
              std::to_string((3634ULL * MiB + 155833408ULL) / MiB) + " MiB)");
    // THE TERM IS MAXED, NEVER DROPPED. Both arms, on figures chosen for the relation they test: the encode
    // wider than the job is the window the admission pays, and the resident inventory joins both because the
    // weights are bound before the encode runs and stay (the 148 MiB the encode lazily uploads is gate C's
    // vae_encoder_bytes, billed once inside resident_weights).
    qi::ImageDeviceNeed wide_encode{};
    wide_encode.resident_weights      = 100ULL * MiB;
    wide_encode.dit_activations       = 10ULL * MiB;
    wide_encode.latent_and_velocity   = 5ULL * MiB;
    wide_encode.vae_peak              = 20ULL * MiB;
    wide_encode.rope_and_tables       = 1ULL * MiB;
    wide_encode.vision_peak           = 4ULL * MiB;
    wide_encode.reference_encode_peak = 500ULL * MiB;  // the wider window: the job's transient sum is 40
    std::printf("item 8 synthetic encode-wins row: total %s bytes (%llu MiB), resident 100 MiB + encode 500 MiB "
                "against a 40 MiB job\n",
                std::to_string(wide_encode.total()).c_str(),
                static_cast<unsigned long long>(wide_encode.total() / MiB));
    check(wide_encode.total() == 600ULL * MiB,
          "when the encode is the wider window the admission pays the encode plus the resident inventory",
          "total " + std::to_string(wide_encode.total() / MiB) + " MiB, want resident 100 + encode 500 = 600 "
              "MiB (the additive form priced 640, the job's 40 MiB dropped to 100)");
    qi::ImageDeviceNeed wide_job = wide_encode;
    wide_job.reference_encode_peak = 4ULL * MiB;  // under the job's 40 MiB transient sum
    std::printf("item 8 synthetic job-wins row: total %s bytes (%llu MiB), resident 100 MiB + 40 MiB job, "
                "a 4 MiB encode beside it\n",
                std::to_string(wide_job.total()).c_str(),
                static_cast<unsigned long long>(wide_job.total() / MiB));
    check(wide_job.total() == 140ULL * MiB,
          "when the job is the wider window the encode adds nothing to the admission",
          "total " + std::to_string(wide_job.total() / MiB) + " MiB, want resident 100 + the job's 40 = 140 MiB "
              "(the additive form priced 144)");
    // Every real edit row keeps the bounds that make the max safe: never below the resident inventory plus
    // the encode it runs, never above what the additive form charged.
    const std::uint32_t canvases[3] = {256U, 768U, 1024U};
    const std::uint32_t refs[3]     = {1024U, 4096U, 8192U};
    for (const std::uint32_t side : canvases) {
        for (const std::uint32_t ref : refs) {
            const auto row = need_struct(side, 32 + ref / 4U, 0, ref, ref / 4U, true);
            const std::uint64_t row_job = row.dit_activations + row.latent_and_velocity + row.vae_peak +
                                          row.rope_and_tables + row.vision_peak;
            const std::uint64_t row_six = row_job + row.resident_weights;
            std::printf("item 8 row %ux%u ref=%u patches: total %llu MiB, six %llu MiB, additive %llu MiB, "
                        "encode %llu MiB, resident + encode %llu MiB\n",
                        side, side, ref,
                        static_cast<unsigned long long>(row.total() / MiB),
                        static_cast<unsigned long long>(row_six / MiB),
                        static_cast<unsigned long long>((row_six + row.reference_encode_peak) / MiB),
                        static_cast<unsigned long long>(row.reference_encode_peak / MiB),
                        static_cast<unsigned long long>((row.resident_weights + row.reference_encode_peak) /
                                                        MiB));
            check(row.total() >= row.resident_weights + row.reference_encode_peak &&
                      row.total() >= row_six && row.total() <= row_six + row.reference_encode_peak,
                  "no edit row is priced under the window it runs, or above what the additive form charged",
                  "side " + std::to_string(side) + ", ref " + std::to_string(ref) + ": total " +
                      std::to_string(row.total()) + ", resident+encode " +
                      std::to_string(row.resident_weights + row.reference_encode_peak) + ", six " +
                      std::to_string(row_six) + ", additive " +
                      std::to_string(row_six + row.reference_encode_peak));
        }
    }
    // The flip is scoped to the edit route: with no reference to encode, the price is the six terms exactly
    // as the additive form priced them.
    const auto plain = need_struct(768, 1024, 0, 0, 0, false);
    check(plain.reference_encode_peak == 0 &&
              plain.total() == plain.dit_activations + plain.latent_and_velocity + plain.vae_peak +
                                   plain.rope_and_tables + plain.vision_peak + plain.resident_weights,
          "a row with no reference is priced exactly as before the flip",
          "total " + std::to_string(plain.total()) + " bytes, encode peak " +
              std::to_string(plain.reference_encode_peak));
}

// ---- the committed peak (Task 3) ---------------------------------------------------------------
//
// predicted_peak is the job's LARGEST SINGLE device allocation, and the pipeline HANDS IT TO THE STAGE THAT
// ALLOCATES IT: the bytes are taken as one lane Buf BEFORE the first DiT step (image_pipeline.cu, at the drot
// site) and are then the plane the decode writes -- xup, sc or tfin of the stage whose single plane wins the
// max (image_pipeline.cu:399, :403, :407). It is therefore ONE OF THE PLANES vae_peak already bills for that
// stage, summed by total() exactly once, in the vae term -- never an eighth term, which is the double-bill
// the review of Task 3's first round found and this file refuses. The checks below pin the three facts that
// make the handover real: the peak equals one plane of the winning stage EXACTLY (so the graph can hand it
// out), the stage's simultaneous set is EXACTLY three of them (so the row pays for three, not four), and the
// peak is never under any single allocation the route makes (so the early take is never short).
//
// It is deliberately NOT the widest set of simultaneous buffers -- that is vae_peak's account, the stage's
// `planes` buffers standing together, allocated one at a time -- and it is not padding. Its arms are the
// buffers of the job's own device scope: the decode's planes, the loop's per-block and per-step buffers, the
// latents, the text stages, the layout arrays and the rope table. The ViT's planes and the reference VAE
// encode's are NOT arms: they are separate device scopes (the tower runs in the interlude before the loop,
// encode_reference_image is its own call, before the job, and each frees inside its own call), nobody hands
// a reservation to them, and a peak that let them win the max would be a buffer the job holds and no stage
// writes -- the dead hoard this round removes. Their bytes are their own terms' (vision_peak,
// reference_encode_peak), which total() sums, and the checks below say so beside the row that proves it.
//
// The number exists because of how the deployed job died: 1043 s in, at the LAST allocation of the decode,
// "cudaMallocAsync (image buffer): out of memory (request 2304 MiB, image ledger live ..., driver free ...)".
// 2304 MiB is 288 * 2048 * 2048 * 2: the {288-channel} decode stage's single plane at the full 2048 canvas,
// ONE cudaMallocAsync, the widest single buffer the route makes. Admission booked the job, ran 17 minutes of
// steps, and then asked the driver for a buffer the job had never reserved. A job that cannot pay for its
// own peak has to fail in the first second of its interlude, which needs the peak to be a NUMBER admission
// holds, and the same number the pipeline takes.
//
// These checks restate the peak from the allocation sites, one buffer at a time, so it is a max over the
// ROUTE and not a formula over the decoder: the property that makes the reservation safe (never under a
// site) is checked at four canvases and on an edit row, where the max moves to a different lane.
struct SingleAlloc {
    const char* what;
    std::uint64_t bytes;
};

// THE BINDER'S TWO WEIGHT-OBJECT FIGURES, restated from the ROLES' SHAPES. These are the figures the peak's
// two newest arms read (ResidentLedger::dit_max_object_bytes / dit_max_block_object_bytes, filled from
// DiTWeights::max_object_bytes / max_block_object_bytes by compute_resident_ledger on the bound artifact), and
// this suite restates them independently the way it restates every other arm: from the closed form a RowScale
// FP8 role occupies on the device, [codes][one BF16 scale per row] = rows * cols + rows * 2, the same product
// object_device_bytes gives (image_device_util.h:425-429) and the same one the resident account bills. The
// artifact-backed suite pins the binder's own fold against these numbers on the real container
// (tests/models/qwen_image/test_image_dit_weights.cpp: max_block_object_bytes == 12288 * 4096 + 12288 * 2 =
// 50,356,224, the widest of a block's nine roles; max_object_bytes == the max of that and the widest
// top-level role, 4 * D * D * 2 = 134,217,728, modulation). A host row that wanted the ledger's own numbers
// would have nothing to read -- the one ledger builder this suite uses
// (tests/models/qwen_image/vae_topology_fixture.h, shipped_resident_ledger) fills the billing fields and the
// decode graph's peak bound, and the binder's high-water marks are the binding's, not the fixture's -- so the
// rows below fill the two fields from these restatements and say so where they do it.
std::uint64_t expected_dit_max_block_object_bytes(const qi::DiTDims& dims) {
    const std::uint64_t d = dims.hidden, mlp = dims.intermediate, hd = dims.head_dim;
    const auto fp8 = [](std::uint64_t rows, std::uint64_t cols) { return rows * cols + rows * 2ULL; };
    std::uint64_t widest = 2ULL * hd * qi::kImageElementBytes;  // the two BF16 head norms, stored as they sit
    for (const std::uint64_t one : {fp8(d, d), fp8(mlp, d), fp8(d, mlp)}) {
        if (one > widest) { widest = one; }
    }
    return widest;
}

std::uint64_t expected_dit_max_object_bytes(const qi::DiTDims& dims) {
    const std::uint64_t block = expected_dit_max_block_object_bytes(dims);
    const std::uint64_t top   = qt::expected_dit_max_top_level_object_bytes(dims);
    return block > top ? block : top;
}

// THE LANE'S FP8 PROBLEMS HAVE TO BE REGISTERED, not merely compiled. The dispatch answers from one table
// of (rows, cols) pairs (find_shape / resolve_shape in src/ops/linear/fp8/fp8_dispatch.cpp); a pair that is
// absent throws std::invalid_argument("fp8 linear: unsupported shape"), the family turns that into
// ExecuteFailure::KernelRefused (plugins/image/families/qwen_image_2_1.cpp:785) and the route answers
// 500 image_request_unservable (src/serve/image_generation_service.cpp:1298). A build, a link and every
// host test stay green through all of it, because the kernels and the shape objects sit on disk
// (src/ops/linear/fp8/shapes/) and in fp8_shapes.h and only a request reaches the table. Measured on this
// port at 2026-12-16 08:11:16: the 1536x1536 generate (3.0 s) and the 1536x1536 edit (369.6 s) both
// answered "qwen-image-2-1 execute: fp8 linear: unsupported shape"
// (.agent/upstream-check/t10-smoke-result.json), and the seam gate had already named the lost leg as four
// MISSING fork-leg anchors on kFp8N4096K4096, kFp8N12288K4096, kFp8N4096K12288 and kFp8N1024K4096. The
// query below is the table's own public door -- host code, no device, no launch -- so the class cannot
// come back as a build that looks delivered.
void test_the_lane_fp8_problems_are_registered_in_the_ops_table() {
    const qi::DiTDims dims = shipped_dims();
    struct LaneProblem { const char* what; std::int32_t rows; std::int32_t cols; };
    // The four products the lane's FP8 weights occupy: the DiT's three dense projections, and the
    // Qwen3-VL text tower's k_proj/v_proj, [num_key_value_heads 8 x head_dim 128, hidden] = [1024, 4096]
    // (src/ops/linear/fp8/shapes/n1024_k4096.cu:1-2 names that pair the same way).
    const std::array lane{
        LaneProblem{"the DiT's dense projection [hidden, hidden]",
                    static_cast<std::int32_t>(dims.hidden), static_cast<std::int32_t>(dims.hidden)},
        LaneProblem{"the DiT's mlp up/gate [intermediate, hidden]",
                    static_cast<std::int32_t>(dims.intermediate),
                    static_cast<std::int32_t>(dims.hidden)},
        LaneProblem{"the DiT's mlp down [hidden, intermediate]",
                    static_cast<std::int32_t>(dims.hidden),
                    static_cast<std::int32_t>(dims.intermediate)},
        LaneProblem{"the text tower's k_proj/v_proj [kv rows, hidden]", 1024,
                    static_cast<std::int32_t>(dims.hidden)},
    };
    for (const LaneProblem& problem : lane) {
        std::string refusal;
        try {
            (void)infernix::ops::detail::fp8_linear_workspace_capacity_bytes(
                infernix::QType::FP8_E4M3FN_ROW_BF16, problem.rows, problem.cols,
                infernix::ops::LinearPolicy::AllowA8, 1, 1024);
        } catch (const std::exception& error) {
            refusal = error.what();
        }
        check(refusal.empty(), problem.what,
              "the production fp8 dispatch refused [" + std::to_string(problem.rows) + ", " +
                  std::to_string(problem.cols) + "]: " + refusal);
    }
    // The control: a problem the lane has never asked for must STILL be refused, or the four checks above
    // are satisfied by a table that admits anything.
    bool refused = false;
    try {
        (void)infernix::ops::detail::fp8_linear_workspace_capacity_bytes(
            infernix::QType::FP8_E4M3FN_ROW_BF16, 1024 + 32,
            static_cast<std::int32_t>(dims.hidden), infernix::ops::LinearPolicy::AllowA8, 1, 1024);
    } catch (const std::exception&) {
        refused = true;
    }
    check(refused, "an fp8 problem the lane does not use is still refused by the table");
}

// The text-to-image route's single largest buffers, each stated as the byte count its allocation site hands
// Buf::alloc. Nothing here is read from the ledger: the widths and channel counts are the shipped artifact's
// own (decoder_base_dim 144 times dim_mult [8,8,4,2,1] = 1152,1152,576,288,144, out_channels 4 so the final
// convolution is 148 wide, z_dim 64, the DiT dims named above, kTimeEmbedInputDim 256), the four doublings
// the up chain performs, and the joint-sequence shapes the pipeline's own buffers have. The pair (this list,
// predicted_peak) is the check: two independent accounts of the same buffers.
std::vector<SingleAlloc> t2i_single_allocations(std::uint32_t side, std::uint32_t text) {
    const qi::DiTDims dims    = shipped_dims();
    const std::uint64_t d     = dims.hidden, mlp = dims.intermediate, cin = dims.image_in;
    const qi::ImageGeometry g = qi::ImageGeometry::derive(side, side);
    const std::uint64_t all_img = g.hl * g.wl;
    const std::uint64_t s_max   = text + all_img;
    const std::uint64_t px      = g.width * g.height;
    const auto bf16 = [](std::uint64_t elements) { return elements * qi::kImageElementBytes; };
    return {
        // The numbers below are claims, not prose: every image_pipeline.cu citation in src/models/qwen_image,
        // src/serve and tests/ -- these labels included -- is swept by test_every_pipeline_citation_resolves,
        // which fails the suite when a cited range has moved or no longer holds the statement it was cited
        // for. That is what replaces the older "read off the file" promise, which no check enforced.
        {"d_tproj, the widest of the time embedder's seven (image_pipeline.cu:1052)",
         bf16(2ULL * qi::kTimeEmbedInputDim)},
        {"d_mod, 4*D*2 elements (image_pipeline.cu:1058)", bf16(4ULL * d * 2ULL)},
        {"one of the sixteen sD joint planes (the per-block scratch at image_pipeline.cu:1001-1003, the per-step "
         "d_joint at image_pipeline.cu:1050, d_hb at image_pipeline.cu:1051, d_ln at image_pipeline.cu:1060 "
         "and d_norm_out at image_pipeline.cu:1061)",
         bf16(s_max * d)},
        {"one of the three sMlp planes (b_proj, b_gate, b_hidden, image_pipeline.cu:1017-1023: b_proj is the "
         "site the peak reservation is handed to on a loop-winner row)", bf16(s_max * mlp)},
        {"the velocity output [s_max, Cin] (d_sample, image_pipeline.cu:1062)", bf16(s_max * cin)},
        {"one text stage [text, D] (d_pe image_pipeline.cu:1064, d_txt image_pipeline.cu:1048)",
         bf16(static_cast<std::uint64_t>(text) * d)},
        {"d_vae, the latent the decode is handed (Cin*Hl*Wl, image_pipeline.cu:1455-1459)", bf16(all_img * cin)},
        {"the joint rope table drot: bits_of(rot) over S * 128 floats uploaded as bits.size() * 2, so TWO "
         "bytes per float of row width (image_pipeline.cu:890 edit route, image_pipeline.cu:897 "
         "text-to-image route; bits_of gives exactly one uint16_t per element at image_device_util.h:55-59); "
         "the reservation is allocated beside it, at image_pipeline.cu:867",
         s_max * qi::kRopeC64HeadRowFloats * 2ULL},
        {"the shared device constants d_ones, d_zeros, d_tnorm, each 2*D elements (image_pipeline.cu:823-832)",
         bf16(2ULL * d)},
        {"one I32 [S,1,1,1] layout array, 4 bytes a row (upload_layout, image_pipeline.cu:963-966)", s_max * 4ULL},
        {"the decoder's mid stage, one plane at 1152 channels over the latent grid",
         bf16(1152ULL * all_img)},
        {"up stage 0, one plane at 1152 channels at 2x the latent side",
         bf16(1152ULL * (2ULL * g.hl) * (2ULL * g.wl))},
        {"up stage 1, one plane at 1152 channels at 4x",
         bf16(1152ULL * (4ULL * g.hl) * (4ULL * g.wl))},
        {"up stage 2, one plane at 576 channels at 8x",
         bf16(576ULL * (8ULL * g.hl) * (8ULL * g.wl))},
        {"up stage 3, one plane at 288 channels at the FULL canvas (the deployed 2304 MiB at 2048)",
         bf16(288ULL * px)},
        {"up stage 4, one plane at 144 channels at the full canvas", bf16(144ULL * px)},
        {"the final convolution, one plane at 148 channels (144 + out_channels 4) over the canvas",
         bf16(148ULL * px)},
        // ---- the buffers the job UPLOADS rather than computes (whole-branch review, Important 2) ----
        // These are not activation planes, and they were nobody's arm: each is its own Buf, so each is a
        // single cudaMallocAsync the lane asks the driver for (image_device_util.h's upload_streamed, one
        // Buf per Uploaded; the CopyLane's slots at image_pipeline.cu:140-156), and a reservation under any
        // of them is a job that cannot pay for its own peak -- the class the 256 floor died of at 37,748,736
        // bytes while it asked for a 218,194,432-byte slot. They ARE billed, by resident_weights, through
        // the inventory the binder reports (image_weights.cpp's compute_resident_ledger enumerates exactly
        // these objects), which is why an arm for one is not a second total: the term bills the buffer, the
        // peak says it is the widest of them, and the handover makes the reservation BE it.
        {"the widest resident top-level operand the job uploads as its own Buf (the nine at "
         "image_pipeline.cu:989-996 plus txt_in_norm at image_pipeline.cu:831-832, one cudaMallocAsync "
         "each, refused at bind time if the artifact stores any of them at another shape)",
         qt::expected_dit_max_top_level_object_bytes(dims)},
        {"one CopyLane block slot, a single Buf of the whole streamed block plan (the lane's own slot loop "
         "at image_pipeline.cu:140-156; the job runs two of them, and resident_weights bills them through "
         "the ledger's block_slot_bytes)",
         qi::image_block_bytes(dims)},
        // ---- the binder's own weight objects, the pair the peak's arm list was missing (Important 2) ----
        // Not planes and not slots: single OBJECTS the job brings onto the card. One of them is a top-level
        // operand the lane allocates as its own Buf (the case the arm claims at, beside the loop); the other
        // is a role of a streamed block, which the lane lays into a slot as a range and so never allocates by
        // itself (image_device_util.h's upload_block_async, plan.dev_bytes) -- it is OBSERVED at that site
        // (image_pipeline.cu, beside lane.start) and billed by the slot above. Both have to be under the
        // reservation: the guard at the site bounds what the lane tells it, and the lane tells it these.
        {"the widest single weight object the binding reports (DiTWeights::max_object_bytes, folded over the "
         "nine resident top-level roles and over one block's nine roles: on this artifact the modulation "
         "plane, one Buf beside image_pipeline.cu:989-996)",
         expected_dit_max_object_bytes(dims)},
        {"the widest single role of one streamed block (DiTWeights::max_block_object_bytes, the "
         "[intermediate, hidden] FP8 role as [codes][one BF16 scale per row], laid into the slot above as a "
         "range at the plan's own stride)",
         expected_dit_max_block_object_bytes(dims)},
    };
}

// THE FIGURES THE DEVICE CERT COPIES, printed from the one derivation that prices them (whole-branch review,
// Important 3). Three device scopes have no job around them and so no measured witness: encode_reference_image
// (billed by reference_encode_peak), run_vision_tower (vision_peak) and run_conditioned_text_tower
// (text_tower_activations, latent_and_velocity's tower share, reported on its own so a scope can be gated
// against it). The cert measures them on a free card; while the live serve holds the card it cannot run, so
// its PINNED side for each scope is the figure this host suite prints here, copied VERBATIM into
// tests/models/qwen_image/test_image_need_ledger_real.cu rather than computed by hand there -- the same
// discipline the cert's rows follow for their predicted pins. This function therefore does two jobs:
//   * it prints, in bytes and MiB, the exact request each cert scope row builds, so the number the cert
//     freezes has a source in a run;
//   * it pins the relations that make those figures a witness rather than a guess: each scope's term is
//     nonzero, the route's admission clears it by the serving layer's own 512 MiB reservation, and the two
//     new cert rows win the peak at the site the cert asserts.
//
// The shapes below are copied from the cert's own rows (Case fields), not invented: the 768x768 edit at a
// 1024^2 reference with 1,024 pad rows and one lane at 4,096 patches is the certified edit row's request, and
// the 256 floor with 5,000 non-pad prompt rows over the same reference is the row that keeps the loop's
// handover a gate now that a block slot (218,194,432 bytes) outwidens an 8,480-row sMlp plane.
static void test_the_cert_device_scopes_print_their_billed_terms() {
    constexpr std::uint64_t MiB = 1024ULL * 1024ULL;
    const qi::DiTDims dims = shipped_dims();

    // ---- the certified edit request the three scopes run under ----
    const auto edit = need_struct(768, 1024, 0, 4096, 1024, true);
    std::printf("cert scope request 768x768 edit (1024^2 reference, 1024 pad rows, one lane, 4096 patches):\n"
                "  reference_encode_peak %s bytes (%llu MiB)\n"
                "  vision_peak           %s bytes (%llu MiB)\n"
                "  text_tower_activations %s bytes (%llu MiB)\n"
                "  route total           %s bytes (%llu MiB)\n",
                std::to_string(edit.reference_encode_peak).c_str(),
                static_cast<unsigned long long>(edit.reference_encode_peak / MiB),
                std::to_string(edit.vision_peak).c_str(),
                static_cast<unsigned long long>(edit.vision_peak / MiB),
                std::to_string(edit.text_tower_activations).c_str(),
                static_cast<unsigned long long>(edit.text_tower_activations / MiB),
                std::to_string(edit.total()).c_str(),
                static_cast<unsigned long long>(edit.total() / MiB));
    // Each scope is a device scope of its own with no reservation handed to it, so the only number it can be
    // measured against is the term that bills it -- and that term has to be a real charge, not a zero that
    // makes the cert's gate vacuous.
    check(edit.reference_encode_peak != 0 && edit.vision_peak != 0 && edit.text_tower_activations != 0,
          "every device scope the cert measures has a nonzero term that bills it",
          "reference_encode_peak " + std::to_string(edit.reference_encode_peak) + ", vision_peak " +
              std::to_string(edit.vision_peak) + ", text_tower_activations " +
              std::to_string(edit.text_tower_activations));
    // The term is a component of the route's admission, never an eighth charge beside it: reported on the
    // struct so the cert can read it, summed exactly once, inside latent_and_velocity.
    // The invariant this row exists for is that the tower's bytes join ONCE, inside latent_and_velocity. The
    // total() side states the same expression the ledger prices (item 8, 2026-12-02): the resident inventory
    // plus the wider of the encode's window and the job's transient terms.
    const std::uint64_t transient_job = edit.dit_activations + edit.latent_and_velocity + edit.vae_peak +
                                        edit.rope_and_tables + edit.vision_peak;
    const std::uint64_t maxed = edit.resident_weights +
                                (edit.reference_encode_peak > transient_job ? edit.reference_encode_peak
                                                                            : transient_job);
    check(edit.total() == maxed && edit.text_tower_activations < edit.latent_and_velocity,
          "the reported tower figure is inside latent_and_velocity and joins total() exactly once",
          "total " + std::to_string(edit.total()) + " vs resident " + std::to_string(edit.resident_weights) +
              " plus max(encode " + std::to_string(edit.reference_encode_peak) + ", job transient " +
              std::to_string(transient_job) + ") = " + std::to_string(maxed) + ", tower share " +
              std::to_string(edit.text_tower_activations) + " inside latent_and_velocity " +
              std::to_string(edit.latent_and_velocity));
    // What the cert's gates will demand of each scope: the scope's own term, cleared by the serving layer's
    // reservation floor. Priced here, on the host, against the upper bound on the weight bytes the scope
    // streams while it runs (each is a ledger figure the admission already bills -- the encoder's operand
    // table, one prompt-tower layer's roles, and for the ViT the one resident account its unnamed merger and
    // prelude operands have). The cert refuses the scope when its measured high-water outruns that, and the
    // printed line beside it is what shows the strict figure underneath.
    const qi::ResidentLedger ledger = shipped_resident();
    // Each "streamed weights" figure below is a ledger account the admission already bills, used as the
    // CEILING over what the scope uploads while it runs -- never a hand-written byte count. Two of them are
    // exact (the encoder's operand table, and the prompt tower's resident operands); the ViT's unnamed merger
    // and prelude operands have exactly one account in the ledger, the measured stamp, and that looseness is
    // disclosed in image_device_need.h's own vision block. The cert, which binds the artifact, tightens the
    // tower's ceiling to the one layer its streamed set really holds (its own comment says where).
    const struct {
        const char* what;
        std::uint64_t billed;
        std::uint64_t streamed_weights;
    } scopes[] = {
        {"encode_reference_image (billed by reference_encode_peak)", edit.reference_encode_peak,
         ledger.vae_encoder_bytes},
        {"run_vision_tower (billed by vision_peak)", edit.vision_peak, ledger.unmodeled_bytes},
        {"run_conditioned_text_tower (billed by text_tower_activations)", edit.text_tower_activations,
         ledger.text_tower_bytes},
    };
    for (const auto& s : scopes) {
        std::printf("  scope %-58s billed %s bytes (%llu MiB) + streamed weights %s bytes (%llu MiB)\n",
                    s.what, std::to_string(s.billed).c_str(),
                    static_cast<unsigned long long>(s.billed / MiB),
                    std::to_string(s.streamed_weights).c_str(),
                    static_cast<unsigned long long>(s.streamed_weights / MiB));
        check(s.billed + s.streamed_weights <= edit.total(),
              "a device scope's billed set fits inside the route the serving layer admits",
              std::string(s.what) + " needs " + std::to_string(s.billed + s.streamed_weights) +
                  " bytes, the route's admission is " + std::to_string(edit.total()));
        check(edit.total() >= s.billed + s.streamed_weights + 512ULL * MiB,
              "the admission clears every device scope it bills, by the serving layer's 512 MiB reservation",
              std::string(s.what) + " needs " + std::to_string(s.billed + s.streamed_weights) +
                  " bytes and the reservation floor is 512 MiB above that, against " +
                  std::to_string(edit.total()));
    }

    // ---- the two cert rows whose committed peak the new arms moved ----
    // The 256 floor with the 8,224-row prompt the cert already runs: now that a block slot is an arm of the
    // max, its reservation is one slot, not one sMlp plane (8,480 * 12288 * 2 = 208,404,480 bytes). Printed
    // so the cert's byte pin has a source, and pinned so the cert cannot freeze a number the ledger no
    // longer produces.
    const auto slot_row = need_struct(256, 8224, 0, 0, 0, false);
    const std::uint64_t slot_smax = 8224ULL + qi::ImageGeometry::derive(256, 256).tokens;
    std::printf("cert row 256x256 text8224 ref0 (the cert's long-prompt row): total %s bytes (%llu MiB), "
                "predicted_peak %s bytes (%llu MiB), site %s\n",
                std::to_string(slot_row.total()).c_str(),
                static_cast<unsigned long long>(slot_row.total() / MiB),
                std::to_string(slot_row.predicted_peak).c_str(),
                static_cast<unsigned long long>(slot_row.predicted_peak / MiB),
                qi::peak_claim_site_name(slot_row.predicted_peak_site));
    check(slot_smax == 8480ULL && slot_row.predicted_peak == ledger.block_slot_bytes &&
              slot_row.predicted_peak_site == qi::PeakClaimSite::kBlockSlot &&
              slot_row.predicted_peak == 218194432ULL,
          "the cert's long-prompt row is now a block-slot winner: its reservation is one CopyLane slot, and "
          "the byte pin the cert copies is that slot",
          "s_max " + std::to_string(slot_smax) + " rows, peak " +
              std::to_string(slot_row.predicted_peak) + " bytes, site " +
              qi::peak_claim_site_name(slot_row.predicted_peak_site) + ", slot " +
              std::to_string(ledger.block_slot_bytes) + " bytes");

    // The row that KEEPS the loop's handover a gate: 5,000 non-pad prompt rows over the same 1024^2
    // reference, so s_max 9,352 rows and one sMlp plane (9,352 * 12,288 * 2 = 229,834,752 bytes) outwidens a
    // block slot. Without
    // it the loop's observe+take could be deleted and no cert row would move -- which is the whole reason
    // round 3 added a row of its own, and why the new weight arms had to be answered with a longer prompt
    // rather than by dropping the loop's gate.
    const auto loop_row = need_struct(256, 5000 + 1024, 0, 4096, 1024, false);
    const std::uint64_t loop_smax =
        5000ULL + 4096ULL + qi::ImageGeometry::derive(256, 256).tokens;
    const std::uint64_t loop_plane = loop_smax * dims.intermediate * qi::kImageElementBytes;
    std::printf("cert row 256x256 edit (1024^2 reference, 5000 non-pad prompt rows, 1024 pad rows): total %s "
                "bytes (%llu MiB), predicted_peak %s bytes (%llu MiB), site %s\n",
                std::to_string(loop_row.total()).c_str(),
                static_cast<unsigned long long>(loop_row.total() / MiB),
                std::to_string(loop_row.predicted_peak).c_str(),
                static_cast<unsigned long long>(loop_row.predicted_peak / MiB),
                qi::peak_claim_site_name(loop_row.predicted_peak_site));
    check(loop_smax == 9352ULL && loop_plane == 229834752ULL &&
              loop_plane > ledger.block_slot_bytes &&
              loop_row.predicted_peak == loop_plane &&
              loop_row.predicted_peak_site == qi::PeakClaimSite::kLoopPlane,
          "the row that keeps the loop's site a gate wins the max with one sMlp plane, above the block slot "
          "that now outwidens the 8,480-row sequence",
          "s_max " + std::to_string(loop_smax) + " rows, sMlp plane " + std::to_string(loop_plane) +
              " bytes, slot " + std::to_string(ledger.block_slot_bytes) + " bytes, peak " +
              std::to_string(loop_row.predicted_peak) + " bytes at site " +
              qi::peak_claim_site_name(loop_row.predicted_peak_site));
    // The cert pins this row's predicted side too, so the number it freezes is one this tree prints and the
    // floor the cert enforces is satisfiable on it.
    check(loop_row.total() >= loop_row.predicted_peak &&
              loop_row.total() >= loop_plane + 512ULL * MiB,
          "the loop-winner row's admission clears the buffer the lane hands the loop, plus the reservation "
          "floor the cert gates on",
          "total " + std::to_string(loop_row.total()) + " bytes vs the reservation " +
              std::to_string(loop_plane) + " bytes plus 512 MiB");
}

static void test_predicted_peak_is_the_largest_single_allocation() {
    constexpr std::uint32_t kText = 32; // the certified row's kept prompt rows
    const std::uint64_t MiB = 1024ULL * 1024ULL;
    const auto certified = need_struct(768, kText, 0, 0, 0, false);
    const auto cands = t2i_single_allocations(768, kText);

    std::uint64_t widest = 0;
    const char* widest_name = "";
    for (const SingleAlloc& c : cands) {
        if (c.bytes > widest) { widest = c.bytes; widest_name = c.what; }
    }
    check(certified.predicted_peak == widest,
          "the certified row's peak is the widest single buffer the route allocates",
          "predicted_peak " + std::to_string(certified.predicted_peak) + " bytes (" +
              std::to_string(certified.predicted_peak / MiB) + " MiB), the widest restated buffer is " +
              std::to_string(widest) + " bytes (" + std::to_string(widest / MiB) + " MiB): " + widest_name);
    // THE SAFETY PROPERTY, per buffer: the reservation must clear every single allocation the lane makes,
    // so a peak narrowed at any site (a decoder stage that gains a wider plane, a tower buffer, the latent
    // upload) fails here with that buffer named and sized, not 17 minutes into a served draw.
    for (const SingleAlloc& c : cands) {
        check(certified.predicted_peak >= c.bytes,
              "the peak covers every single allocation the route makes",
              std::string(c.what) + " is " + std::to_string(c.bytes) + " bytes (" +
                  std::to_string(c.bytes / MiB) + " MiB) and the ledger reserves " +
                  std::to_string(certified.predicted_peak) + " (" +
                  std::to_string(certified.predicted_peak / MiB) + " MiB)");
    }
    check(certified.predicted_peak < 2ULL * widest,
          "the peak is the site's own widest buffer, not a padded ceiling",
          "predicted_peak " + std::to_string(certified.predicted_peak) + " vs twice the widest restated "
          "buffer " + std::to_string(2ULL * widest) + " (" + widest_name + ")");

    // The deployed figure, exactly: the buffer that killed the job, by name and by product.
    const auto big = need_struct(2048, kText, 0, 0, 0, false);
    check(big.predicted_peak == 2304ULL * MiB && 288ULL * 2048ULL * 2048ULL * qi::kImageElementBytes == 2304ULL * MiB,
          "the peak at 2048 is exactly the allocation the deployed job died on: 2304 MiB = 288 * 2048 * 2048 * 2",
          "predicted_peak at 2048 is " + std::to_string(big.predicted_peak / MiB) + " MiB, want 2304 MiB");

    // THE DOUBLE-BILL GUARD (the review's C1). total() is the SEVEN terms, and the reservation lives INSIDE
    // one of them: vae_peak bills the winning stage's whole simultaneous set, and the set is `planes` copies
    // of the exact plane the reservation is -- dup_up allocates xup (image_pipeline.cu:399), sc (:403) and
    // tfin (:392) one at a time and all three stand at :392. So the row pays for three planes of 324 MiB, not
    // four. A total() that sums the peak as an eighth term, a reservation that stops being the size of the
    // plane the decode allocates, or a stage whose plane count is not the three the graph really allocates,
    // all fail here with the numbers printed.
    const std::uint64_t seven = certified.dit_activations + certified.latent_and_velocity +
                                certified.resident_weights + certified.vae_peak + certified.rope_and_tables +
                                certified.vision_peak + certified.reference_encode_peak;
    check(certified.total() == seven,
          "total() equals the sum of the seven term fields, with no committed-peak addend in the expression",
          "total " + std::to_string(certified.total()) + ", seven terms " + std::to_string(seven) +
              ", peak " + std::to_string(certified.predicted_peak) + ", the row bills " +
              std::to_string((certified.total() - seven) / MiB) + " MiB of decode bytes beyond its " +
              std::to_string(certified.vae_peak / MiB) + " MiB of decode planes");
    // The winning stage, read off the artifact's own decoder table the same way the ledger walks it: the
    // stage whose single plane is the widest, and how many of them the graph keeps live at once.
    const qi::VaeTopology& topo = shipped_topology();
    const qi::ImageGeometry g768 = qi::ImageGeometry::derive(768, 768);
    std::uint32_t winning_planes = 0;
    std::uint64_t winning_plane = 0;
    {
        std::uint32_t sh = g768.hl, sw = g768.wl;
        for (const auto& stage : topo.up_stages) {
            if (stage.doubles_side) { sh *= 2U; sw *= 2U; }
            const std::uint64_t one = static_cast<std::uint64_t>(stage.channels_out) * sh * sw *
                                      qi::kImageElementBytes;
            if (one > winning_plane) { winning_plane = one; winning_planes = stage.planes; }
        }
    }
    check(certified.predicted_peak > 0 && certified.predicted_peak == winning_plane &&
              winning_planes == 3U && certified.vae_peak == 3ULL * certified.predicted_peak &&
              certified.predicted_peak < certified.resident_weights,
          "the reservation is the size of the plane the decode writes: it equals the winning stage's single "
          "plane, that stage keeps exactly three of them live (xup, sc, tfin at image_pipeline.cu:399, :403, "
          ":392), vae_peak is exactly 3 * the peak, and the peak is far under the resident weights, so it is "
          "one buffer and not a second total in disguise",
          "peak " + std::to_string(certified.predicted_peak) + ", winning stage plane " +
              std::to_string(winning_plane) + " with " + std::to_string(winning_planes) +
              " planes, vae_peak " + std::to_string(certified.vae_peak) + ", resident " +
              std::to_string(certified.resident_weights));

    // Monotone in the canvas, the way every other term is: the serving layer's canvas walk lowers the peak
    // with the side it walks to, which is what makes a 503 that names it a card the client can answer.
    const std::uint64_t p512  = need_struct(512, kText, 0, 0, 0, false).predicted_peak;
    const std::uint64_t p1024 = need_struct(1024, kText, 0, 0, 0, false).predicted_peak;
    check(p512 < certified.predicted_peak && certified.predicted_peak < p1024 && p1024 < big.predicted_peak,
          "the peak grows with the canvas, so the canvas walk is a lever on it as it is on the rest",
          "512 " + std::to_string(p512 / MiB) + " MiB, 768 " +
              std::to_string(certified.predicted_peak / MiB) + " MiB, 1024 " + std::to_string(p1024 / MiB) +
              " MiB, 2048 " + std::to_string(big.predicted_peak / MiB) + " MiB");

    // THE PEAK IS THE JOB'S OWN SCOPE, NOT THE WHOLE ROUTE. On a 256^2 edit with the widest reference the
    // tower allows (8192 patches), the VAE encoder's level-0 plane is the biggest single buffer on the card
    // -- and it is NOT the reservation, because the reservation is a plane some stage of the job writes and
    // nobody hands a buffer to the encoder (encode_reference_image is its own call, before the job) or to the
    // ViT (it runs in the interlude, before the loop, and frees inside its own call). Those planes are billed
    // by their own terms, which total() sums, and the checks below name both the term and the plane, so the
    // arms that left the peak's list are visible here rather than silently gone.
    const auto edit = need_struct(256, 32 + 1024, 0, 8192, 1024, true);
    const std::uint64_t ref_area   = 8192ULL * 16ULL * 16ULL;  // 16x16 pixels per latent token
    // The encoder's level 0, at its OWN channel pair (96 -> 96, the table beside the ledger's encoder
    // term): the level's single widest plane is 96 channels over the whole reference area, and every
    // deeper level trades channels for area (192 at a quarter, 384 at a sixteenth, 768 at a sixty-fourth
    // and a two-hundred-fifty-sixth), so level 0 is the widest plane the encoder allocates on this row.
    const std::uint64_t enc_level0 = 96ULL * ref_area * qi::kImageElementBytes;
    const std::uint64_t vit_up     = 8192ULL * 4304ULL * qi::kImageElementBytes; // d_up, the tower's widest
    const std::uint64_t dec_256    = 288ULL * 256ULL * 256ULL * qi::kImageElementBytes;
    // The job's own scope on this row, restated from the sites: the joint sequence is the 32 non-pad prompt
    // rows over the [8192 reference + 256 target] latent tokens, so s_max = 8480 rows, the loop's widest
    // single buffer is one of the three sMlp planes (b_proj, b_gate, b_hidden at image_pipeline.cu:1017-1023) at
    // mlp wide -- and at that length it is NOT the widest buffer the job has. One CopyLane block slot is
    // allocated as a single Buf of the whole streamed block plan, image_block_bytes(dims), and it is wider:
    // 218,194,432 against an sMlp plane of 208,404,480. That is the whole-branch review's Important 2, in
    // numbers, on the certified edit shape: the reservation admission booked was the loop's plane, and the
    // lane asked the driver for a slot 9,789,952 bytes wider, unbilled by the peak and unobserved by the
    // guard at the site. The row below it is the shape where the loop's plane still wins the max, which is the
    // gate that keeps the LOOP's handover live; losing it quietly would be the other half of the same defect.
    const qi::DiTDims dims = shipped_dims();
    const std::uint64_t e_d   = dims.hidden, e_mlp = dims.intermediate;
    const std::uint64_t e_smax = 32ULL + 8192ULL + qi::ImageGeometry::derive(256, 256).tokens;
    const std::uint64_t e_smlp = e_smax * e_mlp * qi::kImageElementBytes;
    const std::uint64_t e_sd   = e_smax * e_d * qi::kImageElementBytes;
    const std::uint64_t e_slot = qi::image_block_bytes(dims);
    check(edit.predicted_peak == e_slot && e_slot > e_smlp && e_smlp > e_sd && e_sd > dec_256 &&
              edit.predicted_peak >= dec_256,
          "on an edit row the peak is the widest buffer of the JOB's scope, whatever kind of buffer that is: "
          "one CopyLane block slot, allocated as a single Buf, above the loop's widest sMlp plane, above the "
          "sD plane and above the 256 decode plane it must clear",
          "peak " + std::to_string(edit.predicted_peak / MiB) + " MiB, block slot " +
              std::to_string(e_slot / MiB) + " MiB, sMlp plane " +
              std::to_string(e_smlp / MiB) + " MiB at s_max " + std::to_string(e_smax) +
              " rows, sD plane " + std::to_string(e_sd / MiB) + " MiB, decode plane " +
              std::to_string(dec_256 / MiB) + " MiB");
    // THE LOOP'S SITE IS STILL A GATE, and says so by winning a row. The review of round 2 found that a loop
    // handover nobody can reach stays green when it is deleted, and the certified family's prompts are all
    // short, so the shape that makes the loop the widest buffer of the job has to be a row of its own here
    // (and in the cert, which is where the claim is measured on the card). s_max 9,264 rows: above the
    // threshold where an sMlp plane passes a block slot, which is image_block_bytes / (mlp * 2) = 8,878 rows.
    const std::uint64_t l_extra = 784ULL;                       // 816 non-pad prompt rows, pads aside
    const auto long_joint = need_struct(256, 32 + 1024 + static_cast<std::uint32_t>(l_extra), 0, 8192,
                                        1024, true);
    const std::uint64_t l_smax = 32ULL + l_extra + 8192ULL + qi::ImageGeometry::derive(256, 256).tokens;
    const std::uint64_t l_smlp = l_smax * e_mlp * qi::kImageElementBytes;
    check(l_smax == 9264ULL && l_smlp > e_slot,
          "the row that keeps the loop's handover a gate really is above the slot on the loop's side: 9,264 "
          "joint rows, an sMlp plane above one block slot",
          "s_max " + std::to_string(l_smax) + " rows, sMlp plane " + std::to_string(l_smlp) +
              " bytes (" + std::to_string(l_smlp / MiB) + " MiB), block slot " + std::to_string(e_slot) +
              " bytes (" + std::to_string(e_slot / MiB) + " MiB)");
    check(long_joint.predicted_peak == l_smlp &&
              long_joint.predicted_peak_site == qi::PeakClaimSite::kLoopPlane &&
              edit.predicted_peak_site == qi::PeakClaimSite::kBlockSlot,
          "the ledger's max moves to the buffer that is actually widest, and names the site the bytes go to: "
          "the loop's plane on a long joint sequence, one block slot on the certified edit shape -- every arm "
          "that wins has a site that claims it",
          "long row peak " + std::to_string(long_joint.predicted_peak / MiB) + " MiB at site " +
              std::to_string(static_cast<int>(long_joint.predicted_peak_site)) + " (want " +
              std::to_string(static_cast<int>(qi::PeakClaimSite::kLoopPlane)) + "), edit row peak " +
              std::to_string(edit.predicted_peak / MiB) + " MiB at site " +
              std::to_string(static_cast<int>(edit.predicted_peak_site)) + " (want " +
              std::to_string(static_cast<int>(qi::PeakClaimSite::kBlockSlot)) + ")");
    // The encoder's widest plane is ABOVE the reservation on this row and is not an arm of it: what pays for
    // it is reference_encode_peak, which prices every instant of the encode. The tower's d_up is covered by
    // vision_peak the same way (it is under the reservation here, and the ceiling over it is
    // kVisionWorstReferencePatches, which run_vision_tower refuses above).
    check(enc_level0 > edit.predicted_peak && edit.reference_encode_peak >= enc_level0 &&
              edit.vision_peak >= vit_up,
          "the encoder's level-0 plane, the widest buffer on this row, is not an arm of the reservation and "
          "is covered by its own term, as the tower's d_up is by vision_peak",
          "encoder level 0 " + std::to_string(enc_level0 / MiB) + " MiB vs reference_encode_peak " +
              std::to_string(edit.reference_encode_peak / MiB) + " MiB, d_up " +
              std::to_string(vit_up / MiB) + " MiB vs vision_peak " +
              std::to_string(edit.vision_peak / MiB) + " MiB, peak " +
              std::to_string(edit.predicted_peak / MiB) + " MiB");

    // THE TOWER IS NOT THE JOB, AND THE PEAK SAID SO. The prompt text tower's deepstack taps are planes the
    // ROUTE allocates outside the job on a floor canvas with a wide reference: the tower runs in the interlude
    // (src/serve/image_text_tower.cpp:152 run_text_tower, :189 run_conditioned_text_tower) and text_tower.cu's
    // tower_forward allocates and frees them inside its own call, before run_image_job is entered -- the job is
    // handed the finished embeds. One tap (64 MiB, below) is WIDER than the widest plane any stage of this
    // row's decode allocates (the 256 canvas's 36 MiB), which is what made it a live danger to the peak before
    // this round: an arm for it in the peak's list would then have won the ledger's max and left the job
    // holding, from its drot site, a buffer no stage of the job writes -- the dead hoard the review of this
    // round named. It stays out of the peak's list for the same reason as the encoder's plane below, and
    // latent_and_velocity is where the ledger bills it (image_device_need.h, text_tower_activations, the three
    // deepstack taps). What the check demands is the pair of facts that keeps it honest: the tap is not the
    // row's reservation, the site that IS the reservation is a handable one, and all three taps are billed.
    const auto deepstack_row = need_struct(256, 32, 0, 1024, 8192, true);
    const std::uint64_t tap =
        8192ULL * test_vision().out_hidden * qi::kImageElementBytes;  // one deepstack tap
    check(deepstack_row.predicted_peak != tap && tap > dec_256 &&
              deepstack_row.predicted_peak == e_slot &&
              deepstack_row.predicted_peak_site == qi::PeakClaimSite::kBlockSlot &&
              deepstack_row.latent_and_velocity >= 3ULL * tap,
          "the prompt tower's deepstack tap is no arm of the reservation even where it is wider than every "
          "plane the row's decode allocates, the reservation belongs to a site that owns its buffer, and "
          "latent_and_velocity covers all three taps",
          "peak " + std::to_string(deepstack_row.predicted_peak / MiB) + " MiB at site " +
              std::to_string(static_cast<int>(deepstack_row.predicted_peak_site)) + " (want " +
              std::to_string(static_cast<int>(qi::PeakClaimSite::kBlockSlot)) + ", one block slot " +
              std::to_string(e_slot / MiB) + " MiB), decode plane " +
              std::to_string(dec_256 / MiB) + " MiB, one tap " + std::to_string(tap / MiB) +
              " MiB, latent_and_velocity " +
              std::to_string(deepstack_row.latent_and_velocity / MiB) + " MiB");

    // The accessor the serve and the pipeline call is the field the cert reads: one implementation, so the
    // price the admission books cannot drift from the reservation the job takes.
    const qi::ResidentLedger ledger = shipped_resident();
    const qi::ImageDeviceNeedRequest req{
        .geometry        = qi::ImageGeometry::derive(768, 768),
        .dims            = test_dims(),
        .text_tokens     = kText,
        .negative_tokens = 0,
        .ref_tokens      = 0,
        .blocks_resident = qi::kImageResidentBlocks,
        .vision_tokens   = 0,
        .vision          = qi::VisionLaneDims{},
        .reference_lanes   = 0U,
        .reference_patches = 0U,
        .vae               = shipped_topology(),
        .resident          = ledger,
    };
    check(qi::image_device_predicted_peak(req) == certified.predicted_peak,
          "image_device_predicted_peak is the field, not a second implementation of it",
          "accessor " + std::to_string(qi::image_device_predicted_peak(req)) + " field " +
              std::to_string(certified.predicted_peak));
}

// THE PEAK IS ALSO THE CEILING OVER THE JOB'S OWN UPLOADS (whole-branch review, Important 2).
// test_predicted_peak_is_the_largest_single_allocation() certifies the peak against the route's activation
// planes. The lane does not only write planes: it UPLOADS the weights it runs on -- the nine resident
// top-level operands (image_pipeline.cu:989-996, txt_in_norm at :831-832), the two CopyLane block slots
// (image_pipeline.cu:140-156), the decode graph's operands -- and every one of those is its own Buf, so its
// own cudaMallocAsync, in the job's own device scope. A reservation that clears the widest plane but not the
// widest upload is a job that cannot pay for its own peak: it gets the bytes anyway, from a driver the
// admission never booked, and PeakReservation::observe never sees it, so require_accounted() has nothing to
// refuse. That is the same "bytes the reservation owns, nobody writes" class Task 5 closed for the decode
// plane, one scope over, and it is why the arm has to be handed to whoever owns the allocation.
//
// THE FLOOR CANVAS IS THE ROW THAT SHOWS IT, by the products the review itself quotes. At 256^2 the widest
// plane any stage of the decode allocates is 288 * 256 * 256 * 2 = 37,748,736 bytes -- which is what the
// reservation was, and the number admission booked the job for -- while the lane asks the driver for one
// block slot of image_block_bytes(dims) = 218,194,432 bytes and one resident top-level operand of
// 4 * D * D * 2 = 134,217,728 bytes (modulation, the widest of the nine). Both are resident_weights' bytes,
// billed by the inventory the binder reports; neither was an arm of the peak. The check below is the
// per-buffer safety property of the suite above, run where the max is NOT an activation plane.
static void test_predicted_peak_covers_the_bytes_the_job_uploads() {
    constexpr std::uint32_t kText = 32; // the certified row's kept prompt rows
    const std::uint64_t MiB = 1024ULL * 1024ULL;
    const qi::DiTDims dims = shipped_dims();

    // The two buffers the review named, pinned by their own products before anything else: if either figure
    // moves, the row below stops being the review's case and this line says so rather than quietly testing a
    // shape nobody asked about.
    const std::uint64_t slot          = qi::image_block_bytes(dims);
    const std::uint64_t top_widest    = qt::expected_dit_max_top_level_object_bytes(dims);
    const std::uint64_t modulation    = 4ULL * dims.hidden * dims.hidden * qi::kImageElementBytes;
    const std::uint64_t decode_plane  = 288ULL * 256ULL * 256ULL * qi::kImageElementBytes;
    check(slot == 218194432ULL && top_widest == 134217728ULL && modulation == top_widest &&
              decode_plane == 37748736ULL,
          "the floor canvas's weight buffers are the review's figures: one slot of 218,194,432 bytes, the "
          "widest resident top-level operand 134,217,728 (modulation, 4 * D * D * 2), against the 256 decode "
          "plane of 37,748,736 that used to be the whole reservation",
          "slot " + std::to_string(slot) + ", top-level widest " + std::to_string(top_widest) +
              ", modulation " + std::to_string(modulation) + ", decode plane " +
              std::to_string(decode_plane));
    check(top_widest > decode_plane && slot > top_widest,
          "on this canvas the widest single allocation of the job is a buffer it UPLOADS, not a plane it "
          "writes: the slot beats the modulation operand and both beat the widest decode plane, so the peak "
          "cannot be an activation question only",
          "slot " + std::to_string(slot / MiB) + " MiB, top-level widest " +
              std::to_string(top_widest / MiB) + " MiB, decode plane " +
              std::to_string(decode_plane / MiB) + " MiB");

    // THE SAFETY PROPERTY, at the canvas where it was false: the reservation clears every single allocation
    // the lane makes, weight uploads and slots included. Restated from the sites, never read from the ledger.
    const auto floor256 = need_struct(256, kText, 0, 0, 0, false);
    const auto cands    = t2i_single_allocations(256, kText);
    std::uint64_t widest = 0;
    const char* widest_name = "";
    for (const SingleAlloc& c : cands) {
        if (c.bytes > widest) { widest = c.bytes; widest_name = c.what; }
    }
    for (const SingleAlloc& c : cands) {
        check(floor256.predicted_peak >= c.bytes,
              "the peak covers every single allocation the route makes, INCLUDING the buffers it uploads",
              std::string(c.what) + " is " + std::to_string(c.bytes) + " bytes (" +
                  std::to_string(c.bytes / MiB) + " MiB) and the ledger reserves " +
                  std::to_string(floor256.predicted_peak) + " bytes (" +
                  std::to_string(floor256.predicted_peak / MiB) + " MiB) on the 256 floor: the job would ask "
                  "the driver for a buffer the admission never booked");
    }
    check(floor256.predicted_peak == widest,
          "and it is exactly the widest of them, not a padded ceiling: on the floor canvas that is a buffer "
          "the job uploads",
          "predicted_peak " + std::to_string(floor256.predicted_peak) + " bytes (" +
              std::to_string(floor256.predicted_peak / MiB) + " MiB), the widest restated buffer is " +
              std::to_string(widest) + " bytes (" + std::to_string(widest / MiB) + " MiB): " + widest_name);
    check(floor256.predicted_peak < 2ULL * widest,
          "the floor row's peak is the site's own widest buffer, not a padded ceiling",
          "predicted_peak " + std::to_string(floor256.predicted_peak) + " vs twice the widest restated "
          "buffer " + std::to_string(2ULL * widest) + " (" + widest_name + ")");
    // Not a second total, either: the bytes of the buffer the reservation becomes are billed once by
    // resident_weights, which is the term that prices the inventory the upload fills.
    check(floor256.total() >= floor256.predicted_peak &&
              floor256.resident_weights >= floor256.predicted_peak,
          "the upload-sized reservation is inside the account: resident_weights bills the buffer the bytes "
          "become, so the peak arm is not an eighth term",
          "resident_weights " + std::to_string(floor256.resident_weights / MiB) + " MiB, peak " +
              std::to_string(floor256.predicted_peak / MiB) + " MiB, total " +
              std::to_string(floor256.total() / MiB) + " MiB");

    // THE BINDING'S OWN WEIGHT OBJECTS, PINNED AT BOTH ROWS (the review's Important 2: the peak's take() list
    // read none of them). The figures first, by product. The widest single role of a block is the
    // [intermediate, hidden] FP8 operand as [codes][one BF16 scale per row]: 12288 * 4096 + 12288 * 2 =
    // 50,356,224 bytes. The widest weight object the binding reports is the max of that with the widest
    // top-level role, the modulation plane's 4 * D * D * 2 = 134,217,728. The ledger item quoted 50,341,632 B
    // for this pair; that number is in no test, no artifact field and no derivation in this tree, and the two
    // figures above are what the shipped container's binder actually folds (test_image_dit_weights.cpp pins
    // the first of them, test_image_resident_ledger.cpp pins the second as a max) -- disclosed, not hidden.
    const std::uint64_t obj  = expected_dit_max_object_bytes(dims);
    const std::uint64_t role = expected_dit_max_block_object_bytes(dims);
    check(role == 12288ULL * 4096ULL + 12288ULL * 2ULL && role == 50356224ULL &&
              obj == 134217728ULL && obj == top_widest && role < slot && obj < slot,
          "the binder's two weight-object figures are the shipped artifact's, by product, and both sit under "
          "one block slot -- which is why arming them moves no certified peak",
          "widest block role " + std::to_string(role) + " bytes (want 50,356,224 = 12288 * 4096 + 12288 * 2), "
          "widest weight object " + std::to_string(obj) + " bytes (want 134,217,728, equal to the top-level "
          "arm's closed form), one slot " + std::to_string(slot) + " bytes");
    // The two rows, with the fields filled the way compute_resident_ledger fills them from a bound artifact
    // (off DiTWeights; the fixture's ledger builder prices the billing fields only, so the fill is stated
    // here, from the restatements above). Arming the pair has to be FREE on the certified shapes: the slot
    // that wins both rows is wider than either figure, take() is a strict max, and the arms are a max and not
    // an addend. Every golden in this file is unchanged because of this check, and this is where that is shown.
    qi::ResidentLedger weighted = shipped_resident();
    weighted.dit_max_object_bytes       = obj;
    weighted.dit_max_block_object_bytes = role;
    const auto cert_w   = need_struct(768, kText, 0, 0, 0, false, &weighted);
    const auto floor_w  = need_struct(256, kText, 0, 0, 0, false, &weighted);
    const auto cert_0   = need_struct(768, kText, 0, 0, 0, false);
    check(cert_w.predicted_peak == cert_0.predicted_peak &&
              cert_w.predicted_peak_site == cert_0.predicted_peak_site &&
              cert_w.total() == cert_0.total() &&
              floor_w.predicted_peak == floor256.predicted_peak &&
              floor_w.predicted_peak_site == floor256.predicted_peak_site &&
              floor_w.total() == floor256.total(),
          "arming the two weight objects moves NOTHING on the certified 768 row or on the 256 floor: the same "
          "peak, the same winning site, the same admission, on both",
          "768: peak " + std::to_string(cert_w.predicted_peak) + " vs " +
              std::to_string(cert_0.predicted_peak) + ", site " +
              std::to_string(static_cast<int>(cert_w.predicted_peak_site)) + " vs " +
              std::to_string(static_cast<int>(cert_0.predicted_peak_site)) + ", total " +
              std::to_string(cert_w.total()) + " vs " + std::to_string(cert_0.total()) +
              "; 256: peak " + std::to_string(floor_w.predicted_peak) + " vs " +
              std::to_string(floor256.predicted_peak) + ", site " +
              std::to_string(static_cast<int>(floor_w.predicted_peak_site)) + " vs " +
              std::to_string(static_cast<int>(floor256.predicted_peak_site)) + ", total " +
              std::to_string(floor_w.total()) + " vs " + std::to_string(floor256.total()));
    // ...and the coverage the pair exists to give, stated as the per-buffer safety property of the two checks
    // above: the reservation clears the binding's widest weight objects on both rows. Delete the arms from
    // image_device_need.h and an artifact whose weight objects outgrew its planes and slots has no ceiling.
    check(cert_w.predicted_peak >= obj && cert_w.predicted_peak >= role &&
              floor_w.predicted_peak >= obj && floor_w.predicted_peak >= role,
          "the reservation clears the widest weight object and the widest block role on both rows, which is "
          "the coverage the peak did not have",
          "768 peak " + std::to_string(cert_w.predicted_peak) + " bytes, 256 peak " +
              std::to_string(floor_w.predicted_peak) + " bytes, want both >= weight object " +
              std::to_string(obj) + " and >= block role " + std::to_string(role));
}

// THE HANDOVER ITSELF, driven on the host. The reservation is a promise only while its bytes land on the
// buffer the job WRITES: an unclaimed reservation is a hoard beside the work, unbilled and unread, the
// deployed late-OOM class comes back, and every figure of the ledger stays right, because the ledger cannot
// see where its bytes went. The pipeline performs the handover on the card -- run_image_job takes the bytes at
// its drot site, the DiT loop's widest plane is the per-block b_proj Buf (image_pipeline.cu:1017-1023), and the
// decode's planes go through VaeGraph::alloc (dup_up's xup/sc/tfin at :384, :388, :392) -- and all three drive
// ONE machine, qi::PeakReservation (models/qwen_image/image_device_need.h), so its contract is testable here:
// the ONE claim, the mutual exclusion of the two sites, and the under-bill guard being LIVE on a claimed row
// (the review's Open 1: an early return on the claimed flag silences the refusal on exactly the rows where the
// reservation is the plane the decode writes) and for the site that did not win it (Open 2).
static void test_peak_reservation_is_claimed_by_the_site_that_wins() {
    const std::uint64_t MiB = 1024ULL * 1024ULL;
    char plane_storage = '\0';
    void* const plane  = &plane_storage;  // the job's own Buf, as far as the machine is concerned

    // THE THREE ROWS THAT DRIVE THE THREE KINDS OF SITE: the certified 768 row, whose reservation is the
    // decode's plane; the 256 floor with the certified edit route's 8,480-row joint sequence, whose reservation
    // is one CopyLane block slot (the whole-branch review's case, and the reason this function drives a slot as
    // well as a plane); and the same floor canvas with 9,264 joint rows, where the loop's sMlp plane passes a
    // slot and the loop wins again. The two longer rows differ by 784 prompt rows -- one above the threshold
    // image_block_bytes / (mlp * 2) = 8,878 rows, one below it -- and which site the bytes go to is the whole
    // difference, so the pair is what stops the ledger from quietly handing every row's reservation to the
    // same site.
    const auto certified = need_struct(768, 32, 0, 0, 0, false);
    const auto edit      = need_struct(256, 32 + 1024, 0, 8192, 1024, true);
    const auto long_joint = need_struct(256, 32 + 1024 + 784, 0, 8192, 1024, true);
    const qi::DiTDims dims = shipped_dims();
    const std::uint64_t e_smax = 32ULL + 8192ULL + qi::ImageGeometry::derive(256, 256).tokens;
    const std::uint64_t l_smax = 32ULL + 784ULL + 8192ULL + qi::ImageGeometry::derive(256, 256).tokens;
    const std::size_t loop_plane =
        static_cast<std::size_t>(l_smax * dims.intermediate * qi::kImageElementBytes);
    const std::size_t slot_bytes =
        static_cast<std::size_t>(shipped_resident().block_slot_bytes);
    const std::size_t decode_plane =
        static_cast<std::size_t>(certified.predicted_peak);
    check(decode_plane == 324ULL * MiB && loop_plane == 227672064ULL && slot_bytes == 218194432ULL &&
              l_smax == 9264ULL && e_smax == 8480ULL,
          "the three rows drive the three kinds of site: the 768 reservation is the 324 MiB decode plane, the "
          "floor canvas with the certified edit sequence reserves one block slot (208 MiB), and the floor "
          "canvas with 9,264 joint rows reserves one sMlp plane (217 MiB), above the slot",
          "decode plane " + std::to_string(decode_plane / MiB) + " MiB, sMlp plane " +
              std::to_string(loop_plane) + " bytes (" + std::to_string(loop_plane / MiB) + " MiB) at s_max " +
              std::to_string(l_smax) + " rows, block slot " + std::to_string(slot_bytes) + " bytes (" +
              std::to_string(slot_bytes / MiB) + " MiB)");
    check(edit.predicted_peak == static_cast<std::uint64_t>(slot_bytes) &&
              long_joint.predicted_peak == static_cast<std::uint64_t>(loop_plane),
          "and the ledger agrees with the rows it is being driven on, arm by arm, before a single claim is made",
          "edit row peak " + std::to_string(edit.predicted_peak) + " want one slot " +
              std::to_string(slot_bytes) + "; long row peak " + std::to_string(long_joint.predicted_peak) +
              " want one sMlp plane " + std::to_string(loop_plane));

    // 1. The certified case: the plane of exactly the reserved size is served from the job's own buffer.
    qi::PeakReservation dec;
    dec.reserve(plane, decode_plane);
    dec.observe(1152ULL * 192ULL * 192ULL * qi::kImageElementBytes);  // an early stage's plane, well under
    void* const dec_taken = dec.take(decode_plane, qi::PeakClaimSite::kDecodePlane);
    check(dec_taken == plane,
          "the decode's widest plane is served from the reservation, so the job holds ONE buffer of that size",
          "take returned " + std::to_string(reinterpret_cast<std::uintptr_t>(dec_taken)) +
              ", the job's plane is " + std::to_string(reinterpret_cast<std::uintptr_t>(plane)));
    check(dec.claimed && dec.claim_site == qi::PeakClaimSite::kDecodePlane,
          "the claim is recorded as the decode's, which is what the CUDA cert asserts on the card",
          "claimed " + std::to_string(dec.claimed) + ", site " +
              std::to_string(static_cast<int>(dec.claim_site)));

    // 2. THE UNDER-BILL GUARD IS LIVE ON A CLAIMED ROW (Open 1). The refusal of a plane above the reservation
    // is the whole safety claim of the term ("a peak below what the pipeline asks for ... the decode graph
    // refuses such a plane at the site", image_device_need.h). A claimed reservation is the CERTIFIED shape,
    // so a guard that returns early once the bytes were handed out is a guard that never runs in production.
    qi::PeakReservation over;
    over.reserve(plane, decode_plane);
    check(over.take(decode_plane, qi::PeakClaimSite::kDecodePlane) == plane,
          "the row is the claimed shape, as every certified row is",
          "claimed " + std::to_string(over.claimed));
    over.observe(decode_plane + MiB);  // a plane the ledger's arm did not price
    bool threw_claimed = false;
    try { over.require_accounted(); } catch (const std::exception&) { threw_claimed = true; }
    check(threw_claimed,
          "a claimed reservation whose site asked for MORE than the admission booked is refused at the site: "
          "the under-bill is the direction the deployed 2048 job died of, and the certified rows are claimed",
          "reservation " + std::to_string(decode_plane / MiB) + " MiB, widest site " +
              std::to_string((decode_plane + MiB) / MiB) + " MiB, refused " +
              std::to_string(threw_claimed));

    // 3. An UNCLAIMED reservation with nothing above it is NOT a failure (the ruling on the residual): a row
    // whose sites are all smaller than the bytes offered frees them at job-scope exit.
    qi::PeakReservation unclaimed;
    unclaimed.reserve(plane, loop_plane);
    unclaimed.observe(288ULL * 256ULL * 256ULL * qi::kImageElementBytes);  // the 256 decode plane, under it
    bool threw_unclaimed = false;
    try { unclaimed.require_accounted(); } catch (const std::exception&) { threw_unclaimed = true; }
    check(!threw_unclaimed,
          "a reservation no site asked for, with every site under it, is not refused",
          "reservation " + std::to_string(loop_plane / MiB) + " MiB, widest site " +
              std::to_string((288ULL * 256ULL * 256ULL * qi::kImageElementBytes) / MiB) + " MiB");

    // 4. THE LOOP WINS THE LONG ROW, SO THE LOOP TAKES THE BYTES (Open 2). The pipeline reaches the loop's
    // plane first (the per-block scratch is allocated before the loop, image_pipeline.cu:1001-1003) and the
    // decode afterwards, and the ledger's max is ONE buffer, so the two claims are mutually exclusive and the
    // guard stays live over the site that lost the claim.
    qi::PeakReservation joint;
    joint.reserve(plane, loop_plane);
    void* const loop_taken = joint.take(loop_plane, qi::PeakClaimSite::kLoopPlane);
    check(loop_taken == plane,
          "on a loop-winner row the LOOP is served from the reservation, so the job holds three sMlp planes and "
          "not four: the reservation's bytes ARE one of them",
          "take returned " + std::to_string(reinterpret_cast<std::uintptr_t>(loop_taken)) +
              ", the job's plane is " + std::to_string(reinterpret_cast<std::uintptr_t>(plane)));
    check(joint.take(loop_plane, qi::PeakClaimSite::kDecodePlane) == nullptr,
          "the decode cannot also take the reservation: one claim, so the max stays one buffer",
          "second take claimed " + std::to_string(joint.claimed) + " at site " +
              std::to_string(static_cast<int>(joint.claim_site)));
    check(joint.claim_site == qi::PeakClaimSite::kLoopPlane,
          "the claim is recorded as the loop's, which is what the CUDA cert asserts on the card",
          "site " + std::to_string(static_cast<int>(joint.claim_site)));
    joint.observe(2048ULL * MiB);  // a decode plane above the reservation, on the row the loop claimed
    bool threw_loop_claimed = false;
    try { joint.require_accounted(); } catch (const std::exception&) { threw_loop_claimed = true; }
    check(threw_loop_claimed,
          "the guard accounts for the site that WON: a plane of the other site above the reservation is "
          "refused, claimed loop row or not",
          "reservation " + std::to_string(loop_plane / MiB) + " MiB, decode plane 2048 MiB, refused " +
              std::to_string(threw_loop_claimed));

    // 5. THE LEDGER NAMES THE SITE ITS PRICE IS FOR. The pipeline's handover fires on a size equality, so the
    // arm that won the max and the site that is served are the same fact: the decode's plane on the certified
    // row, ONE BLOCK SLOT on the certified edit shape, the loop's plane on the row with the long joint
    // sequence. This is the check the whole-branch review's Important 2 turns on: before the upload arms
    // existed, the edit row's ledger said "loop" and the lane then asked the driver for a slot the reservation
    // never covered, and nothing in the job was served from a buffer of that size.
    check(certified.predicted_peak_site == qi::PeakClaimSite::kDecodePlane &&
              edit.predicted_peak_site == qi::PeakClaimSite::kBlockSlot &&
              long_joint.predicted_peak_site == qi::PeakClaimSite::kLoopPlane,
          "the ledger says which arm won, so the site the reservation is handed to has one source: the decode's "
          "plane on the certified row, one block slot on the certified edit shape, the loop's plane on the "
          "loop-winner row",
          "certified site " + std::to_string(static_cast<int>(certified.predicted_peak_site)) +
              " (want " + std::to_string(static_cast<int>(qi::PeakClaimSite::kDecodePlane)) + "), edit site " +
              std::to_string(static_cast<int>(edit.predicted_peak_site)) + " (want " +
              std::to_string(static_cast<int>(qi::PeakClaimSite::kBlockSlot)) + "), long row site " +
              std::to_string(static_cast<int>(long_joint.predicted_peak_site)) + " (want " +
              std::to_string(static_cast<int>(qi::PeakClaimSite::kLoopPlane)) + ")");
    // ...and the name the cert asserts is the same fact, spelled once (image_device_need.h,
    // peak_claim_site_name, which tests/models/qwen_image/test_image_need_ledger_real.cu reads instead of
    // writing its own literals). A site with no name is a site the cert cannot assert.
    check(std::string(qi::peak_claim_site_name(qi::PeakClaimSite::kBlockSlot)) == "slot" &&
              std::string(qi::peak_claim_site_name(qi::PeakClaimSite::kResidentWeight)) == "weight" &&
              std::string(qi::peak_claim_site_name(qi::PeakClaimSite::kDecodeOperand)) == "operand" &&
              std::string(qi::peak_claim_site_name(qi::PeakClaimSite::kLoopPlane)) == "loop" &&
              std::string(qi::peak_claim_site_name(qi::PeakClaimSite::kDecodePlane)) == "decode" &&
              std::string(qi::peak_claim_site_name(qi::PeakClaimSite::kWeightObject)) == "weight_object" &&
              std::string(qi::peak_claim_site_name(qi::PeakClaimSite::kBlockObject)) == "block_object" &&
              std::string(qi::peak_claim_site_name(qi::PeakClaimSite::kNone)) == "",
          "every handable site has exactly one published spelling, including the five the reviews added, and "
          "kNone has none: the cert reads the claim name off this function, so a site missing here is a "
          "handover the cert reports as none",
          "slot/weight/operand/loop/decode/weight_object/block_object/none as read from peak_claim_site_name");

    // 5b. THE JOB'S OWN UPLOADS ARE SITES TOO (whole-branch review, Important 2). These three arms cannot win
    // the max on the shipped shape -- one slot (218,194,432) is wider than the widest resident top-level
    // operand (134,217,728) and wider than any operand the decode graph names -- so they are driven at their
    // OWN sizes, which is exactly how the pipeline reaches them: run_image_job hands the machine to
    // image_device_util.h's alloc_accounted at every upload, and the allocation that matches the reservation
    // is served from it. The first is the review's case verbatim: it is the edit row's reservation, and the
    // lane runs kImageResidentBlocks of them per job.
    const std::uint64_t top_widest  = qt::expected_dit_max_top_level_object_bytes(dims);
    const std::uint64_t operand     = shipped_resident().vae_decoder_max_operand_bytes;
    // The pair this round adds, restated from the roles' shapes above: the binder's widest weight object (on
    // this artifact the modulation plane, which is why it TIES the top-level arm above -- take() is a strict
    // max, so the tie stays with the older site) and one block's widest role. Both sit under a slot, so arming
    // them moves no certified figure, which is the point of the pair and what the pins below hold the ledger to.
    const std::uint64_t max_object  = expected_dit_max_object_bytes(dims);
    const std::uint64_t max_role    = expected_dit_max_block_object_bytes(dims);
    check(operand > 0 && operand < slot_bytes && top_widest < static_cast<std::uint64_t>(slot_bytes) &&
              max_object > 0 && max_object < static_cast<std::uint64_t>(slot_bytes) && max_role > 0 &&
              max_role < static_cast<std::uint64_t>(slot_bytes) && max_role <= max_object,
          "the five upload arms are priced and are all narrower than a block slot, which is why the slot is "
          "the one that wins the certified edit row",
          "one slot " + std::to_string(slot_bytes) + " bytes, widest resident top-level operand " +
              std::to_string(top_widest) + " bytes, widest decode-graph operand " + std::to_string(operand) +
              " bytes, binder's widest weight object " + std::to_string(max_object) +
              " bytes, widest block role " + std::to_string(max_role) + " bytes");
    struct SiteDrive {
        std::size_t     bytes;
        qi::PeakClaimSite site;
        const char*   what;
    };
    const std::vector<SiteDrive> drives = {
        {static_cast<std::size_t>(slot_bytes), qi::PeakClaimSite::kBlockSlot,
         "one CopyLane block slot (CopyLane::start, the whole streamed block plan in a single Buf)"},
        {static_cast<std::size_t>(top_widest), qi::PeakClaimSite::kResidentWeight,
         "the widest resident top-level upload (modulation, image_pipeline.cu:989-996)"},
        {static_cast<std::size_t>(operand),   qi::PeakClaimSite::kDecodeOperand,
         "the widest operand the decode graph uploads by name (VaeGraph::d3 / dl)"},
        // The claimed shape of the new pair: a weight object the binding reports as its widest is one of the
        // resident operands, and the resident operand HAS a Buf of its own, so the upload beside the loop is a
        // site that can be served from the reservation at that exact size.
        {static_cast<std::size_t>(max_object), qi::PeakClaimSite::kWeightObject,
         "the binder's widest single weight object (DiTWeights::max_object_bytes, a resident operand uploaded "
         "beside image_pipeline.cu:989-996)"},
    };
    for (const auto& d : drives) {
        qi::PeakReservation up;
        up.reserve(plane, d.bytes);
        // What the stage does first, claimed or not: it tells the machine the size it is about to hand
        // Buf::alloc (image_device_util.h, alloc_accounted). The claim is refused only afterwards.
        void* const got = up.take(d.bytes, d.site);
        check(got == plane && up.claimed && up.claim_site == d.site,
              "the reservation is served to the site that OWNS and WRITES the buffer, so an upload is not a "
              "buffer the driver was asked for behind the admission's back",
              std::string(d.what) + ": asked for " + std::to_string(d.bytes) + " bytes, take returned " +
                  std::to_string(reinterpret_cast<std::uintptr_t>(got)) + " vs the job's plane " +
                  std::to_string(reinterpret_cast<std::uintptr_t>(plane)) + ", claimed " +
                  std::to_string(up.claimed) + " at site " + std::to_string(static_cast<int>(up.claim_site)) +
                  " (want " + std::to_string(static_cast<int>(d.site)) + ")");
        check(up.take(d.bytes, qi::PeakClaimSite::kDecodePlane) == nullptr,
              "one claim per reservation, whatever kind of site won it: the max is still one buffer",
              std::string(d.what) + ": a second take at the decode site returned non-null, claimed " +
                  std::to_string(up.claimed));
        // THE UNDER-BILL GUARD IS LIVE AT THE UPLOAD SITE, which is the half of Important 2 that arming the
        // peak alone would not have fixed: an allocation above the booked bytes is refused even when it is
        // the site the reservation was for.
        up.observe(d.bytes + MiB);
        bool threw_up = false;
        try { up.require_accounted(); } catch (const std::exception&) { threw_up = true; }
        check(threw_up,
              "an upload one MiB above what the admission booked is refused at the site, claimed row or not: "
              "this is the refusal the CopyLane slot never reached before the review",
              std::string(d.what) + ": reservation " + std::to_string(d.bytes) + " bytes, site asked for " +
                  std::to_string(d.bytes + MiB) + " bytes, refused " + std::to_string(threw_up));
    }

    // THE OTHER SHAPE OF THE NEW PAIR: OBSERVED, NEVER CLAIMED. A role of a streamed block is the job's widest
    // single weight OBJECT (DiTWeights::max_block_object_bytes) and it has no Buf of its own: the lane lays it
    // into [offset, offset + dev_bytes) of a slot (image_device_util.h's upload_block_async), so the allocation
    // that owns those bytes is the slot, and the slot's claim is the kBlockSlot drive above. The streaming site
    // therefore tells the machine the role's own stride and asks for nothing (image_pipeline.cu, beside
    // lane.start: peak_res.observe(max_block_role_device_bytes(block_plan))). Both halves of that are gated
    // here, because both are load-bearing: the observation is what makes require_accounted() bound the widest
    // weight object of the job, and the refusal to claim is what keeps the reservation from being moved into a
    // range nobody owns while the slot that exists is allocated unbilled -- the under-bill class, by name.
    {
        const std::size_t role  = static_cast<std::size_t>(max_role);
        const std::size_t slot  = static_cast<std::size_t>(slot_bytes);
        qi::PeakReservation obs;
        obs.reserve(plane, slot);                      // the certified shape's reservation: one whole slot
        obs.observe(role);                             // what the streaming site does
        void* const got_role = obs.take(role, qi::PeakClaimSite::kBlockObject);   // what it must not get
        check(got_role == nullptr && !obs.claimed,
              "a block role is served nothing: its bytes are a range of the slot, and a claim from a range "
              "would hand the reservation's buffer to nobody",
              "role " + std::to_string(role) + " bytes against a reservation of " + std::to_string(slot) +
                  ": take returned " +
                  std::to_string(reinterpret_cast<std::uintptr_t>(got_role)) +
                  " (want 0), claimed " + std::to_string(obs.claimed) + " (want 0)");
        bool obs_threw = false;
        try { obs.require_accounted(); } catch (const std::exception&) { obs_threw = true; }
        check(!obs_threw,
              "an observed role under the reservation is not a refusal: the arm is priced, the bytes are the "
              "slot's, and the guard has nothing to complain about",
              "role " + std::to_string(role) + " bytes observed against " + std::to_string(slot) +
                  " reserved, refused " + std::to_string(obs_threw));
        // THE WITNESS THAT THE ARM IS NOT DECORATION: a job admitted on the block-object figure alone -- the
        // peak a ledger without this arm would price on an artifact whose planes and slots are all under one
        // role -- cannot run. The lane observes the role and allocates the slot above it, and the site refuses.
        qi::PeakReservation mis;
        mis.reserve(plane, role);
        mis.observe(role);                              // the streaming site, at the plan's own stride
        mis.observe(slot);                              // and the slot the lane then asks the driver for
        bool mis_threw = false;
        std::string mis_msg;
        try { mis.require_accounted(); } catch (const std::exception& e) { mis_threw = true; mis_msg = e.what(); }
        check(mis_threw,
              "a job admitted on the widest weight object alone is REFUSED at the site, because the slot the "
              "lane allocates beside it is wider: this is the refusal the block-object arm exists to reach",
              "reservation " + std::to_string(role) + " bytes, observed slot " + std::to_string(slot) +
                  " bytes, refused " + std::to_string(mis_threw) + " (message: " + mis_msg + ")");
    }

    // THE ALLOCATED-TWICE GUARD, in bytes (Open 2's arithmetic, and the same rule for the new arms).
    // dit_activations bills THREE sMlp planes -- the loop's b_proj, b_gate and b_hidden
    // (image_pipeline.cu:1017-1023) -- and the job may not hold a FOURTH buffer of that size that no term reads:
    // on the loop row the reservation's 217 MiB would be exactly that, an under-bill the 512 MiB interlude
    // margin only absorbs while s_max stays under 21,845 rows. The slot arm obeys the same rule from the other
    // term: resident_weights bills one block_slot_bytes per resident slot and the CopyLane holds exactly
    // kImageResidentBlocks of them, so the reservation must be one OF them, not one beside them.
    check(long_joint.dit_activations >= 3ULL * loop_plane &&
              static_cast<std::size_t>(long_joint.predicted_peak) == loop_plane &&
              long_joint.predicted_peak_site == qi::PeakClaimSite::kLoopPlane,
          "the loop's widest plane is billed three times, reserved once, and the reservation is the site that "
          "wins, so the job holds three buffers of that size and total() bills three",
          "dit_activations " + std::to_string(long_joint.dit_activations / MiB) + " MiB, three planes " +
              std::to_string(3ULL * loop_plane / MiB) + " MiB, peak " +
              std::to_string(long_joint.predicted_peak / MiB) + " MiB at s_max " + std::to_string(l_smax) +
              " rows");
    // ResidentLedger::total() does not sum vae_decoder_max_operand_bytes and ResidentLedger::inventory_bytes()
    // is total() minus one slot, so the term the slot's bytes are billed by is restatable here as the six
    // billed fields plus kImageResidentBlocks slots -- which is the identity the check below holds the ledger
    // to, and the reason the reservation is one of the billed slots rather than a seventh buffer beside them.
    const qi::ResidentLedger led = shipped_resident();
    const std::uint64_t billed_slots =
        static_cast<std::uint64_t>(qi::kImageResidentBlocks) * static_cast<std::uint64_t>(slot_bytes);
    // ResidentLedger::total() is the six billed fields, one block slot among them, and inventory_bytes() is
    // that total with the single slot taken back out; the ledger then bills kImageResidentBlocks slots. The
    // identity below is that definition restated from the fields, which is what makes the reservation one of
    // the billed slots rather than a seventh buffer beside them.
    const std::uint64_t six = led.dit_top_level_bytes + led.block_slot_bytes + led.vae_decoder_bytes +
                              led.vae_encoder_bytes + led.text_tower_bytes + led.unmodeled_bytes;
    check(edit.resident_weights == led.inventory_bytes() + billed_slots &&
              six == led.total() && led.inventory_bytes() == six - led.block_slot_bytes &&
              led.vae_decoder_max_operand_bytes < led.vae_decoder_bytes,
          "the slot reservation is one OF the block slots resident_weights bills, not one beside them: the "
          "term is the six billed fields plus exactly kImageResidentBlocks slots, and the peak bound the "
          "decode graph's operands ride in on moves none of those sums",
          "resident_weights " + std::to_string(edit.resident_weights) + " bytes, want the inventory " +
              std::to_string(led.inventory_bytes()) + " plus " + std::to_string(qi::kImageResidentBlocks) +
              " slots " +
              std::to_string(billed_slots) + " bytes, widest decode operand " +
              std::to_string(led.vae_decoder_max_operand_bytes) + " vs the decoder's whole " +
              std::to_string(led.vae_decoder_bytes));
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

    // True CFG raises it by at least the two negative text buffers -- d_pe_neg (:1017) and d_txt_neg
    // (:1019), each named by cfg_negative_stages above.
    constexpr std::uint32_t kTp = 512;
    const auto no_cfg = need_struct(kSide, kTp, 0, 0, 0, false);
    const auto cfg    = need_struct(kSide, kTp, kTp, 0, 0, false);
    const CfgNegativeStages stages = cfg_negative_stages(kTp, d);
    const std::uint64_t want_buffers = stages.pe_neg + stages.txt_neg;
    check(cfg.total() - no_cfg.total() >= want_buffers,
          "true CFG raises the need by at least the two negative text buffers",
          "CFG raised the total by " + std::to_string(cfg.total() - no_cfg.total()) + " bytes, want at least " +
              std::to_string(want_buffers) + " (d_pe_neg " + std::to_string(stages.pe_neg) +
              " + d_txt_neg " + std::to_string(stages.txt_neg) + ", at tp_neg = " + std::to_string(kTp) +
              ", D = " + std::to_string(d) + ")");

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

// THE LOOP SITE REFUSES ITS OWN PLANE BEFORE THE FIRST STEP (fix round 3, Open B). Round 2 gave the loop's
// widest Buf the reservation, and the re-review found the guard over it running only at
// image_pipeline.cu:1555 -- after every step and the whole decode. On a row whose loop plane is over the
// reservation the lane allocates the fourth plane, runs its 40 steps (the deployed row: ~17 minutes), and
// throws only then, as a FAILED job: the class the plan exists to kill, in its own words "a job that cannot
// pay for its own peak now fails in the first second instead of the last". The site's order is asserted two
// ways, because the site is CUDA-only: the machine driven in the pipeline's statement order with a counter
// only the loop advances, and the file itself, read and ordered.
static void test_the_loop_site_refuses_its_own_plane_before_the_first_step() {
    const std::uint64_t MiB = 1024ULL * 1024ULL;
    char plane_storage = '\0';
    void* const plane  = &plane_storage;
    const std::size_t loop_plane = 208404480ULL;  // 8,480 rows * 12288 * 2, the row pinned above

    // 1. THE MACHINE, IN THE PIPELINE'S ORDER. image_pipeline.cu:1019-1023 is observe, take, and the two
    // sibling allocs; the DiT loop opens at :1282-1283. An over-sized loop plane (the ledger's s_max model
    // falling under the pipeline's layout.expanded_len, image_pipeline.cu:750/723-724 -- a negative prompt
    // with fewer pad rows than the positive's is the reviewer's case) must be refused at the site.
    // (Re-pointed by Task 5's handover fix: the VaeGraph gained ownership of the reservation buffer beside
    // these sites, which moved them again. The guard below is what catches that drift; this prose follows it.)
    qi::PeakReservation over;
    over.reserve(plane, loop_plane);                    // the bytes the admission booked
    const std::size_t over_sized = loop_plane + MiB;    // what the lane's sMlp plane really is
    over.observe(over_sized);
    check(over.take(over_sized, qi::PeakClaimSite::kLoopPlane) == nullptr,
          "an over-sized loop plane is NOT served from the reservation: the lane would allocate a fourth "
          "plane of that size that no term of total() bills",
          "reservation " + std::to_string(loop_plane) + " bytes, plane " +
              std::to_string(over_sized) + " bytes, served from the reservation");
    int  steps_run = 0;
    bool refused   = false;
    try {
        over.require_accounted();                                  // the loop site's refusal
        for (int i = 0; i < 40; ++i) { ++steps_run; }               // the DiT loop, past the guard
    } catch (const std::exception&) { refused = true; }
    check(refused && steps_run == 0,
          "the loop site refuses an over-sized plane with ZERO steps run: the job dies in the first second, "
          "not 17 minutes in as a failed draw (the deployed row runs 40 steps)",
          "refused " + std::to_string(refused) + ", steps run " + std::to_string(steps_run) +
              " (want refused 1, steps 0)");

    // The same machine where the plane FITS: the guard is a bound, not a ban on the loop site.
    qi::PeakReservation fits;
    fits.reserve(plane, loop_plane);
    fits.observe(loop_plane);
    int  fitted_steps = 0;
    bool fitted_threw = false;
    try {
        fits.require_accounted();
        for (int i = 0; i < 40; ++i) { ++fitted_steps; }
    } catch (const std::exception&) { fitted_threw = true; }
    check(!fitted_threw && fitted_steps == 40,
          "a loop plane of exactly the reserved size is not refused, and the loop runs all 40 of its steps",
          "threw " + std::to_string(fitted_threw) + ", steps " + std::to_string(fitted_steps));

    // 2. THE ORDER, READ OUT OF THE SOURCE. No host test links image_pipeline.cu (CUDA-only), so the site's
    // POSITION in the job is a fact about the file, and the file is read here. Three statements, in this
    // order: the reservation's take at the loop site, the loop site's require_accounted(), the step loop's
    // opening. Delete the second and the lane is back to refusing 17 minutes in, which this line catches.
    const auto pipe = read_lines(cited_source("src/models/qwen_image/image_pipeline.cu"));
    const auto find_line = [&pipe](const std::string& needle) -> std::size_t {
        for (std::size_t i = 0; i < pipe.size(); ++i) {
            if (pipe[i].find(needle) != std::string::npos) { return i + 1; }
        }
        return 0ULL;  // absent
    };
    const std::size_t take_at  = find_line("peak_res.take(smlp_plane, PeakClaimSite::kLoopPlane)");
    const std::size_t guard_at = find_line("peak_res.require_accounted()");
    const std::size_t loop_at  = find_line("const std::size_t n_steps = inputs.timesteps.size();");
    check(take_at != 0ULL && guard_at != 0ULL && loop_at != 0ULL && take_at < guard_at && guard_at < loop_at,
          "the loop site's require_accounted() sits between the reservation's take (image_pipeline.cu:1020) "
          "and the DiT loop's opening (:1283 on this tree), so an unaffordable loop plane is refused before "
          "the first step is issued, not after the last one",
          "take at line " + std::to_string(take_at) + ", require_accounted at " +
              std::to_string(guard_at) + ", the step loop at " + std::to_string(loop_at) +
              " (want take < guard < loop; 0 = the statement is absent)");
}

// EVERY WINNING ARM OF THE PEAK HAS A SITE (fix round 3, Open C). The accepted rule that an UNCLAIMED
// reservation with nothing above it is not a refusal (image_device_need.h:1101-1105) is safe only while a
// row's winning arm always has a handover: an arm with no site is a buffer the job allocates that NO term of
// total() bills -- an under-bill of the entire peak, the shape the deployed 2048 job died of. It holds today
// by arithmetic the header proves in words (every unhandable arm is a strict fraction of the loop plane at
// the same s_max: sD 4096/12288 = 1/3, rope 1/48, velocity 1/192, layout 1/6144, d_mod 65,536 B, d_tproj
// 1,024 B, checked against tests/test_image_device_need.cpp:72-83 and image_weights.h:160). Words are not a
// gate. The sweep asserts it over every certified canvas, with the reference and CFG variants, plus the
// loop-winner rows the certified family does not contain (the certified prompts are all short, so every
// certified row is a decode winner and an arm that lost its site would go unmeasured).
// ---- the rope tables follow the passes the job runs (the whole-branch review's Important 2) ----
// The term used to bill `(s_pos + s_neg)` tables on EVERY row, and five D-wide constants where the shared
// set is two (d_ones, d_zeros) plus the txt_in_norm upload, which is resident WEIGHT bytes and already in
// resident_weights. With no negative prompt the second table is not allocated -- drot_neg exists only under
// neg_edit / use_cfg -- while s_neg is all_img, not zero, so the row priced a table the job never builds
// (4,194,304 bytes at 2048x2048), and the fifth buffer was priced at `hidden` where the binder binds it at
// `context_in`. The two checks below are the arithmetic, restated from the sites: 256 bytes a row per
// table, one table without a negative and two with one, and 4*D*2 for the two shared planes.
static void test_the_rope_tables_follow_the_passes_that_exist() {
    const std::uint64_t d       = shipped_dims().hidden;
    constexpr std::uint32_t kSide = 1024U;                        // 64 x 64 latent tokens
    const std::uint64_t target  = (kSide / 16ULL) * (kSide / 16ULL);
    const std::uint64_t rows_per_table_bytes = 64ULL * 2ULL * qi::kImageElementBytes;  // 256

    const auto plain = need_struct(kSide, 200, 0, 0, 0, false);   // the served default: no negative
    const auto cfg   = need_struct(kSide, 200, 512, 0, 0, false);
    const std::uint64_t s_pos = 200ULL + target;
    const std::uint64_t s_neg = 512ULL + target;

    check(plain.rope_and_tables == s_pos * rows_per_table_bytes + 4ULL * d * qi::kImageElementBytes,
          "a no-CFG draw is billed ONE rope table and the two shared 2D-wide planes",
          "rope_and_tables " + std::to_string(plain.rope_and_tables) + ", want " +
              std::to_string(s_pos * rows_per_table_bytes) + " (s_pos " + std::to_string(s_pos) +
              " rows at " + std::to_string(rows_per_table_bytes) + " bytes) + " +
              std::to_string(4ULL * d * qi::kImageElementBytes) +
              " (d_ones + d_zeros, 2*D elements each)");
    check(cfg.rope_and_tables == (s_pos + s_neg) * rows_per_table_bytes +
                                    4ULL * d * qi::kImageElementBytes,
          "the CFG draw is billed BOTH tables, the negative's at its own length",
          "rope_and_tables " + std::to_string(cfg.rope_and_tables) + ", want " +
              std::to_string((s_pos + s_neg) * rows_per_table_bytes) + " + " +
              std::to_string(4ULL * d * qi::kImageElementBytes));
    // The direction the fix is for: the second table appears exactly when the negative pass does, and the
    // constants term does not move with it. A ledger that billed s_neg on the no-CFG row fails the first;
    // one that kept billing the fifth (txt_in_norm) buffer fails the second, because the difference is
    // then the negative table AND nothing else.
    check(cfg.rope_and_tables > plain.rope_and_tables &&
              cfg.rope_and_tables - plain.rope_and_tables == s_neg * rows_per_table_bytes,
          "the rope term rises by exactly the negative table's rows, and by nothing on the constants",
          "the rows differ by " + std::to_string(cfg.rope_and_tables - plain.rope_and_tables) +
              " bytes, want the negative table's " + std::to_string(s_neg) + " rows = " +
              std::to_string(s_neg * rows_per_table_bytes));
    // The shared constants are d_ones and d_zeros, 2*D elements each: 4*D*2 bytes. The old term billed a
    // fifth D-wide plane, the txt_in_norm upload, which resident_weights bills from the bound reference
    // (compute_resident_ledger's nine top-level roles) -- a double-bill whose width was also the DiT's
    // hidden where the binding binds context_in.
    check(plain.rope_and_tables - s_pos * rows_per_table_bytes == 4ULL * d * qi::kImageElementBytes &&
              4ULL * d * qi::kImageElementBytes == 2ULL * (2ULL * d * qi::kImageElementBytes),
          "the constants of the rope term are the two 2D-wide shared planes, and no weight",
          "constants " + std::to_string(plain.rope_and_tables - s_pos * rows_per_table_bytes) +
              " bytes, want " + std::to_string(4ULL * d * qi::kImageElementBytes) + " = d_ones + d_zeros");
}

// ---- the ViT block's roles, counted from the two lists that create them ----
// The block-role term of vision_peak used to be (4*vh*vh + 3*vmlp*vh + 2*head_dim*2): the DiT block's
// THREE-MLP count (gate/up/down) copied onto a ViT block that binds and uploads TWO, and a per-element
// price of ONE byte for a BF16 set, with the vectors priced at head_dim -- the width of no operand of a
// ViT block. The fix bills the sixteen operands the tower uploads per layer at the shapes the binder
// binds them at. What this check does NOT do is restate the ledger: the counts of matrices and vectors
// below are read out of vision_tower.cu's block loop and image_weights.cpp's per-layer bind list, so a
// recipe that adds a role moves the expectation here and refuses a ledger that stopped following it.
static void test_the_vit_block_roles_are_the_operands_the_lane_makes() {
    constexpr std::uint32_t kRef = 4096U, kVis = 1024U, kNonPad = 32U;
    const auto v         = test_vision();
    const std::uint64_t vh  = v.hidden, vmlp = v.intermediate;
    const auto declared = need_struct(768, kNonPad + kVis, 0, kRef, kVis, true);

    // The per-patch planes of the same term, restated (they are the tower's live set, pinned above), so
    // the block-role part can be isolated from vision_peak without a second copy of it.
    const std::uint64_t p  = kRef;
    const std::uint64_t merge = v.merge * v.merge;
    const std::uint64_t patch_width = 3ULL * v.temporal * v.patch * v.patch;
    const std::uint64_t per_patch =
        11ULL * p * vh * qi::kImageElementBytes + p * vmlp * qi::kImageElementBytes +
        p * patch_width * qi::kImageElementBytes + p * (2ULL * 4ULL + 4ULL * 4ULL + 4ULL * 4ULL) +
        (p / merge) * v.out_hidden * qi::kImageElementBytes;
    check(declared.vision_peak > per_patch, "the lane bills its block roles beside the plane",
          "vision_peak " + std::to_string(declared.vision_peak) + ", per-patch planes " +
              std::to_string(per_patch));
    const std::uint64_t billed_roles = declared.vision_peak - per_patch;

    // The tower's upload list, read out of the file: the block loop's upload_ref(group).
    const auto tower = read_lines(cited_source("src/models/qwen_image/vision_tower.cu"));
    int uploads = 0;
    for (const auto& line : tower) {
        if (line.find("upload_ref(reader, block.") != std::string::npos) { ++uploads; }
    }
    // The binder's per-layer list, read out of the file, classified by the shape each role is bound at.
    const auto weights = read_lines(cited_source("src/models/qwen_image/image_weights.cpp"));
    int square = 0, mlp_matrices = 0, hidden_vectors = 0, inter_vectors = 0, head_dim_roles = 0;
    bool in_vision_blocks = false;
    for (const auto& line : weights) {
        if (line.find("vision/layers/") != std::string::npos) { in_vision_blocks = true; }
        if (line.find("bind_merger(out.merger") != std::string::npos) { in_vision_blocks = false; }
        if (!in_vision_blocks || line.find("row_take(") == std::string::npos) { continue; }
        if (line.find("{hidden, hidden}") != std::string::npos) { ++square; }
        else if (line.find("{inter, hidden}") != std::string::npos ||
                 line.find("{hidden, inter}") != std::string::npos) { ++mlp_matrices; }
        else if (line.find("{hidden}") != std::string::npos) { ++hidden_vectors; }
        else if (line.find("{inter}") != std::string::npos) { ++inter_vectors; }
        else if (line.find("head_dim") != std::string::npos) { ++head_dim_roles; }
    }
    check(uploads == 16 && square == 4 && mlp_matrices == 2 && hidden_vectors == 9 &&
              inter_vectors == 1 && head_dim_roles == 0,
          "the lane's one streamed block is sixteen operands: four square attention matrices, TWO MLP "
          "matrices, ten vectors, and no head_dim-sized operand",
          "tower uploads " + std::to_string(uploads) + " (want 16), square " + std::to_string(square) +
              " (want 4), MLP " + std::to_string(mlp_matrices) + " (want 2: mlp/fc1 and mlp/fc2 -- three "
              "is the DiT block's gate/up/down count), hidden vectors " +
              std::to_string(hidden_vectors) + " (want 9), inter vectors " +
              std::to_string(inter_vectors) + " (want 1), head_dim roles " +
              std::to_string(head_dim_roles) + " (want 0)");

    const std::uint64_t want_roles =
        static_cast<std::uint64_t>(square) * vh * vh * qi::kImageElementBytes +
        static_cast<std::uint64_t>(mlp_matrices) * vmlp * vh * qi::kImageElementBytes +
        (static_cast<std::uint64_t>(hidden_vectors) * vh +
         static_cast<std::uint64_t>(inter_vectors) * vmlp) *
            qi::kImageElementBytes;
    check(billed_roles == want_roles,
          "the block-role term is the uploaded operands at their bound shapes, in bytes",
          "billed " + std::to_string(billed_roles) + " bytes, want " + std::to_string(want_roles) +
              " = " + std::to_string(square) + "*vh*vh + " + std::to_string(mlp_matrices) +
              "*vmlp*vh + (" + std::to_string(hidden_vectors) + "*vh + " +
              std::to_string(inter_vectors) + "*vmlp), every element at 2 bytes, with vh " +
              std::to_string(vh) + " and vmlp " + std::to_string(vmlp) +
              "; the term this replaces billed (4*vh*vh + 3*vmlp*vh + 2*head_dim*2) = " +
              std::to_string(4ULL * vh * vh + 3ULL * vmlp * vh + 2ULL * v.head_dim *
                                                        qi::kImageElementBytes) +
              " bytes");
    // The direction, stated so a reviewer can see what moved: at the shipped shape the term is a NET
    // RAISE, because the old one priced every element at one byte while charging a third MLP matrix.
    const std::uint64_t old_roles =
        4ULL * vh * vh + 3ULL * vmlp * vh + 2ULL * v.head_dim * qi::kImageElementBytes;
    std::printf("ViT block roles per streamed block: billed %s bytes, the term it replaces %s bytes (%+lld)\n",
                std::to_string(billed_roles).c_str(), std::to_string(old_roles).c_str(),
                static_cast<long long>(billed_roles) - static_cast<long long>(old_roles));
}

// ---- txt_in_norm is bound at one width and read at another, and the job refuses the pair ----
// The pipeline runs ops::rmsnorm over view(d_tnorm.d, Di, 1) with Di = dit.dims.hidden, while the binder
// binds dit/txt_in/norm at {context_in} (image_weights.cpp). rmsnorm compares DECLARED shapes, so the
// refusal for a mismatched pair arrived one statement late, at the linear beside it (x.ne[0] == w.k):
// a job with context_in 1024 against heads 32 x head_dim 128 allocated a 2048-byte norm and read it 8192
// deep. The gate is in run_image_job's dims check. No host test links image_pipeline.cu (the CUDA target
// is kept out of host tests), so the gate's PRESENCE and its POSITION are the facts this suite can pin,
// read out of the file the way the loop site's order is pinned above.
static void test_the_txt_in_width_gate_is_in_the_dims_check() {
    const auto pipe = read_lines(cited_source("src/models/qwen_image/image_pipeline.cu"));
    const auto find_line = [&pipe](const std::string& needle) -> std::size_t {
        for (std::size_t i = 0; i < pipe.size(); ++i) {
            if (pipe[i].find(needle) != std::string::npos) { return i + 1; }
        }
        return 0ULL;
    };
    const std::size_t gate_at   = find_line("dit.dims.context_in != D");
    const std::size_t dims_at   = find_line("image job: dims or job size are unusable");
    const std::size_t rmsnorm_at = find_line("ops::rmsnorm(pe_v, view(d_tnorm.d, Di, 1)");
    const std::size_t upload_at = find_line("Uploaded tnorm = upload_ref(reader, dit.txt_in_norm);");
    check(gate_at != 0ULL && dims_at != 0ULL && gate_at < dims_at,
          "the dims check names the context_in/hidden pair, in the refusal that refuses it",
          "the clause at line " + std::to_string(gate_at) + ", the dims refusal at " +
              std::to_string(dims_at) + " (want gate < refusal; 0 = the clause is absent)");
    check(gate_at != 0ULL && rmsnorm_at != 0ULL && gate_at < rmsnorm_at && upload_at != 0ULL &&
              gate_at < upload_at,
          "the gate is above the txt_in_norm upload and the rmsnorm that reads it as [hidden,1], so the "
          "artifact is refused at the job's entry and not one statement into its front end",
          "gate " + std::to_string(gate_at) + ", upload " + std::to_string(upload_at) + ", rmsnorm " +
              std::to_string(rmsnorm_at));
}

// cfg_integer's guard is the loader's only defence for a negative count in the component config, and the
// lane has no host route to it: bind_dit() takes a Binder&, which needs a real Reader, and the container
// that carries one is outside this suite's reach (the artifact-backed suites gate on INFERNIX_TEST_ARTIFACT
// and return before any of this runs). So the fact this suite can pin is the guard's TEXT: is_number_unsigned
// in the clause that refuses, and no is_number_integer anywhere in the function body. The difference is the
// defect: is_number_integer accepts -1, get<std::uint64_t>() wraps it, and out.blocks.resize(4294967295)
// dies as std::length_error / std::bad_alloc where the header promises an ArtifactError.
static void test_the_config_integer_guard_refuses_negative_counts() {
    const auto weights = read_lines(cited_source("src/models/qwen_image/image_weights.cpp"));
    std::size_t open_at = 0ULL;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        if (weights[i].find("std::uint64_t cfg_integer(") != std::string::npos) {
            open_at = i + 1;
            break;
        }
    }
    check(open_at != 0ULL, "image_weights.cpp defines cfg_integer",
          "no definition of 'std::uint64_t cfg_integer(' in the bound file (0 = absent)");
    std::size_t close_at = weights.size();
    for (std::size_t i = open_at; i < weights.size(); ++i) {
        if (weights[i] == "}") { close_at = i + 1; break; }
    }
    check(close_at > open_at && close_at - open_at <= 20ULL,
          "the guard is the body of cfg_integer itself, not a helper it calls",
          "definition at " + std::to_string(open_at) + ", closing brace at " + std::to_string(close_at));
    std::string body;
    bool unsigned_guard = false, integer_guard = false, throws_artifact_error = false;
    for (std::size_t i = open_at; i < close_at; ++i) {
        body += weights[i];
        if (weights[i].find(".is_number_unsigned()") != std::string::npos) { unsigned_guard = true; }
        if (weights[i].find(".is_number_integer()") != std::string::npos) { integer_guard = true; }
        if (weights[i].find("throw ArtifactError") != std::string::npos) { throws_artifact_error = true; }
    }
    check(unsigned_guard && !integer_guard,
          "cfg_integer refuses on is_number_unsigned, the rule this file states beside the M-RoPE section "
          "reader, so a negative JSON integer is refused by name instead of wrapping to a huge count",
          "is_number_unsigned in the body: " + std::to_string(unsigned_guard) +
              ", is_number_integer in the body: " + std::to_string(integer_guard) + " (want yes / no)");
    check(throws_artifact_error,
          "the refusal is an ArtifactError, the fail-closed type the header promises for a config the "
          "loader cannot use",
          "no 'throw ArtifactError' between lines " + std::to_string(open_at) + " and " +
              std::to_string(close_at));
    // The consumer that made the wrap fatal: a layer count that feeds a block vector.
    check(body.find("get<std::uint64_t>()") != std::string::npos,
          "the guard returns through get<std::uint64_t>(), which is the conversion that wraps -1 - the "
          "reason the guard has to be the unsigned test",
          "no get<std::uint64_t>() in the body");
    std::size_t layers_at = 0ULL;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        if (weights[i].find("cfg_integer(config, \"num_layers\"") != std::string::npos) {
            layers_at = i + 1;
            break;
        }
    }
    check(layers_at != 0ULL,
          "a caller takes num_layers from cfg_integer, so a negative count is refused before out.blocks "
          "is sized from it",
          "no cfg_integer(config, \"num_layers\" call site (0 = absent)");
}

static void test_every_peak_winner_has_a_site() {
    struct Row {
        std::uint32_t side, text, neg, ref, vision;
        bool          with_vision;
        const char*   what;
    };
    const std::uint32_t kRefTokens = 4096U;  // a 1024^2 reference, the cap the serving layer admits
    const std::vector<Row> rows = {
        // Every certified canvas of the cert suite's sweep, plain, on true CFG, and on a reference.
        {256, 8, 0, 0, 0, false, "certified 256, plain"},
        {256, 8, 8, 0, 0, false, "certified 256, true CFG"},
        {256, 8 + kRefTokens / 4U, 0, kRefTokens, 0, false, "certified 256, with a 1024^2 reference"},
        {512, 8, 0, 0, 0, false, "certified 512, plain"},
        {512, 8, 8, 0, 0, false, "certified 512, true CFG"},
        {512, 8 + kRefTokens / 4U, 0, kRefTokens, 0, false, "certified 512, with a 1024^2 reference"},
        {768, 8, 0, 0, 0, false, "certified 768, plain"},
        {768, 8, 8, 0, 0, false, "certified 768, true CFG"},
        {768, 8 + kRefTokens / 4U, 0, kRefTokens, 1024, true, "certified 768, the edit route with the ViT lane"},
        {1024, 8, 0, 0, 0, false, "certified 1024, plain"},
        {1024, 8, 8, 0, 0, false, "certified 1024, true CFG"},
        {1024, 8 + kRefTokens / 4U, 0, kRefTokens, 0, false, "certified 1024, with a 1024^2 reference"},
        {1280, 8, 0, 0, 0, false, "certified 1280, plain"},
        {1280, 8, 8, 0, 0, false, "certified 1280, true CFG"},
        {1280, 8 + kRefTokens / 4U, 0, kRefTokens, 0, false, "certified 1280, with a 1024^2 reference"},
        {1536, 8, 0, 0, 0, false, "certified 1536, plain"},
        {1536, 8, 8, 0, 0, false, "certified 1536, true CFG"},
        {1536, 8 + kRefTokens / 4U, 0, kRefTokens, 0, false, "certified 1536, with a 1024^2 reference"},
        {1792, 8, 0, 0, 0, false, "certified 1792, plain"},
        {1792, 8, 8, 0, 0, false, "certified 1792, true CFG"},
        {1792, 8 + kRefTokens / 4U, 0, kRefTokens, 0, false, "certified 1792, with a 1024^2 reference"},
        {2016, 8, 0, 0, 0, false, "certified 2016, plain"},
        {2016, 8, 8, 0, 0, false, "certified 2016, true CFG"},
        {2016, 8 + kRefTokens / 4U, 0, kRefTokens, 0, false, "certified 2016, with a 1024^2 reference"},
        {2048, 8, 0, 0, 0, false, "certified 2048, plain"},
        {2048, 8, 8, 0, 0, false, "certified 2048, true CFG"},
        {2048, 8 + kRefTokens / 4U, 0, kRefTokens, 0, false, "certified 2048, with a 1024^2 reference"},
        // THE LONG-PROMPT FAMILY, which the certified prompts (8 rows) never reach at any canvas. Which of the
        // job's buffers is widest is arithmetic, not taste: an sMlp plane (s_max * mlp * 2 = s_max * 24,576
        // bytes a row) passes the widest decode plane on the 256 floor above 1,536 rows and on the 512 canvas
        // above 6,144, and it passes ONE BLOCK SLOT (image_block_bytes = 218,194,432 on the shipped dims, the
        // arm the whole-branch review added) only above s_max = 8,878 rows. So this family splits, and both
        // halves are gated: the four rows under 8,878 rows are the ones a slot wins (the shapes where the
        // review's fix changed the answer, and the reason the loop's site needed a shape of its own), and the
        // five above it are the rows the loop's handover exists for, the ones a handover that got quietly
        // unreachable would hide in. The guard below settles it by arithmetic, not by these labels.
        {256, 8224, 0, 0, 0, false,
         "the 256 floor with an 8,224-row prompt (s_max 8,480: a block slot is the widest buffer)"},
        {256, 8, 8216, 0, 0, false,
         "the 256 floor with a long NEGATIVE prompt (the CFG s_max driver, s_max 8,472: the slot)"},
        {256, 8 + kRefTokens / 4U, 0, kRefTokens, 1024, true,
         "the 256 floor with a 1024^2 reference (s_max 8 + 4,096 + 256 = 4,360: the slot)"},
        {512, 7168, 0, 0, 0, false, "the 512 canvas with a 7,168-row prompt (s_max 8,192: the slot)"},
        {256, 8960, 0, 0, 0, false,
         "the 256 floor with an 8,960-row prompt (s_max 9,216: the loop's plane beats a slot)"},
        {256, 8, 8952, 0, 0, false,
         "the 256 floor with an 8,952-row NEGATIVE prompt (s_max 9,208: the loop, on the CFG s_max driver)"},
        {256, 8 + kRefTokens / 4U + 4608U, 0, kRefTokens, 1024, true,
         "the 256 floor edit route with 4,608 more prompt rows than pad slots (s_max 4,616 + 4,352 = 8,968: "
         "the loop, on the route the cert's edit rows run)"},
        {512, 9216, 0, 0, 0, false,
         "the 512 canvas with a 9,216-row prompt (s_max 10,240: the loop, on a canvas above the floor)"},
        {768, 12000, 0, 0, 0, false,
         "the 768 canvas with a 12,000-row prompt (s_max 14,304: the loop, above even the 324 MiB decode "
         "plane)"},
    };
    // THE INDEPENDENT RESTATEMENT OF EVERY HANDABLE ARM, in bytes, from the shapes the lane really
    // allocates -- never from the ledger's own numbers. The sweep below does not ask the ledger what it
    // thinks and agree: it asks, then demands the answer be one of these, exactly, to the byte. That is the
    // pair of facts the dead-hoard regression violated: bytes the job held at the peak size that no site of
    // that size was ever served, which this table cannot express, because a site only appears here if a real
    // allocation of those bytes is restated.
    //
    // The arms deliberately WITHOUT a site (the tail's drms/fin pair at final_planes, the rope table, the sD
    // and velocity planes, the layout arrays, the latent the decode is handed) are not in this table on
    // purpose: if one of them ever won the max, the site would be kNone and the row below would fail.
    const qi::DiTDims dims = shipped_dims();
    const qi::ResidentLedger led = shipped_resident();
    // The binder's two weight-object fields, filled the way compute_resident_ledger fills them off a bound
    // artifact (DiTWeights::max_object_bytes / max_block_object_bytes; the fixture's ledger builder prices the
    // billing fields and the decode graph's bound only). A sweep that left them zero would price a ledger no
    // CUDA caller ever hands the pipeline, and the two newest arms would be tested by their absence -- exactly
    // the shape this gate exists to refuse. The restatements are from the roles' shapes, never from the ledger.
    qi::ResidentLedger weighted = led;
    weighted.dit_max_object_bytes       = expected_dit_max_object_bytes(dims);
    weighted.dit_max_block_object_bytes = expected_dit_max_block_object_bytes(dims);
    const qi::VaeTopology& topo = shipped_topology();
    const auto target_of = [&](std::uint32_t side) {
        return qi::ImageGeometry::derive(side, side).tokens;
    };
    const auto smax_of = [&](const Row& r) {
        const std::uint64_t vis = r.vision, img = static_cast<std::uint64_t>(r.ref) + target_of(r.side);
        const std::uint64_t jp = static_cast<std::uint64_t>(r.text) > vis ? r.text - vis : 0ULL;
        const std::uint64_t jn = static_cast<std::uint64_t>(r.neg)  > vis ? r.neg  - vis : 0ULL;
        const std::uint64_t sp = jp + img, sn = jn + img;
        return sn > sp ? sn : sp;
    };
    // The widest SINGLE Buf any stage of the decode allocates on this canvas: one plane of the mid stage at
    // the latent grid, and one plane of each up-stage at the side it works at (each doubling stage first
    // doubles the side, which is what makes the late low-channel stages dominate -- the {288 channels} stage
    // at the full canvas is the 2304 MiB the deployed 2048 job died on).
    const auto decode_widest = [&](std::uint32_t side) {
        const qi::ImageGeometry g = qi::ImageGeometry::derive(side, side);
        std::uint64_t widest = static_cast<std::uint64_t>(topo.mid_stage.channels_out) * g.hl * g.wl *
                              qi::kImageElementBytes;
        std::uint32_t sh = g.hl, sw = g.wl;
        for (const auto& stage : topo.up_stages) {
            if (stage.doubles_side) { sh *= 2U; sw *= 2U; }
            const std::uint64_t one = static_cast<std::uint64_t>(stage.channels_out) * sh * sw *
                                      qi::kImageElementBytes;
            if (one > widest) { widest = one; }
        }
        return widest;
    };
    struct Arm {
        std::uint64_t     bytes;
        qi::PeakClaimSite site;
        const char*       what;
    };
    for (const auto& r : rows) {
        const qi::ImageDeviceNeed n =
            need_struct(r.side, r.text, r.neg, r.ref, r.vision, r.with_vision, &weighted);
        const std::string where = std::string(r.what) + ": canvas " + std::to_string(r.side) +
            ", text " + std::to_string(r.text) + ", neg " + std::to_string(r.neg) + ", ref " +
            std::to_string(r.ref) + ", vision " + std::to_string(r.vision);
        const std::uint64_t s = smax_of(r);
        const std::vector<Arm> arms = {
            {s * dims.intermediate * qi::kImageElementBytes, qi::PeakClaimSite::kLoopPlane,
             "one of the loop's three sMlp planes"},
            {decode_widest(r.side),                          qi::PeakClaimSite::kDecodePlane,
             "one plane of the decode's widest stage"},
            {weighted.block_slot_bytes,                      qi::PeakClaimSite::kBlockSlot,
             "one CopyLane block slot"},
            {qt::expected_dit_max_top_level_object_bytes(dims), qi::PeakClaimSite::kResidentWeight,
             "the widest resident top-level upload"},
            {weighted.vae_decoder_max_operand_bytes,         qi::PeakClaimSite::kDecodeOperand,
             "the widest operand the decode graph uploads"},
            // LAST, in the order the ledger's take() walks them: a strict max leaves a size tie with the arm
            // listed first, and on this artifact the weight-object arm ties the top-level arm exactly
            // (134,217,728, the modulation plane) -- so the table must reproduce that precedence, and the row
            // that ever made the newer site win a tie would fail here, not in the cert.
            {weighted.dit_max_object_bytes,                  qi::PeakClaimSite::kWeightObject,
             "the binder's widest single weight object (a resident operand, claimed at its upload)"},
            {weighted.dit_max_block_object_bytes,            qi::PeakClaimSite::kBlockObject,
             "the widest single role of a streamed block (observed at the streaming site, owned by the slot)"},
        };
        std::uint64_t widest = 0;
        qi::PeakClaimSite widest_site = qi::PeakClaimSite::kNone;
        const char* widest_what = "";
        for (const auto& a : arms) {
            if (a.bytes > widest) { widest = a.bytes; widest_site = a.site; widest_what = a.what; }
        }
        const std::string winners = [&]() {
            std::string out;
            for (const auto& a : arms) {
                out += std::string("\n    ") + a.what + " = " + std::to_string(a.bytes) + " bytes at site " +
                       std::to_string(static_cast<int>(a.site));
            }
            return out;
        }();
        // The winner is named, and it is named as a site. kNone means the arm that won the max has no
        // handover, so the job allocates the peak as a buffer no term bills: total() below the peak.
        check(n.predicted_peak != 0ULL &&
                  n.predicted_peak_site != qi::PeakClaimSite::kNone &&
                  n.total() >= n.predicted_peak,
              "every arm that can win the peak has a handover, so the job never holds an unbilled plane of "
              "that size",
              where + ": site " + std::to_string(static_cast<int>(n.predicted_peak_site)) +
                  " (0 = kNone: the winner has no site), peak " + std::to_string(n.predicted_peak) +
                  " bytes, total " + std::to_string(n.total()) + " bytes");
        // ...and the row's label is the truth: the arm that won the ledger's max is the widest buffer the
        // route allocates on this row, restated here from the shapes, and the reservation is exactly those
        // bytes. A ledger that stopped pricing one of the arms, or a stage that gained a wider buffer nobody
        // restated, fails on the row that depends on it.
        check(n.predicted_peak == widest && n.predicted_peak_site == widest_site,
              "the peak is the restated widest allocation of the row, and the site is the one that owns it",
              where + ": ledger peak " + std::to_string(n.predicted_peak) + " at site " +
                  std::to_string(static_cast<int>(n.predicted_peak_site)) + "; restated widest is " +
                  std::to_string(widest) + " bytes (" + widest_what + ") at site " +
                  std::to_string(static_cast<int>(widest_site)) + ", s_max " + std::to_string(s) +
                  " rows:" + winners);
    }

    // THE TWO NEWEST SITES, WINNING A ROW OF THEIR OWN. On the shipped shape both weight-object arms are
    // dominated (one slot, 218,194,432 bytes, is wider than the 134,217,728-byte object and the 50,356,224-byte
    // role), so the sweep above can never make them the winner, and a handover that quietly stopped existing
    // would stay green through every certified canvas -- the exact blind spot this gate was written for. So the
    // arms are made widest, the way a recipe change would: the field is declared above the slot, the loop's
    // plane and every decode plane of the row. What the row then owes is the pair of facts the gate always
    // owes, per arm: the ledger names a site, total() covers it, and the site can be HANDED bytes of that size
    // -- by the claim, for the arm whose object is a Buf of its own (a resident operand, served by
    // alloc_accounted at its upload beside the loop), or by the observation, for the arm whose object is a
    // range of the slot (a block role, told to the guard at the streaming site and owned by the slot's alloc,
    // which is why the machine must refuse to serve it and why the slot above it must be refused).
    struct NewArm {
        std::uint64_t     bytes;
        qi::PeakClaimSite site;
        const char*       what;
        bool              claimed;   // a Buf of its own (claim), or a range of a slot (observation)?
    };
    char arm_plane_storage = '\0';
    void* const arm_plane = &arm_plane_storage;                 // the job's own Buf, as far as the machine sees
    const std::uint64_t arm_over = qi::image_block_bytes(dims) + (1ULL << 30);  // 1 GiB above a whole slot
    const std::vector<NewArm> new_arms = {
        {arm_over, qi::PeakClaimSite::kWeightObject,
         "the binder's widest single weight object, above every plane and every slot of the row", true},
        {arm_over, qi::PeakClaimSite::kBlockObject,
         "the widest single role of a streamed block, above every plane and every slot of the row", false},
    };
    for (const auto& a : new_arms) {
        qi::ResidentLedger led2 = shipped_resident();
        // The arm under test is the one the caller declares; the other is left at zero, which is what a CUDA
        // caller that carries only that figure does (predicted_peak_bytes_for fills both from one binding, and
        // a ledger that declares one of them prices one arm -- the pairing is the binder's, not the lane's).
        if (a.site == qi::PeakClaimSite::kWeightObject) { led2.dit_max_object_bytes = a.bytes; }
        else                                            { led2.dit_max_block_object_bytes = a.bytes; }
        const qi::ImageDeviceNeed n = need_struct(768, 8, 0, 0, 0, false, &led2);
        check(n.predicted_peak == a.bytes && n.predicted_peak_site == a.site &&
                  n.predicted_peak_site != qi::PeakClaimSite::kNone && n.total() >= n.predicted_peak,
              "a weight-object arm that wins the max names a site, and the admission covers it: no arm of "
              "this pair can be the peak without a handover behind it",
          std::string(a.what) + ": peak " + std::to_string(n.predicted_peak) + " at site " +
              std::to_string(static_cast<int>(n.predicted_peak_site)) + " (want " +
              std::to_string(static_cast<int>(a.site)) + " = " +
              qi::peak_claim_site_name(a.site) + "), total " + std::to_string(n.total()) + " bytes");
        qi::PeakReservation res;
        res.reserve(arm_plane, static_cast<std::size_t>(a.bytes));
        void* const got = res.take(static_cast<std::size_t>(a.bytes), a.site);
        if (a.claimed) {
            check(got == arm_plane && res.claimed && res.claim_site == a.site,
                  "the arm with a Buf of its own is SERVED the reservation at its exact size, which is what "
                  "the upload beside the loop does with it (alloc_accounted -> claim_reservation_into)",
                  std::string(a.what) + ": take returned " +
                      std::to_string(reinterpret_cast<std::uintptr_t>(got)) + " vs the plane " +
                      std::to_string(reinterpret_cast<std::uintptr_t>(arm_plane)) + ", claimed " +
                      std::to_string(res.claimed) + " at site " +
                      std::to_string(static_cast<int>(res.claim_site)));
        } else {
            check(got == nullptr && !res.claimed,
                  "the arm that is a range of a slot is served NOTHING: its bytes belong to the slot's alloc "
                  "(kBlockSlot), and a claim from a range would move the reservation into nobody's buffer",
                  std::string(a.what) + ": take returned " +
                      std::to_string(reinterpret_cast<std::uintptr_t>(got)) + " (want 0), claimed " +
                      std::to_string(res.claimed) + " (want 0)");
            // What the observation is FOR: the lane tells the guard the role's stride and then allocates the
            // slot it lives in. Priced at the role alone, that slot is above the reservation, and the site
            // refuses -- the refusal the arm exists to make reachable, and the reason the arm is not padding.
            res.observe(static_cast<std::size_t>(a.bytes));
            // The slot the lane allocates beside the role, one MiB ABOVE the reservation the admission booked:
            // the shape a mis-priced admission has (a peak derived without this arm, on an artifact whose
            // weight objects outgrew its planes), and the shape the observation exists to catch.
            const std::size_t over_slot = static_cast<std::size_t>(a.bytes) + (1ULL << 20);
            res.observe(over_slot);
            bool threw = false;
            try { res.require_accounted(); } catch (const std::exception&) { threw = true; }
            check(threw,
                  "an admission priced at the widest block role is refused at the site over the slot the lane "
                  "allocates beside it: the observed figure is a bound the guard enforces, not a printout",
                  std::string(a.what) + ": reservation " + std::to_string(a.bytes) + " bytes, observed slot " +
                      std::to_string(over_slot) + " bytes, refused " + std::to_string(threw));
        }
    }
}

// ---- THE WHOLE-LANE CITATION SWEEP ----
//
// The branch's audit story is that a named line is a VERIFIABLE CLAIM, not prose: "the ledger and the graph
// read one copy of the truth, and where they do not, a citation says so". The guard this section extends
// checked the four ranges it happened to name -- and those four were correct -- which is precisely the shape
// that lets the other fifty rot. The whole-branch review found citations walked a reader 212 lines into the
// wrong function while the file asserting its numbers had been read off the current tree. So the sweep now
// covers EVERY citation of the pipeline in src/models/qwen_image, src/serve and tests/, and each one has to
// say what it claims lives there.
//
// The rule, stated so a reader can tell what a failure means:
//   * every "image_pipeline.cu:<n>" or "image_pipeline.cu:<a>-<b>" in the swept directories, INCLUDING the
//     bare ":<n>" continuations that follow one on the same line, must appear in kCitedPipelineRanges;
//   * each declared range must still contain its needle, so a comment that survives a move is caught;
//   * a declared range nothing cites any more is an offense too, so the table cannot quietly accumulate
//     entries for comments somebody deleted.
//
// Keyed by the CITED range and not by the citing comment on purpose: re-flowing a comment must not break the
// guard, while changing a citation's NUMBERS -- the exact way these things rot -- is a new undeclared key.
struct CitedPipelineRange {
    int         first;   // the first line the citation says the thing is on
    int         last;    // the last one (== first for a single-line citation)
    const char* needle;  // the text the citation claims lives there -- copied out of the file, never retyped
};

// EVERY cited range in the lane. The needles are the allocation or declaration statement each citation
// points at, so the guard fails if the line moves out from under the comment or stops being what it was
// cited for. This file is inside the swept directories, so the entries below are written as numbers and
// code, never as "<file>:<n>" text: that would be found by its own sweep.
const CitedPipelineRange kCitedPipelineRanges[] = {
    // tests/test_image_device_need.cpp, the peak's upload arms: one CopyLane slot is a single Buf of the
    // whole streamed block plan, allocated in the job's own scope. The needle is the statement beside the
    // alloc that survives a change to the alloc's own form.
    {140, 156, "slot_p[i] = slot[i].d;"},
    // tests/models/qwen_image/test_image_need_ledger_real.cu:800: the VaeGraph's resident weight map, the
    // map the reference encode's lazy upload fills (item 8's certification names it as the reason the
    // encode's peak is not a purely isolated phase).
    {182, 182, "std::map<std::string, Uploaded> va;"},
    // src/models/qwen_image/image_pipeline.h:170
    {220, 238, "void* alloc(std::size_t bytes) {"},
    {220, 238, "peak->observe(bytes);"},
    {220, 238, "if (void* p = peak->take(bytes, PeakClaimSite::kDecodePlane)) {"},
    {220, 238, "b.alloc(bytes);"},
    // tests/models/qwen_image/test_image_need_ledger_real.cu:800, tests/models/qwen_image/
    // test_image_need_ledger_real.cu:885: the lazy upload, d3 / dl emplacing each name into `va` on first
    // use -- the site the encode's resident upload (assertion C) runs through, once per operand.
    {268, 283, "it = va.emplace(name, upload_ref(reader, vae.by_name.at(name), peak, PeakClaimSite::kDecodeOperand)).first;"},
    // tests/test_image_device_need.cpp:501
    {286, 298, "void* pm = alloc(tot * 2);"},
    {286, 298, "void* po = alloc(tot * 2);"},
    {286, 298, "void* chan = alloc(tot * 2);"},
    // tests/test_image_device_need.cpp:502
    {288, 288, "void* pm = alloc(tot * 2);"},
    // tests/test_image_device_need.cpp:502
    {290, 290, "void* po = alloc(tot * 2);"},
    // tests/test_image_device_need.cpp:503
    {293, 293, "retire(pm);"},
    // tests/test_image_device_need.cpp:503
    {294, 294, "void* chan = alloc(tot * 2);"},
    // src/models/qwen_image/artifact_constants.h:84
    {393, 396, "dresnet("},
    // src/models/qwen_image/image_device_need.h:464, src/models/qwen_image/image_device_need.h:566, src/models/qwen_image/image_device_need.h:767, tests/models/qwen_image/test_image_need_ledger_real.cu:170 (+6 more)
    {399, 399, "void* xup = alloc("},
    // src/models/qwen_image/image_device_need.h:465, src/models/qwen_image/image_device_need.h:566, src/models/qwen_image/image_device_need.h:767, tests/models/qwen_image/test_image_need_ledger_real.cu:170 (+5 more)
    {403, 403, "void* sc = alloc("},
    // src/models/qwen_image/image_device_need.h:465, src/models/qwen_image/image_device_need.h:566, src/models/qwen_image/image_device_need.h:767, tests/models/qwen_image/test_image_need_ledger_real.cu:170 (+3 more)
    {407, 407, "void* tfin = alloc("},
    // src/models/qwen_image/image_device_need.h:752
    {580, 581, "rope_row_floats(dit.rope) != kRopeC64HeadRowFloats"},
    // src/models/qwen_image/image_device_need.h:9
    {670, 670, "const std::size_t all_img = ref_tokens + img_tokens;"},
    // src/models/qwen_image/image_device_need.h:630
    {729, 729, "neg_edit = use_cfg;"},
    // src/models/qwen_image/image_device_need.h:638
    {736, 736, "layout_neg = build_joint_layout(dit.rope, mask_neg, shapes);"},
    // tests/test_image_device_need.cpp:1711
    {750, 750, "if (layout.expanded_len < static_cast<long long>(img_tokens)) {"},
    // src/models/qwen_image/image_device_need.h:637
    {756, 756, "S_neg = neg_edit ? static_cast<std::size_t>(layout_neg.expanded_len) : 0;"},
    // src/models/qwen_image/image_device_need.h:8
    {759, 760, "const std::size_t sD = s_max * D, sMlp = s_max * mlp0;"},
    // src/models/qwen_image/image_weights.cpp:837, tests/test_image_device_need.cpp:2386
    {801, 804, "dit.blocks[0].q,"},
    // tests/test_image_device_need.cpp:1153
    {823, 832, "Buf d_ones, d_zeros, d_tnorm, drot;"},
    {823, 832, "d_ones.alloc(2 * D * 2);"},
    {823, 832, "upload_ref(reader, dit.txt_in_norm);"},
    // src/models/qwen_image/image_device_need.h:744
    {827, 832, "d_ones.alloc(2 * D * 2);   h2d(d_ones.d, bits_o.data(), bits_o.size() * 2);"},
    // src/models/qwen_image/image_weights.cpp:830, tests/models/qwen_image/test_image_resident_ledger.cpp:134, tests/models/qwen_image/vae_topology_fixture.h:106
    {831, 832, "upload_ref(reader, dit.txt_in_norm);"},
    // src/models/qwen_image/image_device_need.h:568, tests/test_image_device_need.cpp:1151, tests/test_image_generation_service.cpp:2162
    {867, 867, "peak_res.reserve(d_peak, static_cast<std::size_t>(predicted_peak_bytes));"},
    // src/models/qwen_image/image_device_need.h:744
    {889, 898, "const auto bits = bits_of(layout.rope);"},
    // src/models/qwen_image/image_device_need.h:57, src/models/qwen_image/image_device_need.h:750, tests/test_image_device_need.cpp:1149, tests/test_image_generation_service.cpp:2008
    {890, 890, "drot.alloc(bits.size() * 2);"},
    // src/models/qwen_image/image_device_need.h:750, tests/test_image_device_need.cpp:1149, tests/test_image_generation_service.cpp:2008
    {897, 897, "drot.alloc(bits.size() * 2);"},
    // src/models/qwen_image/image_device_need.h:751
    {906, 906, "drot_neg.alloc(bits.size() * 2);"},
    // src/models/qwen_image/image_device_need.h:751
    {916, 916, "drot_neg.alloc(bits.size() * 2);"},
    // src/models/qwen_image/image_device_need.h:627
    {932, 932, "Buf d_target_mask_neg, d_image_ids_neg, d_scatter_row_neg, d_text_index_neg;"},
    // src/models/qwen_image/image_device_need.h:636
    {935, 935, "const std::size_t n = static_cast<std::size_t>(ly.expanded_len);"},
    // src/models/qwen_image/image_device_need.h:623, tests/test_image_device_need.cpp:1155, tests/test_image_device_need.cpp:724, tests/test_image_device_need.cpp:831 (+1 more)
    {963, 966, "target_mask.alloc(n);"},
    {963, 966, "image_ids.alloc(n * 4);"},
    // src/models/qwen_image/image_device_need.h:630
    {968, 972, "upload_layout(layout_neg,"},
    // src/models/qwen_image/image_device_need.h:628, tests/test_image_device_need.cpp:859
    {970, 972, "if (neg_edit) {"},
    // src/models/qwen_image/image_weights.cpp:829, tests/models/qwen_image/test_image_resident_ledger.cpp:134, tests/models/qwen_image/vae_topology_fixture.h:106, tests/test_image_device_need.cpp:2373 (+1 more)
    {989, 996, "upload_ref(reader, dit."},
    // tests/test_image_device_need.cpp:680, tests/test_image_generation_service.cpp:2163
    {999, 1062, "DiT per-block scratch (allocated once, reused every block and every step)."},
    // src/models/qwen_image/image_device_need.h:656, tests/test_image_device_need.cpp:1138, tests/test_image_device_need.cpp:1469, tests/test_image_device_need.cpp:873
    {1001, 1003, "for (Buf* b : {&b_ln1,"},
    {1001, 1003, "Buf b_ln1, b_mod1, b_dq, b_dk, b_dv, b_dqr, b_dkr, b_dattn, b_dattn_out, b_dx1, b_dln2,"},
    // tests/test_image_device_need.cpp:2188
    {1017, 1017, "Buf b_proj, b_gate, b_hidden;"},
    // src/models/qwen_image/image_device_need.h:656, tests/models/qwen_image/test_image_need_ledger_real.cu:90, tests/test_image_device_need.cpp:1142, tests/test_image_device_need.cpp:1281 (+3 more)
    {1017, 1023, "Buf b_proj, b_gate, b_hidden;"},
    {1017, 1023, "const std::size_t smlp_plane = sMlp * 2;"},
    {1017, 1023, "peak_res.observe(smlp_plane);"},
    {1017, 1023, "peak_res.take(smlp_plane, PeakClaimSite::kLoopPlane);"},
    {1017, 1023, "b_gate.alloc(smlp_plane);"},
    {1017, 1023, "b_hidden.alloc(smlp_plane);"},
    {1017, 1023, "b_proj.alloc(smlp_plane);"},
    // src/models/qwen_image/image_pipeline.h:169, tests/models/qwen_image/test_image_need_ledger_real.cu:302
    {1019, 1020, "peak_res.observe(smlp_plane);  // the reservation bounds this site too"},
    {1019, 1020, "peak_res.observe(smlp_plane);"},
    {1019, 1020, "peak_res.take(smlp_plane, PeakClaimSite::kLoopPlane);"},
    // src/models/qwen_image/image_device_need.h:495, src/models/qwen_image/image_device_need.h:517, src/models/qwen_image/image_device_need.h:567, src/models/qwen_image/image_device_need.h:599 (+1 more)
    {1019, 1023, "peak_res.observe(smlp_plane);  // the reservation bounds this site too"},
    // tests/test_image_device_need.cpp:1789
    {1020, 1020, "peak_res.take(smlp_plane, PeakClaimSite::kLoopPlane);"},
    // src/models/qwen_image/image_pipeline.h:172
    {1033, 1033, "peak_res.require_accounted();"},
    // src/models/qwen_image/image_device_need.h:658, tests/test_image_device_need.cpp:874
    {1047, 1062, "d_hs_img.alloc(all_img * D * 2);"},
    {1047, 1062, "d_txt.alloc(tp_max * D * 2);"},
    {1047, 1062, "d_txt2.alloc(tp_max * D * 2);"},
    {1047, 1062, "d_joint.alloc(sD * 2);"},
    {1047, 1062, "d_hb.alloc(sD * 2);"},
    {1047, 1062, "d_tproj.alloc(2 * td * 2);"},
    {1047, 1062, "d_mod.alloc(4 * D * 2 * 2);"},
    {1047, 1062, "d_ln.alloc(sD * 2);"},
    {1047, 1062, "d_norm_out.alloc(sD * 2);"},
    {1047, 1062, "d_sample.alloc(s_max * Cin * 2);"},
    // tests/test_image_device_need.cpp:1145
    {1048, 1048, "d_txt.alloc(tp_max * D * 2);"},
    // tests/test_image_device_need.cpp:1139
    {1050, 1050, "d_joint.alloc(sD * 2);"},
    // tests/test_image_device_need.cpp:1139
    {1051, 1051, "d_hb.alloc(sD * 2);"},
    // tests/test_image_device_need.cpp:1135
    {1052, 1052, "d_tproj.alloc(2 * td * 2);"},
    // src/models/qwen_image/image_device_need.h:611, tests/test_image_device_need.cpp:229, tests/test_image_device_need.cpp:658, tests/test_image_device_need.cpp:866
    {1052, 1059, "d_tproj.alloc(2 * td * 2);"},
    // tests/test_image_device_need.cpp:1137
    {1058, 1058, "d_mod.alloc(4 * D * 2 * 2);"},
    // tests/test_image_device_need.cpp:1139
    {1060, 1060, "d_ln.alloc(sD * 2);"},
    // tests/test_image_device_need.cpp:1140
    {1061, 1061, "d_norm_out.alloc(sD * 2);"},
    // tests/test_image_device_need.cpp:1144
    {1062, 1062, "d_sample.alloc(s_max * Cin * 2);"},
    // tests/test_image_device_need.cpp:1145
    {1064, 1064, "d_pe.alloc(tp_max * D * 2);"},
    // tests/test_image_device_need.cpp:745
    {1067, 1067, "if (use_cfg) {"},
    // src/models/qwen_image/image_device_need.h:667, tests/test_image_device_need.cpp:744
    {1068, 1068, "d_pe_neg.alloc(tp_neg * D * 2);"},
    // tests/test_image_device_need.cpp:2453, tests/test_image_device_need.cpp:780, tests/test_image_device_need.cpp:800
    {1068, 1070, "d_pe_neg.alloc(tp_neg * D * 2);"},
    // src/models/qwen_image/image_device_need.h:667, tests/test_image_device_need.cpp:744
    {1070, 1070, "d_txt_neg.alloc(tp_neg * D * 2);"},
    // tests/test_image_device_need.cpp:704
    {1444, 1453, "T vae_in(Cin * Hl * Wl);"},
    // src/models/qwen_image/image_device_need.h:568, src/models/qwen_image/image_device_need.h:714, tests/models/qwen_image/test_image_vae_topology.cpp:126, tests/test_image_device_need.cpp:1147 (+1 more)
    {1455, 1459, "d_vae.alloc(bits.size() * 2);"},
    {1455, 1459, "Buf d_vae;"},
    // src/models/qwen_image/image_device_need.h:715
    {1464, 1464, "VaeGraph vg{reader, vae, stream};"},
    // src/models/qwen_image/image_device_need.h:799
    {1535, 1535, "vg.drms(vx, final_in, Hh * Ww,"},
    // src/models/qwen_image/image_device_need.h:800
    {1539, 1539, "void* fin = vg.alloc(static_cast<std::size_t>(final_out)"},
    // src/models/qwen_image/image_pipeline.h:173, tests/test_image_device_need.cpp:1619
    {1555, 1555, "vg.require_peak_reservation_accounted();"},
    // src/models/qwen_image/image_device_need.h:881
    {1575, 1575, "EncodedReference encode_reference_image(artifact::Reader& reader,"},
    // tests/test_image_device_need.cpp:477, tests/test_image_device_need.cpp:973, tests/test_image_device_need.cpp:984
    {1575, 1749, "EncodedReference encode_reference_image(artifact::Reader& reader,"},
    // src/models/qwen_image/image_device_need.h:198, tests/test_image_device_need.cpp:473
    {1590, 1590, "constexpr std::size_t kEncoderLatentRows = 128;"},
    // src/models/qwen_image/image_device_need.h:887
    {1626, 1715, "Buf d_img;"},
    {1626, 1715, "d_img.alloc(bits.size() * 2);"},
    {1626, 1715, "d_img.retire(stream);"},
    {1626, 1715, "vae/encoder.conv_in.weight"},
    {1626, 1715, "static constexpr int kCin[5]"},
    {1626, 1715, "vae/encoder.down_blocks."},
    {1626, 1715, "vae/encoder.mid_block.attentions.0."},
    {1626, 1715, "vae/encoder.conv_out.weight"},
    {1626, 1715, "vae/quant_conv.weight"},
    // src/models/qwen_image/image_device_need.h:888
    {1629, 1629, "d_img.alloc(bits.size() * 2);"},
    // src/models/qwen_image/image_device_need.h:889, tests/test_image_device_need.cpp:479
    {1634, 1637, "vae/encoder.conv_in.weight"},
    // src/models/qwen_image/image_device_need.h:888, tests/test_image_device_need.cpp:478
    {1639, 1639, "d_img.retire(stream);"},
    // src/models/qwen_image/image_device_need.h:185, tests/test_image_device_need.cpp:464
    {1643, 1643, "static constexpr int kCin[5] = {96, 96, 192, 384, 768}, kCout[5] = {96, 192, 384, 768, 768};"},
    // src/models/qwen_image/image_device_need.h:890, tests/test_image_device_need.cpp:480
    {1644, 1683, "vae/encoder.down_blocks."},
    {1644, 1683, "for (int b = 0; b < 5; ++b) {"},
    // src/models/qwen_image/image_device_need.h:891, tests/test_image_device_need.cpp:481
    {1685, 1689, "vae/encoder.mid_block.attentions.0."},
    // src/models/qwen_image/image_device_need.h:892
    {1692, 1700, "vae/encoder.conv_out.weight"},
    // tests/test_image_device_need.cpp:482
    {1692, 1715, "void* n = vg.drms(x, 768, Hs * Ws, \"vae/encoder.norm_out.gamma\");"},
    // src/models/qwen_image/image_device_need.h:892
    {1704, 1715, "vae/quant_conv.weight"},
};

bool is_citation_ident_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
           c == '.' || c == '/' || c == '\\';
}

// The characters that make a preceding run part of a NAME. A path separator is deliberately NOT one of
// them: the fully-qualified form "src/models/qwen_image/image_pipeline.cu:1017" is the most common way the
// lane cites the file, and excluding it from the sweep would let exactly the citations a reader follows
// escape the guard. For a bare ":<n>" the wider set above still stands, so "text_tower.cu:640" is not
// mistaken for a pipeline claim.
bool is_citation_name_char(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' ||
           c == '.';
}

// True when "image_pipeline.cu:" starts at `at` and is not the tail of a longer name.
bool pipeline_citation_start(const std::string& line, std::size_t at) {
    static const std::string kTag = "image_pipeline.cu:";
    if (line.compare(at, kTag.size(), kTag) != 0) { return false; }
    return at == 0 || !is_citation_name_char(line[at - 1]);
}

std::size_t scan_digits(const std::string& line, std::size_t at) {
    while (at < line.size() && line[at] >= '0' && line[at] <= '9') { ++at; }
    return at;
}

long scan_number(const std::string& line, std::size_t from, std::size_t to) {
    long value = 0;
    for (std::size_t i = from; i < to; ++i) { value = value * 10 + (line[i] - '0'); }
    return value;
}

// Read "<digits>[-<digits>]" at `from`, or return (0,0) when there is no number there.
std::pair<int, int> read_range(const std::string& line, std::size_t from) {
    const std::size_t p = scan_digits(line, from);
    if (p == from) { return {0, 0}; }
    int first = static_cast<int>(scan_number(line, from, p));
    int last = first;
    if (p < line.size() && line[p] == '-') {
        const std::size_t r = scan_digits(line, p + 1);
        if (r > p + 1) { last = static_cast<int>(scan_number(line, p + 1, r)); }
    }
    return {first, last};
}

// Every pipeline citation on one line. Both shapes count: the explicit "image_pipeline.cu:<n>" and a bare
// ":<n>" on a line that already carries the filename -- the bare continuations are the shape the
// whole-branch review found the wrongest citations in, so they are not exempt. A bare number that sits at
// the end of some OTHER file's citation ("text_tower.cu:640") has an identifier character before its
// colon and is not this file's claim; the lane's comments spell the pipeline's filename on every line that
// cites it, which is what makes the attribution sound.
std::vector<std::pair<int, int>> citations_on_line(const std::string& line) {
    std::vector<std::pair<int, int>> found;
    static const std::string kTag = "image_pipeline.cu:";
    bool names_pipeline = false;
    for (std::size_t at = 0; at < line.size(); ++at) {
        if (pipeline_citation_start(line, at)) { names_pipeline = true; break; }
    }
    if (!names_pipeline) { return found; }
    for (std::size_t at = 0; at < line.size(); ++at) {
        if (!pipeline_citation_start(line, at)) { continue; }
        const std::size_t from = at + kTag.size();
        const std::pair<int, int> range = read_range(line, from);
        if (range.first == 0) { continue; }
        found.push_back(range);
        at = from - 1;
    }
    for (std::size_t at = 0; at < line.size(); ++at) {
        if (line[at] != ':') { continue; }
        if (at > 0 && is_citation_ident_char(line[at - 1])) { continue; }
        const std::pair<int, int> range = read_range(line, at + 1);
        if (range.first == 0) { continue; }
        found.push_back(range);
    }
    return found;
}

bool range_declared(const std::vector<CitedPipelineRange>& table, int first, int last) {
    for (const CitedPipelineRange& c : table) {
        if (c.first == first && c.last == last) { return true; }
    }
    return false;
}

// Sweep every .h/.cpp/.cu under the four lane directories for pipeline citations and check each against the
// table. Offenses are collected and reported together, so a reader sees the whole rotted set in one run
// instead of one per rebuild.
static void test_every_pipeline_citation_resolves() {
    const auto pipe = read_lines(cited_source("src/models/qwen_image/image_pipeline.cu"));
    const std::vector<CitedPipelineRange> table(std::begin(kCitedPipelineRanges),
                                                std::end(kCitedPipelineRanges));
    std::vector<std::string> offenses;

    // 1. a declared range that no longer says what its citation claims, and a declared range nothing
    //    cites any more (a comment deleted instead of re-pointed).
    std::vector<std::pair<int, int>> seen;
    const std::vector<std::string> dirs = {
        cited_source("src/models/qwen_image"), cited_source("src/serve"),
        cited_source("tests"), cited_source("tests/models/qwen_image"),
    };
    const std::vector<std::string> suffixes = {".h", ".cpp", ".cu"};
    for (const std::string& dir : dirs) {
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
            const std::vector<std::string> lines = read_lines(entry.path().string());
            const std::string short_name = entry.path().filename().string();
            for (std::size_t i = 0; i < lines.size(); ++i) {
                for (const auto& range : citations_on_line(lines[i])) {
                    seen.push_back(range);
                    if (!range_declared(table, range.first, range.second)) {
                        offenses.push_back(short_name + ":" + std::to_string(i + 1) + " cites the pipeline at " +
                                           std::to_string(range.first) + "-" + std::to_string(range.second) +
                                           ", which the table does not declare (a citation that drifted, or a"
                                           " new one with no claim recorded for it)");
                    }
                }
            }
        }
    }
    for (const CitedPipelineRange& c : table) {
        if (c.first < 1 || c.last < c.first || static_cast<std::size_t>(c.last) > pipe.size()) {
            offenses.push_back("declared range " + std::to_string(c.first) + "-" + std::to_string(c.last) +
                               " falls outside the file, which has " + std::to_string(pipe.size()) + " lines");
            continue;
        }
        if (count_in(pipe, static_cast<std::size_t>(c.first), static_cast<std::size_t>(c.last), c.needle) == 0) {
            offenses.push_back("the cited pipeline range " + std::to_string(c.first) + "-" +
                               std::to_string(c.last) + " does not contain \"" + c.needle +
                               "\": the code moved, or the citation was never about that");
        }
        bool used = false;
        for (const auto& range : seen) {
            if (range.first == c.first && range.second == c.last) { used = true; break; }
        }
        if (!used) {
            offenses.push_back("nothing cites the pipeline at " + std::to_string(c.first) + "-" +
                               std::to_string(c.last) + " any more: the comment that did was deleted rather"
                               " than re-pointed");
        }
    }
    std::string detail;
    for (const std::string& offense : offenses) {
        if (!detail.empty()) { detail += " | "; }
        detail += offense;
    }
    check(offenses.empty(),
          "every image_pipeline.cu citation in the lane resolves, and every cited range still holds the "
          "statement it was cited for",
          detail.empty() ? std::string("all ") + std::to_string(seen.size()) + " citations resolve"
                         : std::to_string(offenses.size()) + " offense(s): " + detail);
}

static void test_resident_ledger_citations_resolve_and_the_constant_is_gone() {
    // The whole-lane sweep runs first: it is the one that tells a reader whether the citations in the four
    // checks below are the only ones that exist.
    test_every_pipeline_citation_resolves();
    // 1. object_device_bytes is where image_block_bytes' comment says it is: the citation that makes the
    //    scale-plane figure authoritative, not a guess the ledger made up.
    const auto util = read_lines(cited_source("src/models/qwen_image/image_device_util.h"));
    check(count_in(util, 425, 429, "object_device_bytes") == 1,
          "object_device_bytes is cited at image_device_util.h:425-429",
          "found " + std::to_string(count_in(util, 425, 429, "object_device_bytes")) +
              " occurrence(s) in the cited range");
    // The gate the same comment cites: a RowScale FP8 object is accepted only as [codes][scales] with
    // scale_bytes == n*2. If that gate moves, the scale-plane term in image_block_bytes loses its
    // warrant and this line says so.
    check(count_in(util, 456, 458, "scale_bytes") >= 1,
          "the fill_uploaded_weight gate at :456-458 still governs the scale plane",
          "no scale_bytes in the cited gate");

    // 2. the eight top-level uploads the ledger's dit_top_level_bytes bills.
    const auto pipe = read_lines(cited_source("src/models/qwen_image/image_pipeline.cu"));
    // The range is the CURRENT tree's: Task 3's fix round 1 grew the VaeGraph reservation handover above these
    // sites and moved them (+59, then +65 in all), fix round 2 grew the file above them once more (the exported
    // peak claim beside predicted_peak_bytes_for, and the reservation's take at the drot site) -- 908-915 was
    // 921-928 there -- and Task 5's handover fix grew the VaeGraph again (it now owns the reservation buffer and
    // retires it with its stage, which is what the certified run measured as the missing plane), and the
    // whole-branch review's Important 2 put the peak's claim in the eight upload_ref calls themselves -- each
    // one now hands (&peak_res, PeakClaimSite::kResidentWeight) and takes an alloc_accounted wrapper line
    // above it -- to make today's range 989-996. A citation that no longer resolves is the guard doing its
    // job, not a citation to keep: it
    // failed on the RED of round 2, and again on the RED of Task 5's fix, which is the point of the guard.
    const int uploads = count_in(pipe, 989, 996, "upload_ref(reader, dit.");
    check(uploads == 8, "the eight resident top-level uploads are cited at image_pipeline.cu:989-996",
          "found " + std::to_string(uploads) + " upload_ref lines in the cited range, want 8");

    // 3. the nine block roles compute_resident_ledger bills a slot from (747-749 in the tree round 1 was
    // written against, 753-755 in round 2's, 765-768 in round 3's, 801-804 today -- the declaration and its
    // four value lines, moved by the same insertions as the uploads above).
    std::string block9;
    for (std::size_t i = 801; i <= 804; ++i) { block9 += pipe[i - 1]; }
    int roles = 0;
    for (const char* role : {".q,", ".k,", ".v,", ".attention_output,", ".mlp_gate,", ".mlp_up,",
                             ".mlp_down,", ".query_norm,", ".key_norm"}) {
        if (block9.find(role) != std::string::npos) { ++roles; }
    }
    check(roles == 9, "the nine block roles are cited at image_pipeline.cu:801-804",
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
    // Item 8: the encode is a sequential window, so its peak joins the admission by max, not by addition.
    test_reference_encode_peak_joins_the_admission_as_a_maximum();
    // The lane's four fp8 problems, gated against the dispatch table that has to name them.
    test_the_lane_fp8_problems_are_registered_in_the_ops_table();
    test_the_cert_device_scopes_print_their_billed_terms();
    test_predicted_peak_is_the_largest_single_allocation();
    // The same safety property at the canvas where the job's widest single allocation is a buffer it UPLOADS
    // rather than a plane it writes (whole-branch review, Important 2).
    test_predicted_peak_covers_the_bytes_the_job_uploads();
    test_peak_reservation_is_claimed_by_the_site_that_wins();
    // Fix round 3: the loop site's refusal is at the site (Open B), and every arm that can win the peak is
    // handed to a site (Open C). The order guard reads image_pipeline.cu, which no host test links.
    test_the_loop_site_refuses_its_own_plane_before_the_first_step();
    test_every_peak_winner_has_a_site();
    test_the_ledger_is_monotone_in_the_work_it_adds();
    // The whole-branch review's Important 1 and 2 over this ledger: the rope tables per pass that exists,
    // the ViT block's roles counted from the two lists that create them, and the gate over the width the
    // txt_in front end reads its norm at.
    test_the_rope_tables_follow_the_passes_that_exist();
    test_the_vit_block_roles_are_the_operands_the_lane_makes();
    test_the_txt_in_width_gate_is_in_the_dims_check();

    // The review's failure case: the same target size with a reference must cost more than without.
    check(need_of(768, 200, 0, 0) < need_of(768, 200, 0, 4096), "a reference raises the need");
    // True CFG sizes every sequence buffer by the longer joint sequence.
    check(need_of(768, 200, 0, 0) < need_of(768, 200, 512, 0), "true CFG raises the need");
    // Whichever pass is longer drives s_max, so the JOINT-shaped terms cannot care which one is the
    // negative: the two rows below share s_max (4096 + target) and share the rope total (both tables are
    // summed, s_pos + s_neg). What they do not share is the negative PASS: d_pe_neg and d_txt_neg are sized
    // by the negative prompt's own length (image_pipeline.cu:1068-1070), so a run whose negative prompt is the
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
    const std::uint64_t seven_sum = need.dit_activations + need.latent_and_velocity + need.resident_weights +
                                    need.vae_peak + need.rope_and_tables + need.vision_peak +
                                    need.reference_encode_peak;
    check(need.total() == seven_sum,
          "total() equals the sum of its seven term fields",
          "total " + std::to_string(need.total()) + ", the seven summed " + std::to_string(seven_sum) +
              ", committed_peak (not an addend) " + std::to_string(need.predicted_peak));
    check(need.vae_peak > 0 && need.dit_activations > 0 && need.resident_weights > 0, "every term is set");
    // The same coverage over a row that exercises all seven: an edit, whose reference encode is the seventh.
    // A term added to the struct and quietly left out of total() fails here and not on the text-to-image
    // row, where it is zero. Since item 8 (certified on the card 2026-12-02, gate E MAX_LICENSED) the
    // invariant is stated per window: the six job terms join the sum, the encode is the max's OTHER window,
    // and the resident inventory joins both -- so the price is at least resident plus the encode (a term
    // dropped from total() cannot hide) and at most the additive sum (the max never over-prices the additive
    // form it replaced).
    const auto seven = need_struct(768, 32U + 1024U, 0, 4096U, 1024U, true);
    const std::uint64_t seven_job_edit = seven.dit_activations + seven.latent_and_velocity + seven.vae_peak +
                                        seven.rope_and_tables + seven.vision_peak;
    const std::uint64_t seven_sum_edit = seven_job_edit + seven.resident_weights +
                                        seven.reference_encode_peak;
    check(seven.total() == seven.resident_weights +
                               (seven.reference_encode_peak > seven_job_edit
                                    ? seven.reference_encode_peak
                                    : seven_job_edit) &&
              seven.total() >= seven.resident_weights + seven.reference_encode_peak &&
              seven.total() <= seven_sum_edit && seven.reference_encode_peak > 0 &&
              seven.vision_peak > 0 && seven.predicted_peak > 0,
          "an edit row: the six job terms join the sum and the encode is the max's other window",
          "total " + std::to_string(seven.total()) + ", the seven summed " +
              std::to_string(seven_sum_edit) + ", resident " + std::to_string(seven.resident_weights) +
              " plus max(job transient " + std::to_string(seven_job_edit) + ", reference_encode " +
              std::to_string(seven.reference_encode_peak) + ") = " +
              std::to_string(seven.resident_weights + (seven.reference_encode_peak > seven_job_edit
                                                           ? seven.reference_encode_peak
                                                           : seven_job_edit)) +
              ", vision " + std::to_string(seven.vision_peak) + ", committed_peak (not an addend) " +
              std::to_string(seven.predicted_peak));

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
        // The vision term is purely additive -- the same request with NO lane, with the two joint-shaped
        // terms shrunk by exactly what declaring the pad rows saved, plus the vision term and the tower's
        // image-row planes (the pad indexes and the three deepstack taps the conditioned entry holds, which
        // a request that declares no vision tokens does not), reproduces total() byte for byte. Nothing else
        // in the ledger moved. What is NOT an addend beside this identity is the reference encode the lane's
        // row hands the encoder: it is the max's OTHER window (item 8, gate E of the cert, MAX_LICENSED on the
        // card 2026-12-02), and on this row the job's window is the wider one, so it adds nothing to the
        // price. The guard below says that out loud: a row where the encode wins the max takes this identity
        // down with it, by name.
        const auto nolid = need_struct(768, kNonPad + kVis, 0, kRef, 0, false);
        const std::uint64_t declared_job = declared.dit_activations + declared.latent_and_velocity +
                                           declared.vae_peak + declared.rope_and_tables +
                                           declared.vision_peak;
        check(declared.reference_encode_peak <= declared_job,
              "this row's job window is the wider one, which is what the identity below assumes",
              "reference_encode " + std::to_string(declared.reference_encode_peak) +
                  " bytes vs the job's transient " + std::to_string(declared_job) + " bytes");
        check(declared.total() ==
                  nolid.total() - (nolid.dit_activations - declared.dit_activations) -
                      (nolid.rope_and_tables - declared.rope_and_tables) + declared.vision_peak +
                      tower_image_rows,
              "the vision term is summed like vae_peak, never maxed (the encode is the max's other window)",
              "the lane's row is " + std::to_string(declared.total()) +
                  ", the sum of the no-lane row with its own terms is " +
                  std::to_string(nolid.total() - (nolid.dit_activations - declared.dit_activations) -
                                 (nolid.rope_and_tables - declared.rope_and_tables) +
                                 declared.vision_peak + tower_image_rows));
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
    // the route: the real serve::snap_to_latent (src/serve/openai_images.cpp, over the grid
    // serve::image_latent_grid_px derives from the family's advertised 16 and the DiT's 2x2 packing) and
    // the real prepare_reference_planes (src/serve/reference_image.cpp) on encoded PNGs. The snap is the
    // EXPORTED function rather than a copy on purpose -- a change to the route's rounding then moves this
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
        // The grid is the FAMILY's: the advertised downscale times the DiT's 2x2 latent packing, which is
        // the product src/serve computes (openai_images.h image_latent_grid_px) and the figure
        // qi::kReferenceSnapGridPx is static_asserted against. Nothing here is a second copy of it.
        const int kGrid = static_cast<int>(srv::image_latent_grid_px(
            family_constants().spatial_downscale));
        check(kGrid == static_cast<int>(qi::kReferenceSnapGridPx),
              "the grid the route snaps the reference on is the grid the ledger bills on");
        const auto patches_of = [](std::uint32_t w, std::uint32_t h) {
            return (std::uint64_t(w) / 16ULL) * (std::uint64_t(h) / 16ULL);
        };
        // The route as src/serve writes it: each side snapped on its own, and the pair refused when
        // either snapped side fell below the grid (reference_image.cpp:346-352).
        const auto route_plane = [kGrid](double ratio) -> std::pair<int, int> {
            const int w = srv::snap_to_latent(std::sqrt(kArea * ratio),
                                              family_constants().spatial_downscale);
            const int h = srv::snap_to_latent(std::sqrt(kArea / ratio),
                                              family_constants().spatial_downscale);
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
                const srv::ReferencePlanes planes =
                    srv::prepare_reference_planes(reference(w, h), family_constants());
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
                (void)srv::prepare_reference_planes(reference(4096, 1), family_constants());
            } catch (const std::invalid_argument& error) {
                refused_by_the_route = std::string(error.what()).find("aspect ratio is too extreme") !=
                                       std::string::npos;
            } catch (const std::exception&) {
            }
            check(refused_by_the_route,
                  "a reference past the route's aspect gate is refused as a client error, not a 500");
        }
        {
            // The ceiling arm of the SAME gate. The shipped family's aspect gate keeps every admitted
            // reference inside the plane the ledger bills, so the over-the-ceiling arm has no reachable
            // input under the shipped constants -- the equality case above is its boundary. The arm is
            // still the code that answers a snap and a ledger that disagree, and a 400 is the answer it
            // owes: the family's own encoder refuses that plane with a runtime_error that is not an
            // ApiException, so the client would get a 500 for a picture it was allowed to name. Feed the
            // route a family whose ceiling sits one patch below the plane it snaps (which is exactly what
            // a family whose constants lag its encoder's charge is), and the certified square must come
            // back refused by the route's own gate, by name and by number, as a client error. Removing
            // the gate here makes this case paint, and the check fails.
            infernix::image::FamilyConstants tight = family_constants();
            tight.maximum_reference_patches = 4096U - 1U; // the square's plane is 64 x 64 patches
            std::string ceiling_error;
            bool served = true;
            try {
                (void)srv::prepare_reference_planes(reference(64, 64), tight);
            } catch (const std::invalid_argument& error) {
                served = false;
                ceiling_error = error.what();
            } catch (const std::exception&) {
                ceiling_error = "not a client error";
            }
            check(!served,
                  "a plane above the family's priced ceiling is refused by the route, not painted");
            check(ceiling_error.find("1024x1024") != std::string::npos &&
                      ceiling_error.find("4096 vision patches") != std::string::npos &&
                      ceiling_error.find("more than the 4095") != std::string::npos,
                  "the refusal names the plane, the charge and the ceiling it is priced up to");
            // And the arm is a strict ceiling: the same square against the family that prices exactly
            // that many patches paints, which is the boundary the shipped equality case rides.
            tight.maximum_reference_patches = 4096U;
            bool boundary_served = true;
            try {
                (void)srv::prepare_reference_planes(reference(64, 64), tight);
            } catch (const std::exception& error) {
                boundary_served = false;
                std::printf("FAIL: the priced-ceiling equality reference refused: %s\n", error.what());
            }
            check(boundary_served, "a reference landing exactly on the priced ceiling is served");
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
                   // The tower's streamed block: the sixteen operands its block loop uploads, at the
                   // shapes the binder binds them (four [hidden, hidden] attention matrices, TWO MLP
                   // matrices, nine [hidden] vectors and one [intermediate] bias), every element 2 bytes.
                   // The counts are not a mirror of the ledger -- test_the_vit_block_roles_are_the_operands
                   // _the_lane_makes reads them out of vision_tower.cu and image_weights.cpp and refuses
                   // both this bound and the ledger's term if a role is added to either side.
                   (4ULL * vh_ * vh_ + 2ULL * vi * vh_ + 9ULL * vh_ + vi) *
                       qi::kImageElementBytes;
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

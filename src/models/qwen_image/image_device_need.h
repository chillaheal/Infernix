#pragma once

// One image job's device-memory need, computed from the buffer inventory the production pipeline
// actually allocates (src/models/qwen_image/image_pipeline.cu) rather than from a scaled measurement.
// The serving layer asks for it before the LLM yields any VRAM, so a job that cannot be served is
// refused with nothing moved. The two properties a scaled area guess cannot have: a reference image
// and true CFG both raise the need, because the pipeline sizes every sequence-shaped buffer by the
// longer of the two joint sequences (image_pipeline.cu:768-769) and carries the reference block ahead
// of the target latent (image_pipeline.cu:678).
//
// The image ledger (image_device_bytes_peak(), image_pipeline.h) is the oracle for this model:
// the qualification test asserts the predicted total is never below the measured peak for the same
// inputs. The resident half of the account is no longer a hand-calibrated constant: the request
// carries a `ResidentLedger` the binder fills from the geometries of the objects IT ACTUALLY BOUND
// (image_weights.h: compute_resident_ledger), so a weight the artifact stores is billed at the bytes
// the device holds it in, and a recipe that moves a width moves the admission with it. What the
// artifact cannot answer for -- the LLM restore during the interlude, the allocator's pool retention
// -- is the ledger's one measured stamp, unmodeled_bytes, documented where it is set.

#include "models/qwen_image/image_job.h"
#include "models/qwen_image/image_weights.h"

// require_patches_within_vision_ledger below refuses by throwing a std::runtime_error, the same
// fail-closed refusal the vision tower and every other image-lane guard raises.
#include <cstdint>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>

namespace infernix::models::qwen_image {

// BF16 is the element type of every image activation, weight upload and intermediate.
inline constexpr std::uint64_t kImageElementBytes = 2;
inline constexpr std::uint64_t kImageMiB          = 1024ULL * 1024ULL;

// How many DiT block slots the shipped route keeps resident at once -- and the ONE number the need
// model, the serving layer and the ledger cert must all agree on. The pipeline's CopyLane double-
// buffers exactly this many slots (a static_assert in image_pipeline.cu pins it to 2), and it is the
// request's OWN default (ImageDeviceNeedRequest::blocks_resident), which is how the serving layer
// agrees with it: the family's need_request (plugins/image/families/qwen_image_2_1.cpp) names every
// other field and leaves this one to the default, so the admitted row and the allocated slots are the
// same symbol by construction rather than by a stamp the serve applies -- no serving site writes the
// field, and a route that ever keeps a different number resident has to change this constant, which
// moves the admission, the cert row and the CopyLane's static_assert together. The cert and the host
// suites do stamp it explicitly, at this same symbol, so a row states the value it prices.
// A single symbol so `resident_weights` can never drift
// from the slots actually allocated, nor from the blocks_resident that calibration (stamped onto the
// VaeTopology by the binding, and multiplied by this constant below) was taken against.
inline constexpr std::uint32_t kImageResidentBlocks = 2;

// The rope width this build's Op rotates: ops::rope_c64 fixes the DiT head at 128 channels -- 64
// interleaved (cos, sin) pairs -- and dit_block.cpp builds every head, q/k and rope view at exactly that
// width (include/infernix/ops/rope_c64.h, src/models/qwen_image/dit_block.cpp). RUNTIME IMPLEMENTATION
// FACT, not an artifact declaration: the artifact's own numbers are the axes, which read_dit_rope_axes
// reads and the emitter sizes every row from. The pipeline's gate (image_pipeline.cu, beside the drot
// upload) refuses an artifact whose axes do not describe the head this kernel can rotate, instead of
// uploading a table the Op would misread, so the width the ledger bills the table at is the SAME constant
// that gate compares against -- one symbol, in the ledger's home, where the arm that prices the upload
// (the rope arm of the peak, and the rope_and_tables term) reads it.
//
// The upload is 2 bytes a FLOAT on the device: drot.alloc(bits.size() * 2) over bits_of(rot), where rot is
// S * this many floats (image_pipeline.cu:905), so the buffer is 2 * this many = 256 bytes a row: two bytes
// per float of row width, not four. bits_of gives exactly one uint16_t per element (image_device_util.h:55-59).
inline constexpr std::uint64_t kRopeC64HeadRowFloats = 128;

// Which site the committed reservation's ONE claim went to, and which arm of the peak's list won the max: the
// same fact seen from the pipeline (the site that was served from the job's own plane) and from the ledger (the
// arm the price came from), so the pair cannot drift. kNone is the unclaimed state: the bytes were taken at the
// job's drot site and no site asked for exactly them, which is the normal shape of a row whose winning arm has
// no buffer to hand them to (ImageDeviceNeed::predicted_peak, and PeakReservation below).
//
// SEVEN HANDABLE SITES, one per arm that names a buffer the job itself owns. The two activation sites are the
// ones the peak has always had: the loop's widest plane and a plane of the decode, both of which the lane
// writes with its own kernels. The three upload sites are the job's WEIGHTS, which are not planes any stage
// writes afterwards but are, on that account, exactly as much a single allocation of the job's scope -- the
// upload itself is the write, through fill_uploaded_weight (image_device_util.h), and the bytes afterwards are
// read by every step and every conv of the draw. So the reservation is handed to the Buf the upload fills
// (image_device_util.h's claim_reservation_into, the one handover the sites call), the bytes are billed once
// by resident_weights, and the pair of facts -- who owns the buffer, who pays for it -- is one derivation:
//   * kResidentWeight: one of the nine resident top-level DiT operands (image_pipeline.cu, the upload_ref
//     group beside the loop), each its own Uploaded, at dit_top_level_max_object_bytes(dims).
//   * kBlockSlot: ONE CopyLane block slot, a single Buf of the whole streamed block plan
//     (CopyLane::start's slot loop), at the ledger's own block_slot_bytes.
//   * kDecodeOperand: one operand the decode graph uploads by name (VaeGraph::d3 / dl), at the widest of the
//     table the artifact's topology declares (ResidentLedger::vae_decoder_max_operand_bytes).
//
// The last two are the binder's OWN weight-object figures, the high-water marks the review's Important 2
// named as missing from this list (DiTWeights::max_object_bytes / max_block_object_bytes, image_weights.h,
// folded by bind_dit's take() over the nine resident top-level roles and over one block's nine roles). What
// each one's bytes ARE, and what the lane does with them, is stated per site because the two differ:
//   * kWeightObject: the widest single weight object the binding ever handed a streaming bound. Where that
//     object is one of the nine resident top-level operands -- the shipped artifact's case, its modulation
//     plane at 134,217,728 bytes -- the allocation is one of the eight uploads beside the loop
//     (image_pipeline.cu, the resident top-level group), and that group's arm is
//     dit_top_level_max_object_bytes, the closed form of the same nine shapes, taken BEFORE this one: take()
//     is a strict max, so the tie goes
//     to the older site and this one names the artifact whose weight objects are wider than its own top-level
//     shapes (an FP8 recipe that stores a block role wider than [4 * hidden, hidden]).
//   * kBlockObject: ONE role of ONE streamed block, the widest single object the copy plan uploads
//     (50,356,224 bytes on the shipped artifact: the [intermediate, hidden] FP8 role, stored and held as
//     [codes][one BF16 scale per row]). No site hands a Buf of that size: the lane lays the nine roles into
//     ONE slot as sub-ranges (image_device_util.h's upload_block_async, plan.offset / plan.dev_bytes), and the
//     allocation that owns those bytes is the slot, handed at kBlockSlot. This arm is therefore PRICED here
//     and OBSERVED at the streaming site (image_pipeline.cu, beside lane.start, where the plan's own
//     dev_bytes are told to the machine), never claimed: a claim would move the reservation into a sub-range
//     nobody owns and leave the slot -- the buffer that really exists -- allocated beside it, unbilled. That
//     is the under-bill class, and the shape that keeps it out is the observation, which makes
//     require_accounted() bound the widest weight object the job writes as it bounds every plane.
// An arm with no site is a buffer the job allocates that no term of total() bills, and the sweep in
// tests/test_image_device_need.cpp (test_every_peak_winner_has_a_site) is the gate that refuses one.
enum class PeakClaimSite : unsigned char {
    kNone          = 0,
    kLoopPlane     = 1,
    kDecodePlane   = 2,
    kResidentWeight = 3,
    kDecodeOperand  = 4,
    kBlockSlot      = 5,
    kWeightObject   = 6,
    kBlockObject    = 7,
};

// The ONE spelling of a site, for the cert's failure lines and for the claim the job publishes
// (image_pipeline.h's PeakClaim::site, filled by last_peak_claim). It lives here because the cert compares the
// published name against the name of the arm the ledger priced, and two ternaries in two files -- which is
// what this was -- drift the first time a site is added: the cert then reports a handover that never happened,
// or fails one that did, and the check stops being evidence. kNone is the empty string, which is what makes an
// unclaimed reservation read as unclaimed rather than as some site's name.
[[nodiscard]] constexpr const char* peak_claim_site_name(PeakClaimSite site) noexcept {
    switch (site) {
        case PeakClaimSite::kLoopPlane:      return "loop";
        case PeakClaimSite::kDecodePlane:    return "decode";
        case PeakClaimSite::kResidentWeight: return "weight";
        case PeakClaimSite::kDecodeOperand:  return "operand";
        case PeakClaimSite::kBlockSlot:      return "slot";
        case PeakClaimSite::kWeightObject:   return "weight_object";
        case PeakClaimSite::kBlockObject:    return "block_object";
        case PeakClaimSite::kNone:           break;
    }
    return "";
}

// One DiT block resident on device: the seven FP8 RowScale roles (four [hidden,hidden] and three
// [intermediate,hidden]) plus the two BF16 head norms. Derived from the bound dims, so a recipe change
// moves it with them.
//
// The authority for what a role costs is object_device_bytes (image_device_util.h:495-500), which is the
// number Buf::alloc is handed for it, and fill_uploaded_weight's gate at :456-458 is what makes the
// figure exact rather than likely: a RowScale FP8 object is accepted only when high_bytes == 0,
// code_bytes == n*k, scale_bytes == n*2 and the scales follow the codes, so the device holds it as
// [codes][one BF16 scale per row] -- n*k + n*2 bytes, and the scale plane is not a rounding error.
//
// The expression used to bill 4*d*d + 3*mlp*d + 2*head_dim*2: codes and norms only. Every one of the six
// FP8 roles (q, k, v, attention_output at [hidden,hidden], mlp_gate, mlp_up at [intermediate,hidden],
// mlp_down at [hidden,intermediate]) then had its scale plane unaccounted -- (4*d + 2*mlp + d) rows, two
// bytes each, ~88 KiB per slot at the shipped shape, per slot. It is billed here because the device
// allocates it, and it is the term the resident block account was under-priced by.
[[nodiscard]] constexpr std::uint64_t image_block_bytes(const DiTDims& dims) noexcept {
    const std::uint64_t d = dims.hidden, mlp = dims.intermediate;
    const std::uint64_t codes  = 4ULL * d * d + 3ULL * mlp * d;
    const std::uint64_t scales = (4ULL * d + 2ULL * mlp + d) * kImageElementBytes; // one per FP8 row
    const std::uint64_t norms  = 2ULL * dims.head_dim * kImageElementBytes;        // q_norm + k_norm
    return codes + scales + norms;
}

// The WIDEST single Buf the job's resident top-level uploads allocate -- the peak's arm for the group that
// `dit_top_level_bytes` bills as a sum (image_weights.h, ResidentLedger). Each of the nine operands the loop
// keeps resident is uploaded as its own Uploaded, whose own Buf makes its own cudaMallocAsync
// (image_device_util.h's upload_streamed, one call per weight; the eight at image_pipeline.cu:1004-1011 and
// txt_in_norm at image_pipeline.cu:846-847), so the lane asks the driver for ONE buffer of this size while it
// brings the loop up. That is the allocation the committed peak exists to clear, and at the 256 floor it was
// the one the peak missed: 134,217,728 bytes (modulation, [4 * hidden, hidden] BF16) against a reservation of
// 37,748,736, on a route whose admission had already been booked.
//
// It is a closed form over the dims, in the same relationship to the binder's account as
// image_block_bytes above: bind_dit resolves every one of these nine references at the shape the dims derive
// (image_weights.cpp, the take() calls at "dit/img_in" ... "dit/time_embed/linear_2") and refuses the
// artifact the moment a stored object's shape differs from the derived one, so no shipped container can be
// bound with a top-level operand this list does not describe. The same take() stamps the streaming bound the
// ledger cross-checks, and tests/models/qwen_image/test_image_resident_ledger.cpp checks this figure against
// the bound objects' geometries on the real artifact -- the gate that keeps it a derivation and not a guess.
//
// A RowScale FP8 role lands as [codes][one BF16 scale per row], so its device bytes are rows * cols +
// rows * 2, not its stored size and not its element count: the same expression object_device_bytes gives
// (image_device_util.h:495-500) and the same one the fixture restates independently
// (tests/models/qwen_image/vae_topology_fixture.h, expected_dit_max_top_level_object_bytes).
[[nodiscard]] constexpr std::uint64_t dit_top_level_max_object_bytes(const DiTDims& dims) noexcept {
    const std::uint64_t d    = dims.hidden;
    const std::uint64_t cin  = dims.image_in;
    const std::uint64_t cout = dims.image_out;
    const std::uint64_t ctx  = dims.context_in;
    const auto fp8 = [](std::uint64_t rows, std::uint64_t cols) {
        return rows * cols + rows * 2ULL; // [codes][one BF16 scale per row]
    };
    std::uint64_t widest = 0;
    for (const std::uint64_t one : {d * cin * 2ULL,                    // img_in        bf16 [hidden, image_in]
                                    fp8(d, ctx),                       // txt_in_in     fp8  [hidden, context_in]
                                    fp8(d, d),                         // txt_in_out    fp8  [hidden, hidden]
                                    d * kTimeEmbedInputDim * 2ULL,     // time_linear_1 bf16 [hidden, 256]
                                    d * d * 2ULL,                      // time_linear_2 bf16 [hidden, hidden]
                                    4ULL * d * d * 2ULL,               // modulation    bf16 [4*hidden, hidden]
                                    d * d * 2ULL,                      // norm_out      bf16 [hidden, hidden]
                                    cout * d * 2ULL,                   // proj_out      bf16 [image_out, hidden]
                                    ctx * 2ULL}) {                     // txt_in_norm   bf16 [context_in]
        if (one > widest) { widest = one; }
    }
    return widest;
}

// The ENCODER chain the #75 reference route runs is the one geometry this ledger prices that the artifact
// does not declare. The channel widths below (96/192/384/768, the mid block's 768, the 128-wide
// conv_out/quant_conv) are RETAINED COMPILED LITERALS, not artifact-owned, and they are stated here with
// the same disclosure the binding's own copy carries: vae_encoder_operands (image_weights.cpp:678-680)
// sits under that file's "RETAINED COMPILED LITERAL" marker at :657, which says plainly that the published
// VaeTopology describes the DECODER -- the one geometry the CUDA decode graph and the ledger share -- and
// that the encoder's geometry is not a claim the checkpoint's document answers for. What Task 1 changed is
// the number of copies of the list (the binder binds it, compute_resident_ledger bills its bytes, and
// image_pipeline.cu:1682 runs kCin/kCout over it); nothing in it became artifact-owned, and the reference
// encode chain the serve runs and the admission that pays for it are one table, not two guesses. Retiring
// these literals means publishing the encoder as a second artifact-owned topology the binder reads and
// verifies the way vae_decoder_operands does -- a task of its own, not a comment's job.
//
// The one figure in the term below that IS the artifact's is the side the reference's plane is priced at:
// VaeTopology::spatial_downscale, the pixels per latent row, turns the request's reference_patches into the
// pixels the encoder convolves.
inline constexpr std::uint32_t kVaeEncoderDownIn[5]   = {96, 96, 192, 384, 768};
inline constexpr std::uint32_t kVaeEncoderDownOut[5]  = {96, 192, 384, 768, 768};
inline constexpr int           kVaeEncoderDownsamples = 4;    // four stride-2 downsamplers, b4 has none
inline constexpr std::uint32_t kVaeEncoderMidChannels = 768;  // mid_block: two resnets + one attention
inline constexpr std::uint32_t kVaeEncoderQuantRows   = 128;  // [mean | logvar]: twice the plane sampled
                                                                // (kEncoderLatentRows, image_pipeline.cu:1629)

// The window one ResidualDownBlock occupies at its own area -- the three instants the block reaches its
// widest, each the sum of the buffers that are LIVE at that instant (VaeGraph::dresnet :237-280, its norm
// through drms :271-283; drms allocates pm (:273) and po (:275) together, retires pm at :278 and allocates
// chan (:279), so two of its three planes stand with the input, never three).
//   (1) resnets.0's norm1 (:307), with the shortcut already built: the block input -- which IS this
//       resnet's own x_dev, the caller's block_in at :1372 and the dresnet argument at :1373 naming ONE
//       device pointer -- at ci, drms' pm + po at ci each, and short_dev (:252, live to the retire at
//       :277) at co: 3*ci + co planes. When ci == co the shortcut is never built (has_sc is `ci != co` at
//       :1373) and the instant is co planes narrower, so this arm is an upper bound there.
//   (2) a resnet's norm2 (:315), over its conv1 output: the caller's block_in at ci (live to :1598, the
//       avg_shortcut reads it at :1386), the resnet's own input at its Cin (resnets.0 shares the block_in
//       plane; resnets.1 at :1374 holds its own co-wide r beside it, retired inside dresnet at :278),
//       conv1's t1 (:310) at Cout and drms' pm + po at Cout: Cin + 4*Cout, which is ci + 4*co on both
//       resnets of the level. tfin (:319) is allocated only AFTER norm2 returns and n2 retires at :325, so
//       at most one of that pair stands with the transposes: four planes at Cout, not five.
//   (3) the resample tail (has_resample, :1375-1394), the only instant with two widths up at once: r at co
//       (retired at :1383, after the stride-2 conv at :1379-1381 is enqueued) and the block_in at ci, both
//       at the FULL level area, plus cs (:1589), av (:1596) and x2 (:1600) at the quartered area (:1588
//       halves the side). Those three are never up with r, so the instant is ci + co + 0.25*co and this
//       arm is 0.5*co planes over it -- kept over, because it is the arm that prices the tail on a
//       narrower resnet. With no downsampler (b4, whose add at :1400-1402 holds r at co, block_in at ci
//       and x2 at co = ci + 2*co) the add sits under arm (2) and needs no arm of its own.
//
// A RESERVATION, NOT A MEASUREMENT: every arm is an upper bound on the instant it names, and the checked
// direction is never under the site. The function is public and used by image_device_need() below for
// exactly one reason -- so tests/test_image_device_need.cpp can price this FORM against the kernel's
// instants, summed there from the same named buffers, at every (ci, co) pair the encoder table has and at
// pairs it does not. That cross-check is what the retired `3*ci + 2*co` window lacked: it mirrored no
// instant, it never won the max on this table, and nothing in the tree compared the pair, so a drift in
// the arm that did win the max would have been invisible.
[[nodiscard]] constexpr std::uint64_t vae_encoder_level_window_bytes(std::uint32_t ci_in,
                                                                     std::uint32_t co_in,
                                                                     std::uint64_t level_area,
                                                                     bool has_resample) noexcept {
    const std::uint64_t ci = ci_in, co = co_in;
    const std::uint64_t norm1_sc = (3ULL * ci + co) * level_area * kImageElementBytes;
    const std::uint64_t norm2    = (ci + 4ULL * co) * level_area * kImageElementBytes;
    std::uint64_t window = norm1_sc > norm2 ? norm1_sc : norm2;
    if (has_resample) {
        const std::uint64_t resample = (ci + co) * level_area * kImageElementBytes +
                                       3ULL * co * (level_area / 4ULL) * kImageElementBytes;
        if (resample > window) { window = resample; }
    }
    return window;
}

// The decoder chain this ledger prices is NOT a table kept here: its channels, its latent width, its
// final conv_out width and its resident calibration are the artifact's own declaration, read by
// read_vae_topology into the VaeTopology (models/qwen_image/artifact_constants.h) that the family's
// binding stamps and verifies against every bound weight, and handed in on the request below. The CUDA
// decode graph reads the SAME object off the bound VaeWeights (image_pipeline.cu), so the bytes the
// graph allocates and the bytes the ledger reserves can no longer be two different guesses -- and an
// artifact that declares a decoder this build does not run is refused by the binding instead of being
// priced against another family's geometry. The one code-owned field the terms below multiply by,
// VaeStage::planes (how many full [C,H,W] planes the route holds live at a stage), is documented where
// it is set: it is a measurement of image_pipeline.cu's att()/dup_up()/dresnet(), not a claim of the
// checkpoint's.

// The bound ViT's shape, as far as the ledger needs it: enough to derive the streamed block's roles
// and the eleven live planes of vision_tower.cu rather than hardcode a number. All zero (or hidden
// zero) means no vision lane -- the certified text-to-image route -- and the vision term is then
// exactly zero, byte for byte.
struct VisionLaneDims {
    std::uint32_t hidden      = 0; // ViT hidden width (1152 in the shipped config)
    std::uint32_t intermediate = 0; // the ViT MLP's inner width
    std::uint32_t head_dim    = 0;
    std::uint32_t patch       = 0; // patch size in pixels (16)
    std::uint32_t temporal    = 0; // frames per patch (2)
    std::uint32_t merge       = 0; // spatial_merge_size (2): merge*merge patches make one merged row
    std::uint32_t out_hidden  = 0; // the merger's output width == the text tower's hidden
};

// The worst legal reference plane the ViT can ever be fed -- DERIVED here rather than asserted, because
// it is the number the ledger below BILLS the lane at (image_device_need() multiplies vision_peak by it)
// and the number require_patches_within_vision_ledger enforces, so the two must stay one constant.
//
// How the route makes the plane (prepare_reference_planes, src/serve/reference_image.cpp:320-352): from
// the decoded reference's size (W, H) it computes the two exact targets
//     exact_w = sqrt(kReferenceTargetArea * W / H)   and   exact_h = sqrt(kReferenceTargetArea * H / W)
// whose product is exactly kReferenceTargetArea (1024*1024, reference_image.cpp:21), and rounds EACH
// SIDE INDEPENDENTLY to a multiple of 32 with serve::snap_to_latent (src/serve/openai_images.cpp --
// Python round()'s half-to-even at the 32-grid). The grid is the selected family's: the snap takes the
// family's spatial_downscale and multiplies it by the DiT's 2x2 latent packing (serve::
// image_latent_grid_px), and for this family -- the one whose ViT this header prices -- that is 16 * 2
// = 32, the grid kReferenceSnapGridPx below restates. It then refuses anything whose snapped side fell
// below the grid (reference_image.cpp), and run_vision_tower is handed the plane as a
// {1, target_h/16, target_w/16} patch grid (patch 16 x spatial_merge 2, src/serve/reference_image.h:56-63).
// Two consequences, and the second is why this is arithmetic rather than a square:
//   * the snap moves a side by at most half the grid (16 px) and it can round BOTH sides UP, so a
//     non-square reference lands ABOVE the target area: a 4:3 reference is 1184x896 = 4144 patches, more
//     than the square case's 4096. That is what the 64x64 claim this header used to carry got wrong, and
//     a guard sitting behind that claim turned an ordinary photograph edit into a refusal;
//   * the widest aspect the route still admits is the one whose SHORT side just clears the gate: its
//     exact short side must be above 16 (at exactly 16 the half-grid tie rounds to the even 0, which the
//     route refuses), so its exact long side is kReferenceTargetArea/16 = 65536 and that snaps to 65536
//     itself -- 65536x32, at the 16-wide patch 4096x2 = 8192 patches, exactly TWICE the square reference.
//     The lane has to be billed for that plane, not for the square one.
//
// The loop below states that arithmetic instead of handing over its answer, and in integers only (no
// floating point, so no rounding mode can move it): for every snapped side the route's own gate admits
// as the SHORT side it takes the longest snapped long side whose (side - half-grid slack) still leaves
// the exact partner inside the target area, and keeps the most patches. Every plane the route can
// produce meets that condition -- each snapped side is within slack of its exact value and the exact
// values multiply to the area -- so what is scanned is a SUPERSET: it can over-bill, never under-bill.
// tests/test_image_device_need.cpp enumerates the REAL route (the exported serve::snap_to_latent, and
// the real prepare_reference_planes on encoded references) to prove the constant is reached and never
// exceeded, so it is not a padded guess and a change to the route's snapping is caught there.
//
// The three route constants below are restated here because src/serve owns them and src/models may not
// depend on src/serve; that host suite is the tie back to the route, and the serve boundary refuses a
// plane this header did not bill (reference_image.cpp), so a drift answers the client 400 instead of 500.
inline constexpr std::uint64_t kReferenceTargetAreaPx = 1024ULL * 1024ULL; // reference_image.cpp:21
inline constexpr std::uint64_t kReferenceSnapGridPx   = 32ULL;  // the family's grid (16 x 2)
inline constexpr std::uint64_t kVisionPatchSidePx     = 16ULL;             // the ViT's patch side

[[nodiscard]] inline consteval std::uint64_t worst_reference_plane_patches(
    std::uint64_t target_area_px, std::uint64_t snap_grid_px, std::uint64_t patch_side_px) noexcept {
    const std::uint64_t slack = snap_grid_px / 2ULL; // the snap moves a side by at most half a grid
    std::uint64_t worst = 0ULL;
    // The route refuses a snapped side below the grid, so that is the shortest side to try; past the
    // square the two roles have merely swapped, so no bound beyond the area itself is needed.
    for (std::uint64_t short_px = snap_grid_px; short_px <= target_area_px; short_px += snap_grid_px) {
        const std::uint64_t short_exact = short_px - slack; // what its exact side cannot fall below
        if (short_exact == 0ULL) { continue; }
        // The exact long side is at most area / short_exact, and a snapped side may sit slack above its
        // exact value: the longest legal snapped long side is the last multiple of the grid whose own
        // exact floor still fits.
        const std::uint64_t long_exact = target_area_px / short_exact;
        const std::uint64_t long_px    = ((long_exact + slack) / snap_grid_px) * snap_grid_px;
        if (long_px < snap_grid_px) { break; } // no partner left on this side of the square
        const std::uint64_t patches = (long_px / patch_side_px) * (short_px / patch_side_px);
        if (patches > worst) { worst = patches; }
    }
    return worst;
}

inline constexpr std::uint64_t kVisionWorstReferencePatches =
    worst_reference_plane_patches(kReferenceTargetAreaPx, kReferenceSnapGridPx, kVisionPatchSidePx);

// The same promise the way the boundary that produces the plane reads it, in pixels: src/serve has no
// business knowing the ViT's patch size, and a snapped side is always a multiple of the grid, so the
// division back to patches is exact.
inline constexpr std::uint64_t kVisionWorstReferencePlanePixels =
    kVisionWorstReferencePatches * kVisionPatchSidePx * kVisionPatchSidePx;

// The one thing about this derivation that is not a restatement of its own answer: the snap's slack
// really does lift the worst plane above the square reference, which is the whole of the C1 finding.
// (What it is NOT allowed to do is freeze the number -- tests/test_image_device_need.cpp is what proves
// the derived maximum is reached, and a route change must be re-derived from the route, not tuned here.)
static_assert(kVisionWorstReferencePatches >
                  kReferenceTargetAreaPx / kVisionPatchSidePx / kVisionPatchSidePx,
              "the worst legal reference plane must sit ABOVE the square reference's patch count: the "
              "32-grid snap rounds each side independently and can round both up, so a non-square "
              "reference lands outside kReferenceTargetArea. If this fires, the derivation stopped "
              "modelling the snap.");

// That number is not an estimate the caller may exceed: it is the CEILING over the charge. The ledger
// below bills need.vision_peak for the plane the request DECLARES (ImageDeviceNeedRequest::
// reference_patches -- the widest of the references prepare_reference_planes produced), and the serving
// layer yields on the total it bills.
//
// WHAT THE GUARD ENFORCES, stated at the strength the code delivers, because the paragraph that stood
// here claimed more than the code does. require_patches_within_vision_ledger compares the count
// run_vision_tower is handed against THIS compile-time ceiling and nothing else:
//
//   * it is a ceiling, not an equality. The billed plane (req.reference_patches) lives in the admission
//     request; run_vision_tower's arguments (reader, weights, patches, grid) carry no copy of it, so
//     nothing at the tower entry compares the two. A caller that admitted a 1024-patch plane and handed
//     the tower a 4096-patch one is refused by this guard if -- and only if -- 4096 exceeds the ceiling;
//     inside the ceiling it runs over a plane the admission never priced. The joint ceiling admits
//     20480 merged rows, i.e. 81920 patches = ~3.0 GiB of live activations against the ~325 MiB the
//     ceiling itself bills, and only the last 73728 of those patches are refused here.
//   * on the served route the two numbers have one source, which is what makes the gap unmeasured rather
//     than open: the family derives reference_patches from the same referenced_planes() it renders the
//     job from (plugins/image/families/qwen_image_2_1.cpp, need_request beside referenced_planes), and the
//     pipeline sizes each plane from the ref_grids the same prepare produced. No client input reaches the
//     gap; a serve that sprouted a second, unpriced path to the tower would.
//   * the blindness this branch closed is intact and is the guard's own: before it,
//     vision_tower.cu sized every live plane from the CALLER's count and refused only int overflow, so
//     the route's worst plane was neither bounded nor priced anywhere.
//
// Making the advertised equality real needs the billed plane at the tower entry: a parameter on
// run_vision_tower threaded from the admission by its only production caller (the family's tower entry
// in plugins/image/families), which is a signature change across the plugin lane, not a check this header
// can make on its own. It is recorded here as the open half of the property.
//
// The guard therefore lives beside the charge it protects, so the two cannot drift apart, and
// run_vision_tower calls it on the count its caller hands it BEFORE a single plane is sized
// (src/models/qwen_image/vision_tower.cu). It is a host function on purpose: the boundary is arithmetic,
// so the suite that owns the charge (tests/test_image_device_need.cpp) can pin both ends of it -- the
// derived worst plane admitted, one patch above it refused -- without CUDA in the way, which the production route itself cannot offer a host
// test (the CUDA target is deliberately kept out of host tests, see src/models/qwen_image/sources.cmake).
inline void require_patches_within_vision_ledger(std::uint64_t patches_count) {
    if (patches_count > kVisionWorstReferencePatches) {
        // The message is the derivation, not just the number: whoever hits it must be able to tell a
        // pathological reference (the client's, refused at the serve boundary with a 400 long before
        // here) from a ledger whose snap stopped matching the route's (the tree's, and the reason the
        // square 64x64 this guard used to quote was wrong).
        throw std::runtime_error(
            "vision tower: " + std::to_string(patches_count) + " patches is more than the " +
            std::to_string(kVisionWorstReferencePatches) + " the worst legal reference plane produces -- "
            "the " +
            std::to_string(kReferenceTargetAreaPx) + "-pixel reference target of "
            "src/serve/reference_image.cpp, each side snapped to the " +
            std::to_string(kReferenceSnapGridPx) + "-grid (which rounds UP, and can round both sides up) "
            "at the " +
            std::to_string(kVisionPatchSidePx) + "-wide ViT patch, at the widest aspect the route's own "
            "below-" + std::to_string(kReferenceSnapGridPx) + "-pixel gate still admits (that plane is " +
            std::to_string(kVisionWorstReferencePlanePixels) + " pixels); and that is the number the VRAM "
            "ledger bills the ViT at, so a larger plane would hold live device bytes no admission "
            "decision priced and the route refuses it rather than run the tower under-priced");
    }
}

// The resident half of the account is `ResidentLedger resident` below: every byte the artifact's
// binding put on the device and left there, counted per bound object by the binder itself
// (compute_resident_ledger, models/qwen_image/image_weights.h, where the type is defined -- the binder
// owns an inventory of what it bound, and this header is what spends it). A ledger that is all zero is
// an inventory nobody took, and serve admission refuses it: pricing a job with a zero resident term
// reserves nothing for weights that then occupy the device.
struct ImageDeviceNeedRequest {
    ImageGeometry geometry;             // the target image's snapped geometry
    DiTDims       dims;                 // the bound DiT's dimensions
    std::uint32_t text_tokens     = 0;  // kept prompt rows, the <|image_pad|> rows included
    std::uint32_t negative_tokens = 0;  // negative-prompt rows (0 without true CFG), same form
    std::uint32_t ref_tokens      = 0;  // reference-image latent tokens ahead of the target
    std::uint32_t blocks_resident = kImageResidentBlocks; // the shipped route's resident slots (2)
    // The edit route only. Each vision token is one <|image_pad|> row INSIDE text_tokens and expands
    // to four joint rows, which ref_tokens already counts (ref_tokens == 4 * vision_tokens). The joint
    // sequence is therefore non-pad text + ref + target: passing the VLM length together with
    // ref_tokens would count those rows twice (for a portrait reference, ~1014 rows too many).
    std::uint32_t   vision_tokens = 0;
    VisionLaneDims  vision;             // zero == no vision lane, and the vision term is then zero
    // The edit route only, and the pair that says what the ViT lane is CHARGED for. The tower runs the
    // references one at a time into the same live set (src/models/qwen_image/vision_tower.cu sizes every
    // plane from the caller's count), so the lane costs the WIDEST of the planes this job will hand it --
    // not the widest the snap could ever produce, which is what the lane used to bill and what made an
    // ordinary photographic edit pay ~160 MiB for bytes no allocation ever occupied. `reference_patches`
    // is that widest plane in patches ((width/16) * (height/16), which is also the reference's own latent
    // token count -- src/serve/image_generation_service.cpp prices ref_tokens the same way), and
    // `reference_lanes` is how many references the tower will run. Both are filled from the SAME
    // prepare_reference_planes answer the job encodes, so the price and the work cannot disagree.
    // require_patches_within_vision_ledger stays the ceiling over both: any plane above
    // kVisionWorstReferencePatches is refused, admitted plane or not.
    std::uint32_t   reference_lanes   = 0;
    std::uint32_t   reference_patches = 0;
    // The decoder geometry the job's OWN artifact declared, read by read_vae_topology and verified against
    // every bound decoder weight by check_vae_topology (image_weights.cpp) -- the same object the CUDA
    // graph decodes from, which is why the ledger has no decoder constants of its own any more. A
    // reference, so the caller cannot hand in a copy that drifted from the bound one, and it has no
    // default: every construction site must say which artifact's topology it is pricing, and a job whose
    // binding never ran cannot be admitted at all.
    const VaeTopology& vae;
    // The resident inventory the SAME artifact's binding reported (ResidentLedger above): the bytes the
    // lane keeps on the device for the whole job, per bound object. A reference with no default, on the
    // precedent of `vae` directly above and for the same reason: the caller cannot hand in a copy that
    // drifted from the binding's answer, and every construction site is forced by the compiler to say
    // which artifact's inventory it prices. That compile-time force is the point. Taken by value with a
    // default, a site that forgot to thread the ledger built, and the omission surfaced as an all-zero
    // resident term -- a refusal only at runtime (image_need_bytes rejects total() == 0 with 500
    // image_need_unpriceable, a host golden moves) after the admission had already been asked. It is the
    // caller's object for as long as the request: serve reads it once beside the topology and carries that
    // one reading down the canvas walk (src/serve/image_generation_service.cpp), and every host suite binds
    // a named lvalue, so no request in the tree refers to a ledger that died with the expression that made
    // it. Together with `vae` these are the artifact's two answers an admission may reserve against; a job
    // whose binding never ran has neither, and cannot build one.
    const ResidentLedger& resident;
};

struct ImageDeviceNeed {
    std::uint64_t dit_activations     = 0; // block workspace + joint/ping-pong/norm buffers at s_max
    std::uint64_t latent_and_velocity = 0; // [ref+target] latent, its hidden, the text stages
    std::uint64_t resident_weights    = 0; // the topology's resident calibration + the resident block(s)
    std::uint64_t vae_peak            = 0; // the widest simultaneous set of decode planes
    std::uint64_t rope_and_tables     = 0; // both rope tables and the shared constants
    std::uint64_t vision_peak         = 0; // the ViT lane: one streamed block + its live set
    std::uint64_t reference_encode_peak = 0; // #75: the reference VAE encode's own live set

    // ---- REPORTED FIGURES, not addends: total() above prices the resident inventory plus the wider of the
    // job's terms and the encode's window, and only those ----
    //
    // What follows is broken out of the terms above for one reason: a device scope that has no peak
    // reservation of its own can only be checked against the term that bills it, and a reader needs the
    // figure to read. Neither field joins total(), and the invariants in tests/test_image_device_need.cpp --
    // total() on a row with no reference, and both arms of the encode's max -- are what refuse it.
    //
    // The prompt text tower's share of latent_and_velocity, exactly as the block that prices the tower's
    // nineteen buffers assembles it (see text_tower_activations below, beside tower_forward's sites at
    // text_tower.cu:196-242). run_conditioned_text_tower is its OWN device scope -- the serving layer runs
    // it in the interlude, at src/serve/image_text_tower.cpp:189, before run_image_job, and tower_forward
    // allocates and frees every plane inside its own call -- so the cert that measures it
    // (tests/models/qwen_image/test_image_need_ledger_real.cu, the device scopes beside the rows) has no
    // reservation to compare its high-water with and nothing else honest to compare it to. Billing it here
    // as well as inside latent_and_velocity would charge every row the tower's planes twice.
    std::uint64_t text_tower_activations = 0;
    // The job's LARGEST SINGLE ALLOCATION: the biggest count of bytes any one `Buf::alloc` is handed in the
    // job's OWN device scope (image_device_util.h:256) -- of the buffers its stages WRITE and of the weight
    // objects it UPLOADS alike -- derived below from the same arms the seven terms above price, and every arm
    // is an upper bound on the site it names. The arms come in two kinds, and the sentence has to say so: a
    // claimed arm IS the byte count its site hands Buf::alloc (a plane, a resident operand, a whole slot, one
    // operand of the decode graph), and an observed arm is the byte count the site WRITES into a buffer whose
    // allocation is billed by one of the claimed arms -- the two weight-object arms, whose stored figures land
    // as ranges of the slot the CopyLane allocates (image_device_util.h's upload_block_async). "The job's
    // largest single allocation" is therefore the ceiling the reservation has to clear, and the handover that
    // makes it the job's own buffer is a claim for the first kind and an observation for the second. Both are
    // stated per site at PeakClaimSite, and both are gated in tests/test_image_device_need.cpp.
    //
    // It is NOT summed by total(), and it must not be. The pipeline takes these bytes at the top of the job
    // (image_pipeline.cu, at the drot site, at the number the serving layer admitted) and then HANDS THE
    // BUFFER TO THE STAGE THAT WRITES IT: VaeGraph::offer_peak_reservation gives it to the decode, whose
    // widest single plane is exactly this size (the {288-channel} up stage's xup at image_pipeline.cu:399,
    // its sc at image_pipeline.cu:403 and its tfin at image_pipeline.cu:407, one allocated at a time beside
    // it). Those bytes are therefore one of
    // the planes vae_peak already bills for that stage -- billed once, in the term that prices the plane --
    // and adding the field to total() charged the row a fourth decode plane where the route allocates three.
    // That double charge is what the review of this term's first round found: on the certified 768 row it
    // moved the total from 5202075008 to 5541813632 and asked the LLM to yield 324 MiB more for a buffer
    // nothing read, and at 2048 it asked for 2304 MiB more. tests/test_image_device_need.cpp pins both
    // halves: the peak equals the winning stage's single plane, and vae_peak equals exactly three of them.
    //
    // What the term is FOR survives intact: the deployed 2048x2048/40-step draw died 1043 s in on exactly
    // this allocation -- "cudaMallocAsync (image buffer): out of memory (request 2304 MiB, image ledger live
    // 9199 MiB, peak 10351 MiB, driver free 878 of 32579 MiB)", and 2304 MiB is this field's own figure at
    // that canvas (288 channels x 2048 x 2048 x BF16) -- because the ceiling the admission reserved paid for
    // the job's steady state and nobody had booked the peak it would ask for last. Taking it at the drot site
    // makes the ceiling the test the whole job has to survive, so a job that cannot pay for its own peak
    // fails at its first allocation, inside the first second, and the serving layer refuses the same shape at
    // interlude entry before its first DiT step, on the one comparator that prices `need` -- which includes
    // the decode planes this reservation is, through vae_peak.
    //
    // THE SCOPE RULE, so the arms stay honest: an arm enters this max only if some stage of THIS job writes
    // the buffer it names. The ViT's planes, the PROMPT TEXT TOWER's and the reference VAE encode's are
    // deliberately absent -- the tower runs in the interlude before the loop (src/serve/image_text_tower.cpp
    // :152, :189; text_tower.cu's tower_forward frees its planes inside its own call), the ViT runs there too,
    // and the encoder is its own call (encode_reference_image), each inside its own device scope, and a
    // reservation nobody hands over is a dead hoard, not a promise. Their bytes are their own terms'
    // (vision_peak, latent_and_velocity's text_tower_activations, reference_encode_peak). Of those three,
    // vision_peak joins the job's sum (the tower's lane is live with the loop's), the tower's share is inside
    // latent_and_velocity, and the encode is the OTHER window of the max total() takes -- see total().
    //
    // WHERE THE BYTES GO. The max has two handable arms, and the pipeline hands the buffer to the one that won:
    // a plane of the DECODE (VaeGraph::alloc -- xup, sc, tfin of the winning stage at :384, :388, :392), and the
    // DiT LOOP's widest plane, one of the three sMlp buffers the per-block scratch allocates (b_proj, b_gate and
    // b_hidden at image_pipeline.cu:1032-1036), which wins on a small canvas with a long joint sequence: the loop
    // arm beats the widest decode plane above s_max = H*W / 42.667 rows (1,536 at the 256 floor, 6,144 at 512,
    // 13,824 at 768, 98,304 at 2048). Fix round 2 added that second site, and the reason is the arithmetic this
    // field used to disclose as a residual: on those rows the loop allocated three planes of that size, the
    // dit_activations arm billed three, and the reservation was a FOURTH buffer of the same size that no term
    // read -- allocated twice, billed once, an UNDER-bill of exactly the arm (208,404,480 bytes = 198.75 MiB at
    // the 256 floor with the 8,480-row joint sequence tests/test_image_device_need.cpp pins; 174,981,120 bytes =
    // 166.88 MiB at 512 with a 1024^2 reference and a 2,000-row prompt), absorbed by the serving layer's 512 MiB
    // interlude margin only while the arm stays under it (s_max <= 21,845 rows at the 256 floor) and reachable
    // above that. ONE claim makes the loop site and the decode site mutually exclusive, and the guard
    // (PeakReservation::require_accounted) accounts for the site that won, claimed or not.
    //
    // The arms with no site are the ones the pipeline has no buffer of that shape to hand: the time-embedder
    // front end, the layout arrays (s_max*4), the sD planes (s_max*hidden*2), the velocity output
    // (s_max*image_in*2) and the rope table (s_max*512). None of them can win on the shipped family, because at
    // the same s_max each is a fixed fraction of the loop's plane: the sD plane is a third of it (4096/12288),
    // the rope table a forty-eighth, the velocity output a hundred ninety-second, a layout array a six thousand
    // a hundred forty-fourth, and the time-embedder arms are constants (d_mod at 4*D*2*2 = 64 KiB, d_tproj at
    // 2*kTimeEmbedInputDim*2 = 1 KiB). They are priced as upper bounds exactly as every arm is; the field below
    // says which arm the bytes were for, and kNone is a row the pipeline leaves the reservation unclaimed on.
    std::uint64_t predicted_peak = 0;
    // The arm that won it, read with the handover: kLoopPlane means the job's widest buffer is the per-block
    // sMlp plane the reservation is handed to at image_pipeline.cu:1032-1036, kDecodePlane a plane of the decode,
    // kNone a row whose winner has no handover (the paragraph above). Every certified row is kDecodePlane, and
    // tests/test_image_device_need.cpp pins the pair (peak == the loop's plane, site == kLoopPlane) on the
    // floor-canvas row with the long joint sequence.
    PeakClaimSite predicted_peak_site = PeakClaimSite::kNone;

    // THE ADMISSION'S PRICE, and the shape of the request it prices. A request runs TWO windows: the
    // reference VAE encode, and the job. Six of the terms are simultaneous allocations inside the job's own
    // device scope and sum; the reference encode is a device scope of its own that runs first
    // (encode_reference_image, before the ViT, the conditioned tower and the loop at
    // plugins/image/families/qwen_image_2_1.cpp:596, before :604) and frees every allocation before it
    // returns, success or throw alike (include/infernix/image/job_helpers.h:55-56), so it COMPETES with the
    // job's transient terms instead of standing beside them. resident_weights joins both: the weights are
    // bound before the encode runs, and the encoder bytes the encode lazily uploads are the ledger's
    // vae_encoder_bytes, which the resident term bills exactly once.
    //
    // Licensed by the card, not by the ordering: gate E of the cert
    // (tests/models/qwen_image/test_image_need_ledger_real.cu:1207-1230) measures the maximum simultaneous
    // live footprint across the whole encode-to-job transition and asserts it under
    // max(P_encode, P_job) with the resident bytes counted once. The sanctioned window of 2026-12-02 printed
    // MAX_LICENSED on all five edit configs (.agent/_cardwindow_cert.log: the certified 1024^2 reference with
    // and without CFG, a 768^2 reference, the t2i inertness, and the encode run twice cold and warm), on the
    // row this header prices: encode 960, job 3634, transition 3634 MiB, bound 3783 MiB. The additive form
    // this replaces booked that row at 7239 MiB (docs/research/2026-11-29-image-lane-open-defects.md item 8),
    // and tests/test_image_device_need.cpp pins both arms of the max beside that row.
    //
    // The committed reservation is not an addend -- it is one of the planes vae_peak bills for the decode
    // stage that writes it (see the field), so summing it here would bill the same bytes twice.
    [[nodiscard]] std::uint64_t total() const noexcept {
        const std::uint64_t job =
            dit_activations + latent_and_velocity + vae_peak + rope_and_tables + vision_peak;
        return resident_weights + (reference_encode_peak > job ? reference_encode_peak : job);
    }
};

// The need, term by term as the pipeline allocates. Every sequence-shaped buffer follows
// `s_max = max(non_pad_text + ref + target, negative_non_pad_text + ref + target)`, exactly the
// `s_max` the job guards with, so references and CFG raise the number by construction rather than by
// a tuned multiplier. `non_pad_text` is the prompt with its <|image_pad|> rows removed: those rows
// are the reference's vision tokens, and the joint sequence carries each of them four times, already
// counted in `ref`. The text-side stages still size by the FULL kept length (the tower's output
// carries the pad rows), which is what `text_max` is for.
[[nodiscard]] constexpr ImageDeviceNeed image_device_need(const ImageDeviceNeedRequest& req) noexcept {
    const std::uint64_t target = req.geometry.tokens; // hl * wl
    const std::uint64_t all_img = static_cast<std::uint64_t>(req.ref_tokens) + target;
    const std::uint64_t d       = req.dims.hidden;
    const std::uint64_t mlp     = req.dims.intermediate;
    const std::uint64_t cin     = req.dims.image_in;
    const std::uint64_t vision  = static_cast<std::uint64_t>(req.vision_tokens);
    const std::uint64_t joint_pos =
        (static_cast<std::uint64_t>(req.text_tokens) > vision ? static_cast<std::uint64_t>(req.text_tokens) - vision : 0ULL);
    const std::uint64_t joint_neg =
        (static_cast<std::uint64_t>(req.negative_tokens) > vision ? static_cast<std::uint64_t>(req.negative_tokens) - vision : 0ULL);
    const std::uint64_t s_pos   = joint_pos + all_img;
    const std::uint64_t s_neg   = joint_neg + all_img;
    const std::uint64_t s_max   = s_neg > s_pos ? s_neg : s_pos;
    const std::uint64_t text_max =
        static_cast<std::uint64_t>(req.negative_tokens > req.text_tokens ? req.negative_tokens
                                                                        : req.text_tokens);

    ImageDeviceNeed need;
    // The largest SINGLE allocation of the job's own device scope, arm by arm, in the same order the terms
    // below are assembled. Every arm is the widest ONE Buf of the group its term prices (a term that bills N
    // identical buffers prices them at N * this), so the pair is read together and a term that gains a
    // wider buffer moves the peak with it. Upper bounds throughout, never under a site: a peak below
    // what the pipeline asks for is the failure this term exists to make impossible, and the decode graph
    // refuses such a plane at the site (VaeGraph::require_peak_reservation_accounted).
    //
    // Site numbers in the arm comments below, and in the ledger's tests, are re-pointed to the CURRENT tree for
    // the sites this term's rounds touch -- the three dup_up planes (image_pipeline.cu:399, :403, :407), the
    // loop's three sMlp planes (image_pipeline.cu:1032-1036), the drot/reservation site
    // (image_pipeline.cu:882) and the d_vae upload (image_pipeline.cu:1492-1496) -- and EVERY such
    // citation in src/models/qwen_image, src/serve and tests/ is checked mechanically by
    // tests/test_image_device_need.cpp (test_every_pipeline_citation_resolves), which sweeps the lane for
    // pipeline citations and requires the cited lines to still hold the statement each one makes. So a
    // citation that stops resolving is a failing check rather than a comment that quietly ages -- which is
    // what the whole-branch review found had happened across the lane. Task 3's fix round 2 grew the
    // file above those sites by ~30 lines more (the exported peak claim beside predicted_peak_bytes_for,
    // the reservation's take at the drot site, the loop's handover), which is how they drifted. The
    // OLDER arm citations -- the time-embedder seven, the per-block
    // and per-step groups, the layout upload, the negative text stages -- carry the same drift and are read off
    // the file by the test's restater, which names each buffer with the site it prices; they are not maintained
    // line by line here, and the disclosure of that is this paragraph.
    //
    // THE SCOPE RULE, stated once and applied at every arm below: an arm is a buffer the JOB allocates, in
    // the scope run_image_job owns -- the DiT loop, the decode, the latents, the layout arrays, the rope
    // table, AND the weights the job uploads into that scope (the resident top-level operands, the CopyLane's
    // block slots, the decode graph's operands: see the block beside resident_weights, which is where those
    // three arms and their claim sites are stated). What is NOT armed is the vision lane, the PROMPT TEXT
    // TOWER and the reference encode: each runs in its own device scope, outside run_image_job, with its own
    // term in total(), and nothing hands a reserved buffer to them (see their blocks) -- so an arm there would
    // be bytes the job holds and no stage of the job writes, which is a dead hoard and not a promise. The
    // test of the rule is not who writes the bytes but whether the JOB can be handed the buffer: an upload
    // qualifies (fill_uploaded_weight writes it, the job owns it, resident_weights bills it), a lane that runs
    // before the job and frees inside its own call does not.
    // The graph's guard is one-directional for the same reason: it refuses a decode plane ABOVE the
    // reservation (the under-bill), and takes no position on an UNCLAIMED reservation, which is the normal
    // shape of a row where a loop arm won the max (see the disclosure at predicted_peak above).
    std::uint64_t peak      = 0;
    PeakClaimSite peak_site = PeakClaimSite::kNone;
    // Every arm also says which site it bounds. FIVE arms carry a site, because five arms are buffers the job
    // can be HANDED the reservation from: one of the DiT loop's three sMlp planes (b_proj, b_gate, b_hidden at
    // image_pipeline.cu:1032-1036), a plane of the decode graph (VaeGraph::alloc), one resident top-level weight
    // upload, one CopyLane block slot, and one operand the decode graph uploads by name (the three weight
    // sites, at the block beside resident_weights below, all through image_device_util.h's
    // claim_reservation_into). The arm that wins the max is the site the bytes go to, and predicted_peak_site
    // records it, so the size the admission booked and the buffer that becomes are one derivation. An arm with
    // the default kNone is priced as an upper bound and has no buffer to hand -- see the field's paragraph
    // above for why none of those can win on the shipped family, and the sweep that keeps it a gate.
    const auto take = [&peak, &peak_site](std::uint64_t bytes,
                                          PeakClaimSite site = PeakClaimSite::kNone) {
        if (bytes > peak) { peak = bytes; peak_site = site; }
    };
    // The time-embedder's front end, allocated once for the whole loop and live beside every joint buffer
    // the whole time (image_pipeline.cu:1064-1071): d_tproj at 2*td elements (td is the artifact's
    // time_embed/linear_1 input width, kTimeEmbedInputDim), then d_temb_a, d_temb_a_silu, d_temb,
    // d_temb_silu and d_nlin at s2 = 2*D elements each, and d_mod at 4*D*2 elements. Seven buffers, every
    // one of them derivable from the bound hidden width and td, and none of them billed by the term that
    // priced the sD/sMlp scratch.
    const std::uint64_t time_embedder_bytes =
        2ULL * kTimeEmbedInputDim * kImageElementBytes +      // d_tproj.alloc(2 * td * 2)
        5ULL * (2ULL * d) * kImageElementBytes +              // the five buffers at s2 = 2*D
        4ULL * d * 2ULL * kImageElementBytes;                 // d_mod.alloc(4 * D * 2 * 2)
    take(2ULL * kTimeEmbedInputDim * kImageElementBytes);     // d_tproj, the widest of the seven
    take(4ULL * d * 2ULL * kImageElementBytes);               // d_mod
    // The edit route's per-token layout arrays, uploaded ONCE before the loop and live for all of it
    // (image_pipeline.cu:978-981): upload_layout takes target_token_mask at n bytes (a U8 [S,1,1,1] mask)
    // and image_block_ids, scatter_row and text_index at n*4 each (three I32 [S,1,1,1] selectors), so one
    // pass is 13 bytes per joint row. n is the layout's expanded length, which is this request's own
    // s_pos: the pad rows expand to four positions each and ref_tokens already counts 4 * vision_tokens.
    // A CFG run's negative pass carries its own four (the _neg twins of image_pipeline.cu:947, uploaded at
    // image_pipeline.cu:984-986) at its own length s_neg, and upload_layout is reached ONLY under the
    // pipeline's `edit_route` flag, with the _neg set under
    // `neg_edit = edit_route && use_cfg` (image_pipeline.cu:737, image_pipeline.cu:984-988): a
    // text-to-image job with a negative prompt
    // allocates no layout array at all, so the negative set is billed on a route that carries a reference
    // AND a negative -- exactly the two flags, with no new caller argument, and no way for a site to
    // declare a reference the admission did not bill these for.
    //
    // The site's length is the layout's own: n = layout_neg.expanded_len (image_pipeline.cu:950, with
    // S_neg = image_pipeline.cu:764), built by build_joint_layout from the negative prompt's pad mask
    // (image_pipeline.cu:744). The
    // ledger's s_neg models that length from the request's SINGLE vision_tokens field -- the positive
    // prompt's pad rows -- as (negative_tokens - vision_tokens) + ref_tokens + target, which is exact on
    // the shipped route because the serving layer renders the negative prompt through the SAME template
    // with the SAME reference blocks as the positive (src/serve/image_generation_service.cpp:1365-1366
    // renders both with one lambda; :499-504 conditions the negative through the same `vision` data), so
    // the negative carries the same pad rows and the same expanded length. A caller that hands a negative
    // prompt with FEWER pad rows than the positive's is over-billed here (its own s_neg is shorter), and
    // one with MORE is under-billed by 13 bytes a row -- the same single-field model every other
    // s_neg-shaped term of this ledger uses (the ImageDeviceNeedRequest::vision_tokens field's own
    // comment above says what the field models), stated here so the layout set is not read as a term
    // with a model of its own.
    const bool edit_route = req.ref_tokens != 0;
    const std::uint64_t layout_bytes =
        (edit_route ? 13ULL * s_pos : 0ULL) +
        (edit_route && req.negative_tokens != 0 ? 13ULL * s_neg : 0ULL);
    take(s_max * 4ULL); // one of the four I32/U8 [S,1,1,1] arrays, at the widest (4 bytes a row)
    // The per-block scratch is allocated once for the whole loop: thirteen buffers at sD and three at
    // sMlp (image_pipeline.cu:1015-1017, image_pipeline.cu:1035-1041). The per-step buffers add the joint
    // sequence, its ping-pong partner and the two norm stages at sD, and the velocity output at
    // [s_max,Cin] (image_pipeline.cu:1070-1085).
    need.dit_activations = (13ULL + 4ULL) * s_max * d * kImageElementBytes +
                           3ULL * s_max * mlp * kImageElementBytes +
                           s_max * cin * kImageElementBytes +
                           time_embedder_bytes + layout_bytes;
    take(s_max * d * kImageElementBytes);   // one of the sixteen sD planes (13 per-block + 4 per-step)
    take(s_max * mlp * kImageElementBytes, PeakClaimSite::kLoopPlane);  // one of the three sMlp planes
    take(s_max * cin * kImageElementBytes); // the velocity output
    // True CFG's second text pass allocates d_pe_neg(tp_neg*D*2) and d_txt_neg(tp_neg*D*2)
    // (image_pipeline.cu:1083, image_pipeline.cu:1085) and both live to the function's end, where the loop
    // reads them every
    // step: two more [tp_neg, D] BF16 planes beside the three stages the term below already bills at
    // text_max. With a negative prompt the true figure is 3*text_max*d*2 + 2*tp_neg*d*2.
    const std::uint64_t negative_text_stages =
        req.negative_tokens != 0 ? 2ULL * req.negative_tokens * d * kImageElementBytes : 0ULL;
    // The prompt text tower's OWN activations, which the interlude holds while it runs: tower_forward
    // (text_tower.cu:196-242) sizes nineteen device buffers from S = the rows it is handed and frees them
    // only on return, and the tower runs inside the same interlude the DiT loop and the decode do. Ten are
    // sD*2 wide (x, and the nine of :238-242 dh, dq, dqn, dk32, dv32, dattn, dop, dh2, ddown), three are
    // sKV*2 (dk, dv, dkn), three are sI*2 (dgate, dup, dhidden); the rest are the position table (3 ints a
    // row in the M-RoPE entry, :200-207), the pad-row indexes (:224-227), the three deepstack taps the
    // image rows are added from (:228-236) and the 128-double rope inverse (:210-216). The tower's
    // WEIGHTS are Task 1's text_tower_bytes; this is the half that was nobody's.
    //
    // The request carries no TextTowerDims, and it must not grow one: a field serve does not fill is an
    // activation the admission stops reserving, which is the defect this closes. So every width here is
    // the WIDEST the fields the request does carry allow -- the tower's hidden is the merger's out width
    // (VisionLaneDims::out_hidden, documented as "== the text tower's hidden"; on the text-only route it
    // is the DiT's context_in, the width bind_dit demands txt_in_in at, image_weights.cpp:422); a GQA
    // tower's kv_heads*head_dim cannot exceed that hidden, so the three sKV planes are billed at the
    // hidden; the tower's MLP width is not on the request at all, so the three sI planes are billed at the
    // DiT's intermediate, which the shipped artifact declares to be the tower's own (12288 for both, the
    // figure tests/models/qwen_image/test_image_resident_ledger.cpp reads off the bound tower). Each is an
    // upper bound on the shipped family, never a shortfall, and the row that prices the tower against the
    // bound tower's real dims is the resident-ledger suite's, where the artifact's own geometry is on hand.
    const std::uint64_t tower_hidden =
        req.vision.out_hidden != 0 ? static_cast<std::uint64_t>(req.vision.out_hidden)
                                   : static_cast<std::uint64_t>(req.dims.context_in);
    const std::uint64_t tower_mlp = mlp > tower_hidden ? mlp : tower_hidden;
    const std::uint64_t text_tower_activations =
        10ULL * text_max * tower_hidden * kImageElementBytes +
        3ULL * text_max * tower_hidden * kImageElementBytes +
        3ULL * text_max * tower_mlp * kImageElementBytes +
        // dpos: the site is dpos.alloc(pos.size() * sizeof(int)) (text_tower.cu:206) over a vector sized
        // `mrope ? 3 * S : S` (:200) -- three ints a row on the conditioned M-RoPE entry, ONE int a row on
        // the text-only entry, which is the route the certified row runs. The ledger bills the widest of
        // the two entries on every route, so the text-only route is over-billed by 2 * text_max * 4 bytes
        // (768 bytes at the certified row's 32 rows). Over-billed on purpose: the request says nothing
        // about which entry the tower will be handed, and the direction that is safe to be wrong in is
        // this one. Disclosed here, priced by the same figure in the test's restater, and never quoted as
        // the site's exact number.
        3ULL * text_max * 4ULL +
        vision * 4ULL +                                // drows: one int per pad row (:225)
        vision * tower_hidden * kImageElementBytes * 3ULL + // the three deepstack taps
        1024ULL;                                       // dinv: ops::PreparedRope::inverse
    // The canvas the decode is handed: the final latent, de-normalised on the host and uploaded as
    // d_vae.alloc(bits.size() * 2) (image_pipeline.cu:1492-1496). The Buf is declared in the job's scope, and
    // the VaeGraph that decodes from it is constructed at image_pipeline.cu:1503, so it is live across the
    // entire decode,
    // beside every plane vae_peak prices -- a latent the lane allocates and no term reserved. It is billed
    // with the lane's other latents, which is also where the velocity output's [s_max,Cin] buffer lives.
    const std::uint64_t latent_upload =
        cin * static_cast<std::uint64_t>(req.geometry.hl) * req.geometry.wl * kImageElementBytes;
    // The [ref+target] latent the loop evolves, its projected image hidden, both text passes'
    // embed/front-end stages at the longer text length (:426-433, :448-455), the negative pass's two
    // stages, the prompt tower that produced the embeds, and the latent the decode is handed.
    need.latent_and_velocity =
        all_img * cin * kImageElementBytes + all_img * d * kImageElementBytes +
        3ULL * text_max * d * kImageElementBytes + negative_text_stages + text_tower_activations +
        latent_upload;
    // ...and reported beside it, so the device scope that allocates those planes can be measured against the
    // figure that bills them (the field's comment above; total() adds the term, never this field again).
    need.text_tower_activations = text_tower_activations;
    take(all_img * d * kImageElementBytes);    // the hidden the loop evolves
    take(all_img * cin * kImageElementBytes);  // the latent the loop evolves
    take(text_max * d * kImageElementBytes);   // one of the three text stages
    // NO PEAK ARM FOR THE PROMPT TOWER, for the same reason the vision lane has none (see its block): the
    // tower is not part of the job. The serving layer runs it in the interlude, at
    // src/serve/image_text_tower.cpp:152 (run_text_tower) and :189 (run_conditioned_text_tower), and
    // text_tower.cu's tower_forward allocates and frees every one of those planes inside its own call,
    // before run_image_job is entered; the job is handed the finished embeds (ImageJobInputs::prompt_embeds).
    // The pipeline therefore has no site to hand a reserved buffer to, and on a floor canvas with a wide
    // reference the tower's deepstack tap (vision * out_hidden * 2 = 64 MiB at the ceiling) is wider than the
    // decode's plane at 256 -- an arm there wins the max and becomes exactly what the review of this round
    // named a dead hoard: bytes the job takes at its drot site that nothing in the job writes. That is the
    // RED this block's removal answers, and tests/test_image_device_need.cpp's deepstack check is the pin.
    // The tower's bytes are billed by text_tower_activations above, in the scope that allocates them.
    take(latent_upload);                       // d_vae, the latent the decode is handed
    // The interleaved rope tables are S * 64 * 2 floats per pass, held as BF16 on device
    // (image_pipeline.cu:900-909), plus the shared constants (image_pipeline.cu:840-845).
    //
    // The NEGATIVE pass's table is billed only on a run that has a negative pass. drot_neg is allocated
    // under `neg_edit` / `use_cfg` and nowhere else (the site beside the drot upload), so with
    // negative_tokens == 0 the job allocates ONE table while `(s_pos + s_neg)` billed two: s_neg is
    // all_img, not zero, on a no-CFG row, and the served default is a zero-length negative
    // (plugins/image/families/qwen_image_2_1.cpp prices negative_prompt_rows = 0 unless cfg_scale > 1),
    // so every text-to-image draw carried a second full rope table -- 4,194,304 bytes of nothing at
    // 2048x2048. `negative_tokens != 0` is exactly the condition under which the second table exists: a
    // run with true_cfg_scale != 1 and NO negative embeds reaches no allocation at all, because the job
    // refuses it as "true CFG needs whole negative prompt embeds" before the rope upload.
    //
    // The constants are d_ones and d_zeros, 2*D elements each (image_pipeline.cu:840-845) -- four D-wide
    // BF16 halves in all. The fifth of the old `5ULL * d` was d_tnorm, the txt_in_norm upload beside them,
    // which is resident WEIGHT bytes and is billed by resident_weights (compute_resident_ledger's nine
    // top-level roles, image_weights.cpp), and was bound at context_in there while being priced here at
    // `hidden`: a double-bill, exact only where the two widths agree. The gate that makes them agree is
    // run_image_job's dims check (image_pipeline.cu, beside the D/heads/mlp0/Cin clauses), not a second
    // charge here.
    need.rope_and_tables =
        (s_pos + (req.negative_tokens != 0 ? s_neg : 0ULL)) * 64ULL * 2ULL * kImageElementBytes +
        4ULL * d * kImageElementBytes;
    // The single largest rope allocation: the joint table drot, uploaded as drot.alloc(bits.size() * 2)
    // over bits_of(rot), where rot is S * kRopeC64HeadRowFloats floats. bits_of gives ONE uint16_t per float
    // (image_device_util.h:55-59), so the buffer is TWO bytes a float: kRopeC64HeadRowFloats floats a row is
    // 256 bytes a row (image_pipeline.cu:905 on the edit route, image_pipeline.cu:905 on the text-to-image
    // route; drot_neg at image_pipeline.cu:921 and image_pipeline.cu:921 is the same shape on its own pass).
    // The gate at image_pipeline.cu:581-582 is what pins kRopeC64HeadRowFloats to the width the upload
    // really carries. The peak's arm, priced at the site.
    //
    // The plan's Global Constraints froze the rope_and_tables term's PRICE PER ROW, and it is exact for
    // what it bills: 64 * 2 * kImageElementBytes = 256 bytes a row, against an upload of 128 floats * 2
    // bytes = 256 bytes a row. The comment here used to claim the term billed 256 where the site uploaded
    // 512, and priced the peak's arm at 512 on that reading; both were wrong by a factor of two, in the
    // over-bill's direction, and the whole-branch review caught it. The arm is now the site's own number.
    // The frozen per-row price is what the two changes above leave untouched: they move the NUMBER of rows
    // billed (a no-CFG draw bills one table, not two) and take the doubled txt_in_norm charge out of the
    // constants, which is the whole-branch review's Important 2 over this term, not a re-pricing of a row.
    take(s_max * kRopeC64HeadRowFloats * 2ULL);
    // The widest decoder stage: `planes` full planes at the stage's working side. Each up-stage
    // doubles the side before its widest planes exist, so the late low-channel stages dominate.
    std::uint64_t hl = req.geometry.hl, wl = req.geometry.wl;
    // The widest simultaneous planes of a stage are its OUTPUT-channel buffers: `dup_up` holds the
    // upsampled input, the duplicated shortcut and the conv output -- all `channels_out` wide -- at the
    // doubled side (image_pipeline.cu:399, :403, :407), which is the stage's high-water and the largest
    // vae term on a big canvas. The previous max(channels_in, channels_out) charged the up-projection's
    // INPUT width to those planes, so on the {576,288} stage it doubled the peak: the measured ledger
    // high-water at 2016 (12295 MiB, image_device_bytes_peak()) sits under the max() figure's vae term
    // alone (13395), and the corrected channels_out figure keeps the total above the measured peak plus
    // the 512 MiB reservation floor on every certified row (min clearance 1217 MiB at 2048).
    const auto stage_bytes = [](const VaeStage& stage, std::uint64_t sh, std::uint64_t sw) {
        return static_cast<std::uint64_t>(stage.planes) * stage.channels_out * sh * sw * kImageElementBytes;
    };
    // One plane of the same stage: the stage's `planes` buffers are allocated one at a time, so this is
    // the single largest allocation the stage makes, and the widest one on the whole route at a big
    // canvas (the deployed 2304 MiB at 2048 is the {288-channel} stage's plane at the full canvas).
    const auto stage_plane_bytes = [](const VaeStage& stage, std::uint64_t sh, std::uint64_t sw) {
        return static_cast<std::uint64_t>(stage.channels_out) * sh * sw * kImageElementBytes;
    };
    need.vae_peak = stage_bytes(req.vae.mid_stage, hl, wl);
    take(stage_plane_bytes(req.vae.mid_stage, hl, wl), PeakClaimSite::kDecodePlane);
    for (const auto& stage : req.vae.up_stages) {
        if (stage.doubles_side) {
            hl *= 2;
            wl *= 2;
        }
        const std::uint64_t bytes = stage_bytes(stage, hl, wl);
        if (bytes > need.vae_peak) { need.vae_peak = bytes; }
        take(stage_plane_bytes(stage, hl, wl), PeakClaimSite::kDecodePlane);
    }
    const std::uint64_t final_planes = req.vae.final_channels *
                                       static_cast<std::uint64_t>(req.geometry.height) *
                                       static_cast<std::uint64_t>(req.geometry.width) *
                                       kImageElementBytes;
    if (final_planes > need.vae_peak) { need.vae_peak = final_planes; }
    // The decoder's norm_out + conv_out tail, at the artifact's own final_channels. Stated as the pair the
    // tail keeps live (drms' final_in-wide planes at image_pipeline.cu:1574 with conv_out's 4-wide fin at
    // image_pipeline.cu:1578), which is the widest the tail reaches: the graph never allocates a single Buf
    // this wide, so this arm is above every Buf of the tail and is never the arm the decode claims from the
    // reservation. It carries no claim site for exactly that reason: an arm nothing hands the reservation to
    // must not be able to win the peak as an unbilled buffer, and
    // tests/test_image_device_need.cpp (test_every_peak_winner_has_a_site) is the gate that keeps it honest.
    take(final_planes);

    // The ViT lane runs inside the same interlude as the DiT loop, before it. What THIS term bills is the
    // per-item ACTIVATION set plus ONE BLOCK'S operand set: vision_tower.cu:207-232 really does hold the
    // whole live set across the block loop -- eleven planes at
    // [hidden, patches], one at [intermediate, patches], the patch input, three int32/float index
    // planes and the merger output -- every one of them a Buf sized from the CALLER's patch count and
    // freed by RAII before the call returns. So the lane costs the plane this job actually runs:
    // `req.reference_patches`, the widest of the planes prepare_reference_planes produced, because the
    // tower encodes the references one after another into that same live set (a two-reference edit pays
    // the widest, never the sum).
    //
    // It used to be billed at kVisionWorstReferencePatches -- the widest plane the snap could EVER
    // produce -- and that was wrong twice over. It charged a square 1024^2 reference (4096 patches) for
    // the 65536x32 pathological aspect (8192) it will never run, and the yield it spends that on is the
    // one scarce resource on this route: on the deployed engine a 1536x1536 photographic edit was refused
    // with "needs 4915 MiB; the model can yield 5238 MiB with 329 MiB already free and 256 MiB reserved
    // below the headroom" while the gate is need + 512 MiB margin + 256 MiB headroom -- 116 MiB short,
    // with ~160 MiB of the shortfall bought by bytes no allocation would ever occupy.
    // kVisionWorstReferencePatches stays exactly where it was, as the CEILING: run_vision_tower refuses
    // any plane above it (require_patches_within_vision_ledger, called before a single allocation) and
    // check_image_device_need_request refuses an admission that declares one. That bounds the lane's
    // WORST case -- it is not a check that the tower was handed the plane this row billed, which nothing
    // at the tower entry can make (see the guard's own paragraph above for what it enforces, why the
    // served route closes the gap by construction, and what a real equality check would cost).
    //
    // WHAT THIS TERM DOES NOT BILL, and where those bytes are instead: the merger operands, and the
    // prelude's. The tower keeps six merger operands live for the whole merger call -- norm_weight,
    // norm_bias, fc1, fc1_bias, fc2, fc2_bias (vision_tower.cu:269-274), fc1 at [merger_width,
    // merger_width] and fc2 at [out_hidden, merger_width] with merger_width == merge * merge * hidden ==
    // 4608 on the shipped shape, roughly 21 MB + 19 MB -- and the prelude uploads patch_embedding,
    // patch_embedding_bias and position_embedding (vision_tower.cu:246-248). VisionLaneDims above carries
    // no merger width and no fc shapes, so this term could not price them if it wanted to, and it does
    // not. They are resident WEIGHT bytes, not activations, and they are billed by the resident term:
    // every bound vision/* object falls into ResidentLedger::unmodeled_bytes (image_weights.h,
    // kImageResidentUnmodeledBytes) -- by construction, not by measurement: the stamp is the retired
    // 3072 MiB calibration LESS the four enumerated fields (the derivation table above that constant),
    // so every resident byte the ledger does not name, the merger and prelude weights included, sits
    // inside it. It is also the one resident figure the plan concedes is a measured residual
    // rather than an artifact geometry -- ResidentLedger models the DiT top-level operands, the block
    // slot, the VAE decoder and encoder and the text tower, and has no vision field. Billing them here too
    // would charge them twice AND move the frozen certified_predicted_mib of the cert's edit row, which is
    // a falsification gate rather than a number to accommodate a change. That their coverage is a stamp
    // and not a derived figure is the real weakness here, and it is disclosed, not papered over.
    //
    // Sequential with the decode, so the lane is SUMMED like vae_peak, never maxed against it.
    if (req.vision.hidden != 0) {
        const std::uint64_t vh   = req.vision.hidden;
        const std::uint64_t vmlp = req.vision.intermediate;
        const std::uint64_t p    = req.reference_patches;
        const std::uint64_t merge = req.vision.merge != 0 ? req.vision.merge : 1U;
        const std::uint64_t patch_width =
            3ULL * (req.vision.temporal != 0 ? req.vision.temporal : 1U) *
            (req.vision.patch != 0 ? req.vision.patch : 1U) *
            (req.vision.patch != 0 ? req.vision.patch : 1U);
        const std::uint64_t merged = p / (merge * merge);
        // NO PEAK ARM HERE, on purpose. The tower's planes (d_up at [vmlp, patches], the eleven live
        // [vh, patches] planes, d_patches, the merger rows, the FP8 block roles) are the widest single
        // allocations of the VISION lane, which runs in the interlude BEFORE the DiT loop, inside its own
        // call, and frees by RAII before that call returns (vision_tower.cu:207-232). The committed
        // reservation is a buffer the job takes at its drot site and hands to a stage that writes it, and
        // there is no handover to a tower that has not been called yet: an arm here could win the max and
        // leave the job holding a buffer nobody writes -- the dead hoard the review of this term's first
        // round removed. The lane's bytes are vision_peak's, which total() sums, and the peak's safety
        // direction does not depend on them: run_vision_tower refuses a plane above
        // kVisionWorstReferencePatches before it allocates (require_patches_within_vision_ledger), and on
        // the shipped lane the widest tower plane at that ceiling is 8192 * 4304 * 2 = 70,516,736 bytes
        // = 67 MiB. (It said 34 MiB here until the whole-branch review, which read the product as
        // 70,524,928; the true product is this one. Halved it had been, and mis-multiplied.)
        // One streamed block is the SIXTEEN operands run_vision_tower uploads per layer (vision_tower.cu,
        // the block loop's upload_ref group), at the shapes bind_image_vision binds them
        // (image_weights.cpp, the per-layer row_take list): four [hidden, hidden] attention matrices
        // (query, key, value, output), TWO MLP matrices -- mlp/fc1 [intermediate, hidden] and mlp/fc2
        // [hidden, intermediate] -- and ten one-dimensional BF16 vectors, nine at `hidden` (norm1
        // weight+bias, norm2 weight+bias, the q/k/v biases, the attention output bias, the fc2 bias) and
        // one at `intermediate` (the fc1 bias). Every element is 2 bytes, so the set is
        // 2 * (4*vh*vh + 2*vmlp*vh + 9*vh + vmlp).
        //
        // It read (4*vh*vh + 3*vmlp*vh + 2*head_dim*kImageElementBytes), which was wrong in BOTH
        // directions at once, and the whole-branch review named the multiplicity. THREE MLP matrices is
        // the DiT block's gate/up/down count (image_weights.cpp, the per-block block_take list) copied
        // onto a ViT block that binds two and uploads two: at the shipped shape (hidden 1152,
        // intermediate 4304, head_dim 72) that is a matrix of 9,916,416 bytes the lane is charged for and
        // never allocates. And the parenthesis priced every element of the set at ONE byte, matrices
        // included -- the lane's rule is an upper bound, never under a site -- while the vectors it
        // allowed for were `2 * head_dim * 2` = 288 bytes against the 29,344 the ten real ones occupy, at
        // a width (head_dim) that belongs to no operand of a ViT block at all. The two errors did not
        // cancel: the set is 30,479,008 bytes at the shipped shape, where the old term billed 20,183,328,
        // so this is a net raise of 10,295,680 bytes per streamed block and it moves the edit route's
        // admission UP. The reviewer's per-block figure (a saving of 9,916,416) assumed the matrices were
        // already billed at their true 2 bytes an element; read that way the multiplicity is real, and
        // read as the code was written the term was an under-bill of the whole set.
        const std::uint64_t block_roles =
            (4ULL * vh * vh + 2ULL * vmlp * vh + 9ULL * vh + vmlp) * kImageElementBytes;
        need.vision_peak =
            11ULL * p * vh * kImageElementBytes +                             // the eleven live planes
            p * vmlp * kImageElementBytes +                                    // d_up
            p * patch_width * kImageElementBytes +                             // d_patches
            p * (2ULL * 4ULL + 4ULL * 4ULL + 4ULL * 4ULL) +                    // pos / idx / weights
            merged * (req.vision.out_hidden != 0 ? req.vision.out_hidden : vh) *
                kImageElementBytes +                                           // d_out, the merger rows
            block_roles;                                                       // one block's sixteen roles
    }

    // ---- the #75 reference VAE encode, at the reference's own geometry ----
    // encode_reference_image (image_pipeline.cu:1614) runs the VAE's ENCODER over the reference's
    // pixels before the DiT ever sees a latent, and until now the ledger had no term for it at all: the
    // admission priced the ViT lane that reads the same reference, the latent block it produces, and the
    // decoder that paints the canvas, and reserved nothing for the ~1 GiB the encode of a square 1024^2
    // reference holds on the card.
    //
    // What the encode allocates, in the order it allocates it (image_pipeline.cu:1701-1790): the reference
    // pixels d_img, 4 channels at the full side (image_pipeline.cu:1668), retired at image_pipeline.cu:1678
    // the moment conv_in's 96-channel output exists (image_pipeline.cu:1674-1677); the five
    // ResidualDownBlocks on the channel table above (image_pipeline.cu:1664-1703); the mid block's resnet /
    // attention / resnet (image_pipeline.cu:1724-1728); norm_out + silu + conv_out to 128
    // (image_pipeline.cu:1734-1742); the token-major quant_conv pair (image_pipeline.cu:1746-1757).
    // vg.alloc takes a fresh
    // device buffer per plane and vg.retire frees it as soon as its last consumer is enqueued, so the cost
    // is the widest SIMULTANEOUS set of planes. The stages run one after another, so the five levels are
    // MAXED (one level's planes are retired before the next is allocated) and the mid block and the quant
    // tail, which follow the last level, are SUMMED onto it.
    //
    // The figure is a reservation, not a measurement: every arm below is an UPPER bound on the planes live
    // at the instant it names -- the checked direction is never under the site. Where an arm is above the
    // true window it says so, plane by plane, and tests/test_image_device_need.cpp re-derives each moment
    // from the same named buffers and refuses the ledger the moment its term falls under any of them, at
    // any level. That check is what the shortcut arm used to defeat: it billed `3*ci + 2*co`, which is not
    // the window of any instant in dresnet (it is above resnets.0's norm1 window and below its norm2 one),
    // it never won the max on this table, and no test cross-checked the pair. It is gone; the arms below
    // are the instants.
    //
    // The reference's pixels come from what the serve already hands admission: reference_patches is the
    // reference's own latent token count (one 16x16 tile per token, src/serve prices it the same way), and
    // VaeTopology::spatial_downscale is the artifact's pixels per latent row, so the area the encoder
    // convolves is patches * downscale^2 -- an aspect-independent product, which is why a wide reference
    // is priced by its area and not by a side. The channel widths it is priced AT are the retained
    // compiled literals disclosed beside their table above, not artifact-owned.
    if (req.reference_patches != 0 && req.vae.spatial_downscale != 0) {
        const std::uint64_t ds = req.vae.spatial_downscale;
        const std::uint64_t area = static_cast<std::uint64_t>(req.reference_patches) * ds * ds;
        std::uint64_t divisor = 1ULL; // 4^b: each downsampler takes the side to a half, the area to a fourth
        std::uint64_t widest_level = 0ULL;
        for (int b = 0; b < 5; ++b) {
            const std::uint64_t level_area = area / divisor;
            const std::uint64_t ci = kVaeEncoderDownIn[b], co = kVaeEncoderDownOut[b];
            // The block's widest instant, plane by plane, in vae_encoder_level_window_bytes (beside the
            // channel table above): the norm1 window with the shortcut built (3*ci + co), the norm2 window
            // over conv1's t1 (ci + 4*co), and the resample tail ((ci + co) at the level + 3*co at the
            // quarter). The levels run one after another, so the encode's high-water is the WIDEST of the
            // five, never their sum. The function is shared with the suite that prices the FORM against the
            // kernel's instants, which is the check that retires the old unchecked shortcut arm.
            const std::uint64_t window = vae_encoder_level_window_bytes(
                ci, co, level_area, b < kVaeEncoderDownsamples);
            if (window > widest_level) { widest_level = window; }
            // No peak arm for this level's planes: see the vision lane above. The encoder runs inside
            // encode_reference_image, its own call, before the job that carries the reservation, and the
            // level's window above is what bills it.
            divisor *= 4ULL;
        }
        std::uint64_t final_divisor = 1ULL;
        for (int h = 0; h < kVaeEncoderDownsamples; ++h) { final_divisor *= 4ULL; }
        const std::uint64_t final_area = area / final_divisor;
        // The two stages that follow the last level, in the same sum (they run after it, so their own
        // widest sets add to the level's rather than competing with it):
        //   * the mid block's attention (att :283-324) at 7 planes of C = 768: the caller's x_dev (:285,
        //     retired at :371 by the residual add), the 3C qkv_tok (:339) and the 3C qkv (:344) that is
        //     allocated while qkv_tok is still live (:346) -- the block's high-water, and every later
        //     plane pair there (att_buf :302 with qkv, ot_tok :307, prj_tok :310, prj :315, xn :318) sits
        //     under 7C. Its two resnets (:1410, :1414) are the level shape at Cin = Cout = 768, whose
        //     norm2 window is 5 planes of C, under this one.
        //   * norm_out's drms (:1417, through :222-234) at 4 planes of C: the input x (live to the retire
        //     at :1630), pm (:273), po (:275) and chan (:279). The instant is 3 planes (chan is allocated
        //     after pm is retired at :229), so this arm is one plane of C over the true window, and it is
        //     kept over: it is the tail's whole cost, and a norm that gains a plane is the change this
        //     term must survive.
        //   * the quant head at 2 planes of the 128 rows: conv_out's z (:1634) with quant_conv's token
        //     transpose qt (:1432) -- z retires at :1434 -- and qt with qo (:1435), which retires at
        //     :1438. Two 128-wide planes live at a time, exactly.
        need.reference_encode_peak =
            widest_level +
            7ULL * kVaeEncoderMidChannels * final_area * kImageElementBytes + // att: x + qkv_tok + qkv
            4ULL * kVaeEncoderMidChannels * final_area * kImageElementBytes + // norm_out: x, pm, po, chan
            2ULL * kVaeEncoderQuantRows * final_area * kImageElementBytes;    // z with qt, qt with qo
        // No peak arms for the tail's single allocations (the mid attention's 3C-wide qkv at att
        // :290/:295, one C-wide plane of norm_out's drms at :224-230, one 128-row plane of the quant head at
        // :1422/:1435, the reference's FP32 4-channel pixels at d_img :1351-1358): the encode is
        // encode_reference_image's own device scope, run before the job that carries the reservation, and
        // this term is what bills them. The INSTANTS they price are unchanged; only the peak's max no longer
        // reaches into this lane, because a reservation no stage hands to a lane is a hoard, not a promise.
    }

    // The resident term is the artifact's inventory plus the resident block slots: every byte the binder
    // reported binding (ResidentLedger, models/qwen_image/image_weights.h) and one block_slot_bytes per
    // slot the CopyLane keeps. Slots are counted through the LEDGER's figure, never by re-deriving
    // image_block_bytes at the point of multiplication -- image_block_bytes is the derivation that fills
    // block_slot_bytes and the one the binder cross-checks it against (compute_resident_ledger refuses
    // the two apart), and a term that was derived twice in two places is how a calibration and a
    // derivation learn to disagree. VaeTopology::weight_resident_bytes is the decoder's bytes, computed
    // by the same binding from the same geometries, and it is inside the inventory it now agrees with.
    need.resident_weights =
        req.resident.inventory_bytes() +
        static_cast<std::uint64_t>(req.blocks_resident) * req.resident.block_slot_bytes;
    // THE JOB'S OWN UPLOADS ARE ARMS TOO, and this is the block the whole-branch review's Important 2 asked
    // for. Everything above prices the buffers the lane WRITES with its kernels. The lane also uploads the
    // weights it runs on -- the nine resident top-level operands, the two block slots the CopyLane keeps, the
    // operands the decode graph pulls out of the container by name -- and every one of those is its own Buf,
    // so its own single cudaMallocAsync, in the job's own device scope. resident_weights bills them (the
    // inventory the binder reports, field by field), and until now the peak reached none of them: at the 256
    // floor the reservation admission booked was the 256 decode plane, 288 * 256 * 256 * 2 = 37,748,736
    // bytes, while the lane asked the driver for one block slot of 218,194,432 bytes and one modulation
    // operand of 134,217,728. The bytes came anyway, from a driver the admission had never booked, and
    // because no site ever handed them to PeakReservation::observe, the under-bill guard that exists to refuse
    // exactly that shape had nothing to refuse: the failure is silent until it is the deployed late-OOM class.
    //
    // WHY THIS IS NOT A DEAD HOARD, which is what the review's own fix instruction is about. An arm the lane
    // cannot be HANDED a buffer for is bytes the job holds and no stage writes -- the defect this term's
    // earlier rounds removed, and the reason the vision lane, the prompt tower and the reference encode are
    // unarmed (see their blocks above, and the scope rule). These five are handed, at the site that owns the
    // bytes. For the first three, and for kWeightObject, handing is the CLAIM: image_device_util.h's
    // claim_reservation_into moves the job's reserved Buf INTO the Uploaded or the slot that is about to be
    // filled, so the bytes the admission booked become the buffer the upload writes and every kernel afterwards
    // reads, billed once by the term above, and no buffer is left written by nobody. For kBlockObject handing
    // is the OBSERVATION at the site that writes those bytes -- the pair's whole difference, stated at the site
    // list (PeakClaimSite, above) in the same words: a Buf the lane allocates is claimable, a range the lane
    // fills inside somebody else's Buf is not, and the guard that refuses an over-sized buffer runs on the
    // figure the site tells it. Each arm is the byte count its own site handles, from the same enumeration the
    // billing walks, so a claim is an equality and never an approximation, and an observed figure is the copy
    // plan's own stride and never a re-derivation of it:
    //   * dit_top_level_max_object_bytes(dims) -- the closed form beside image_block_bytes, which bind_dit's
    //     own shape refusal makes exact for any container that can be bound at all, at the nine upload_refs
    //     (image_pipeline.cu, the resident top-level group, and the txt_in_norm upload before it).
    //   * req.resident.block_slot_bytes -- ONE slot is allocated as one Buf of the whole block plan
    //     (CopyLane::start's slot loop), and it is the ledger's own figure, not a re-derivation; the route
    //     runs kImageResidentBlocks of them and resident_weights bills them one per slot.
    //   * req.resident.vae_decoder_max_operand_bytes -- the widest single operand of the table the artifact's
    //     topology declares, which is what the graph's per-name uploads allocate (VaeGraph::d3 / dl), and
    //     what compute_resident_ledger refuses to part company with.
    //   * req.resident.dit_max_object_bytes -- the binder's high-water over the resident top-level roles AND
    //     over one block's nine roles (DiTWeights::max_object_bytes, folded by bind_dit's take()). It is the
    //     figure the review's Important 2 named as absent from this list, and it is the one that closes the
    //     hole the closed form above cannot see: dit_top_level_max_object_bytes prices the nine shapes
    //     bind_dit refuses any other of, and says nothing about a stored object of its own choosing. The
    //     object it prices is a Buf of its own whenever it is a top-level role (the resident group, claimed at
    //     its own upload), and a range of a slot whenever it is a block role -- which is why the arm below it,
    //     kBlockObject, exists: the pair is the two shapes one high-water can have.
    //   * req.resident.dit_max_block_object_bytes -- one block role's device bytes, the widest single object
    //     the copy plan uploads (DiTWeights::max_block_object_bytes). Observed at the streaming site
    //     (image_pipeline.cu, beside lane.start, where the plan's dev_bytes are handed to
    //     PeakReservation::observe), never claimed: the slot's own alloc is the allocation that owns those
    //     bytes, and the slot is the kBlockSlot handover above. Priced and observed, and the reason the
    //     guard at the site now bounds the widest weight object of the job and not only its widest plane.
    //
    // A caller that declares no inventory therefore prices no weight arm, and that is not a free pass: the
    // lane observes every upload it makes and refuses the job at the site (require_accounted) when one is
    // above the reservation, so a CUDA caller that leaves these fields zero fails in the job's first second
    // instead of shipping a peak that under-prices it. predicted_peak_bytes_for fills them from the binding it
    // is handed; the serving layer passes the whole ledger.
    take(dit_top_level_max_object_bytes(req.dims), PeakClaimSite::kResidentWeight);
    take(req.resident.block_slot_bytes, PeakClaimSite::kBlockSlot);
    take(req.resident.vae_decoder_max_operand_bytes, PeakClaimSite::kDecodeOperand);
    // THE BINDER'S WEIGHT OBJECTS, last in the list on purpose. take() is a strict max (an arm enters only
    // above what is already there), so an arm added here cannot steal a size tie from an arm above it: on the
    // shipped artifact dit_max_object_bytes IS dit_top_level_max_object_bytes (134,217,728, the modulation
    // plane), and the tie stays with kResidentWeight, whose handover the eight uploads beside the loop already
    // perform. That is the whole of the ordering rule, and the reason the cert's claim name on every certified
    // row is unchanged by this pair: the new arms are priced, and on this artifact they are dominated (the
    // slot's 218,194,432 bytes is wider than both), so they move no figure -- which is exactly what the review
    // asked for, an arm that stops the peak from being blind to a weight object without handing the job a
    // buffer no site owns.
    take(req.resident.dit_max_object_bytes, PeakClaimSite::kWeightObject);
    take(req.resident.dit_max_block_object_bytes, PeakClaimSite::kBlockObject);
    // The committed reservation, taken from every arm above, and the arm that won it. It is NOT an addend of
    // total(): the pipeline holds these bytes from before its first DiT step to the end of the job, beside the
    // loop's own live set, and hands them to the site that WRITES them, which is one of the buffers the term
    // that priced it already bills (see the field, and PeakReservation below). Summing it here would bill the
    // same bytes twice -- the C1 of this term's first round.
    need.predicted_peak      = peak;
    need.predicted_peak_site = peak_site;
    return need;
}

// The job's committed reservation on its own: the largest single allocation of the job's own device scope --
// the ceiling over the buffers its stages WRITE and over the weight objects it UPLOADS, the two kinds of arm
// PeakClaimSite names per site -- read out of the same function that prices the whole account, so the figure
// the admission reserved and the figure the pipeline allocates at its first step are ONE derivation and cannot
// drift. The pipeline
// hands those bytes to the site that OWNS them (image_pipeline.cu: VaeGraph::offer_peak_reservation for a
// plane of the decode, the loop's take for its widest plane, and, for the job's own weight buffers,
// image_device_util.h's claim_reservation_into at the upload or the slot that is about to be filled), so the
// reservation is a buffer of the job and not a hoard beside it; total() bills it in the term that prices that
// buffer -- vae_peak for a decode plane, dit_activations for a loop plane, resident_weights for a weight
// upload or a slot -- never as an eighth term. The two weight-object arms are the pair that is priced as an
// allocation and handed as an observation (their bytes are ranges of the slot's Buf), and they are the pair
// this term's review round added: the reservation's ceiling now covers them, so an artifact that stores a
// weight object wider than the peak the admission booked is refused at the site that writes it, in the job's
// first second, and not in the driver's allocator 17 minutes in.
//
// THE CORRECTION THIS ROUND HAD TO MAKE, stated where a reader would otherwise be misled by the paragraph it
// replaces: `resident` used to feed the account's weight term ONLY, and the header said the peak was "an
// activation question", so a caller with no inventory "gets the same bytes". That was wrong in the direction
// that kills jobs -- the job's largest single allocation is not always an activation. At the 256 floor it is a
// block slot (block_slot_bytes, 218,194,432 bytes on the shipped shape) or a resident top-level operand
// (dit_top_level_max_object_bytes, 134,217,728), and both are weight bytes that live in the ledger the caller
// carries. So:
//   * the two figures a CUDA caller needs for the weight arms are on the request's ResidentLedger, and a
//     caller that leaves them zero prices no weight arm; the lane then OBSERVES the upload it makes and
//     refuses the job at the site (PeakReservation::require_accounted), which is a refusal in the job's first
//     second rather than a silent over-allocation. predicted_peak_bytes_for fills them from the binding it is
//     handed, so the CUDA suites that drive the pipeline directly keep working and keep being gated;
//   * the top-level arm needs nothing from the caller, because its nine shapes are the dims' own and bind_dit
//     refuses an artifact that stores any of them otherwise (dit_top_level_max_object_bytes).
// Every arm of the derivation remains an upper bound on the allocation it names, exactly as the terms above
// are, and tests/test_image_device_need.cpp pins the whole list -- the certified row at 768 and, since this
// round, the 256 floor, where the widest buffer of the job is one it uploads.
[[nodiscard]] constexpr std::uint64_t image_device_predicted_peak(
    const ImageDeviceNeedRequest& req) noexcept {
    return image_device_need(req).predicted_peak;
}

// THE CLAIM MACHINE for the committed reservation (Task 3, fix round 2). The lifecycle of the bytes
// image_device_predicted_peak prices is here, as pure arithmetic with no CUDA type in it, so the host suite
// can drive the handover the pipeline performs on the card: tests/test_image_device_need.cpp calls
// reserve/take/observe/require_accounted in the order the job and its sites do, and the CUDA cert
// (tests/models/qwen_image/test_image_need_ledger_real.cu) checks the claim the real job left. The pipeline
// is the only production consumer (image_pipeline.cu): run_image_job takes the bytes at its drot site and
// calls reserve(), VaeGraph hands every plane of the decode through observe() and take() in its alloc, and
// VaeGraph::require_peak_reservation_accounted() is require_accounted() below.
//
// The contract, in the words the review rounds ruled it with:
//   * ONE claim. The first allocation of EXACTLY the reserved size is served from the job's own plane, so the
//     job's largest single allocation is a buffer a stage writes and reads, billed once by the term that
//     prices it, and not a hoard beside the work that nothing reads.
//   * The guard is the under-bill, refused at the site: a site that asks for MORE bytes than the admission
//     booked means a ledger arm drifted under the buffer it prices, and the lane would ask the driver for
//     bytes nobody reserved -- the deployed 2048x2048 draw's death, 1043 s in, on exactly that plane.
//   * An UNCLAIMED reservation with nothing above it is not a failure and must not be refused: the peak is
//     the max over the whole job, so on a row whose winning arm the served sites cannot reach, every plane
//     handed here is SMALLER than the bytes offered, and the job's scope frees them. Refusing that row would
//     kill a job the admission priced correctly.
struct PeakReservation {
    void*         plane       = nullptr;  // the job's buffer holding the bytes: the caller owns them until a
                                          // site claims them; after a decode claim the graph owns them and
                                          // retires them with that stage's planes (image_pipeline.cu,
                                          // VaeGraph::alloc), after a loop claim the job's scope frees them
    std::size_t   bytes       = 0;        // the reservation, as the caller took it (ImageDeviceNeed::predicted_peak)
    std::size_t   largest_alloc = 0;      // the widest single allocation handed to this machine
    bool          claimed     = false;    // a site was served from `plane`
    PeakClaimSite claim_site  = PeakClaimSite::kNone;  // which one, published for the CUDA cert
    // The Buf that HOLDS the reservation, type-erased so this machine stays free of any CUDA type (the host
    // suite drives the whole handover with nothing but these fields -- tests/test_image_device_need.cpp). Set
    // by the reserve() overload the pipeline calls, cleared by whoever takes ownership. A site that wins the
    // claim MOVES out of it, so the job never owns the bytes twice and never frees them under the site that
    // took them: image_device_util.h's claim_reservation_into is the only reader, and it refuses a claim with
    // no owner rather than serving bytes from a buffer nobody can free.
    void*         owned       = nullptr;

    // The job took the bytes (image_pipeline.cu, at the drot site, before the first DiT step) and names the
    // buffer that holds them up to this call. `p` and `n` must stay valid until a site takes them or the job's
    // scope ends. After a DECODE claim the graph owns `p` (VaeGraph::alloc moves the caller's Buf into its
    // scratch and retires the plane with that stage), so the caller must not free it; after a LOOP claim the
    // caller's Buf still owns it and the job's scope frees it, because the loop's planes live to the return;
    // after an UPLOAD claim (a weight operand or a block slot) the site owns it and frees it the way the
    // buffer it became is freed -- by the Buf's own RAII, at the scope that uploaded it.
    void reserve(void* p, std::size_t n) {
        plane       = p;
        bytes       = n;
        largest_alloc = 0;
        claimed     = false;
        claim_site  = PeakClaimSite::kNone;
        owned       = nullptr;
    }

    // The job's own buffer, named: `buf` must already hold exactly `n` bytes (the pipeline allocates it at the
    // figure the admission booked, at its drot site) and must outlive every site that can be served. This is
    // the overload run_image_job calls; the host suite calls the (void*, size_t) one above, where there is no
    // allocation to hand over and only the arithmetic of the claim is under test.
    template <class BufT>
    void reserve(BufT& buf, std::size_t n) {
        reserve(buf.d, n);
        owned = &buf;
    }

    // The ONE claim: the first allocation of exactly the reserved size is served from the job's plane. The
    // sites are the ledger's five handable arms -- the DiT loop's widest plane, the decode graph's planes, one
    // resident top-level weight upload, one CopyLane block slot, one operand the decode graph uploads -- and a
    // claim by one excludes the other four, which is what keeps the max a single buffer. A site asks for the
    // byte count ITS allocation hands Buf::alloc, so equality is the ledger's claim that this allocation is the
    // widest one of the job, and the cert's claim that the reservation went where the price was for.
    //
    // kBlockObject is not one of those five, and is refused here on purpose (the whole-branch review's
    // finding in this machine). One role of a streamed block is priced as an allocation and handed as an
    // OBSERVATION: the lane lays it into [offset, offset + dev_bytes) of a slot (image_device_util.h's
    // upload_block_async), so the allocation that owns those bytes is the slot, and the slot's claim is the
    // kBlockSlot arm above. The streaming site says exactly that -- it hands the plan's per-role stride to
    // observe() beside lane.start and asks for nothing (image_pipeline.cu, the block-streaming scope). A
    // claim from a range would move the job's reserved buffer into bytes nobody allocated as a buffer, and
    // leave the slot that DOES exist allocated beside a reservation it no longer has to fit: the under-bill
    // class, arriving from the other side. Refusing the site is the contract the arm list, the site and
    // tests/test_image_device_need.cpp (the observed-never-claimed pair) all already state; the size test
    // below hid it, because a role is narrower than the slot its row reserves, and the pair's own arm test
    // makes the two equal -- which is the row that shows the refusal is load-bearing and not a formality.
    void* take(std::size_t n, PeakClaimSite site) {
        if (site == PeakClaimSite::kBlockObject) { return nullptr; }
        if (plane != nullptr && !claimed && bytes != 0 && n == bytes) {
            claimed    = true;
            claim_site = site;
            return plane;
        }
        return nullptr;
    }

    // Every allocation the reservation is an upper bound on, claimed or not. EVERY site that can be served
    // calls this before it allocates -- the loop's planes, the decode graph's planes (VaeGraph::alloc), and
    // now the weight sites through image_device_util.h's claim_reservation_into, which observes the size it is
    // about to hand Buf::alloc whether or not the claim then lands. Without that, an upload over the
    // reservation is invisible: the guard that exists to refuse "a buffer the driver was asked for that nobody
    // booked" would simply never be told the buffer existed, which is the half of the review's Important 2
    // that arming the peak alone does not fix.
    void observe(std::size_t n) { if (n > largest_alloc) { largest_alloc = n; } }

    // Called once, after every site that can be served has allocated. THE UNDER-BILL REFUSAL, and it runs on
    // every row that carries a reservation: the reservation is an UPPER bound on every buffer handed here, so a
    // buffer above it means the ledger's peak arm fell under the site it prices and the lane would ask the
    // driver for bytes nobody reserved -- the deployed 2048x2048 draw's death, 1043 s in, on exactly that plane.
    //
    // It is tested WHETHER OR NOT the claim was taken (fix round 2, Open 1). The certified rows are the CLAIMED
    // case -- the reservation is the size of the plane the decode writes, and the loop's site claims it on a
    // floor canvas with a long joint sequence -- so a guard that returned early once the bytes had been handed
    // out was a guard that never ran in production: tests/test_image_device_need.cpp drove exactly that shape
    // and saw nothing refused. The row with no reservation to account for is bytes == 0 (the reference encoder's
    // graph, which is offered none; run_image_job refuses a zero peak before it allocates anything).
    //
    // An UNCLAIMED reservation with nothing above it is NOT a failure and is not refused: the peak is the max
    // over the whole job, so on a row whose winning arm has a handover that it did not need (the paragraph at
    // predicted_peak) every buffer handed here is SMALLER than the bytes offered, nothing takes them, and the
    // job's scope frees them. Refusing that row would kill a job the admission priced correctly, for a reason
    // that has nothing to do with the site. That the CERTIFIED rows are the claimed case is what
    // tests/test_image_device_need.cpp pins, from the shipped topology, on every row of the certified family.
    //
    // What this rule CANNOT survive is a winning arm with no site at all: the job would allocate the peak as a
    // buffer no term of total() bills, an under-bill of the whole peak, the deployed death's shape. The header
    // argues that away in words (every arm with no handover is a strict fraction of the loop plane at the same
    // s_max: sD 1/3, rope 1/96 (256 bytes a row against the loop plane's 24,576), velocity 1/192, layout
    // 1/6144, d_mod 65,536 B, d_tproj 1,024 B, and the final_planes tail arm, which is final_channels * H * W
    // * 2 against the 288-channel up-stage plane that always beats it while out_channels is 4 -- the value
    // check_vae_topology pins), and an
    // argument is not a gate, so the sweep in tests/test_image_device_need.cpp
    // (test_every_peak_winner_has_a_site) asserts predicted_peak_site != kNone over every certified canvas with
    // its reference and CFG variants plus the loop-winner rows. An arm that becomes the winner without gaining
    // a site fails THAT suite, not a production job.
    //
    // Called at BOTH sites, in the first second of each: the loop's planes from image_pipeline.cu (fix round 3,
    // Open B, immediately after the three sMlp allocs and before the step loop) and the decode's planes from
    // VaeGraph::require_peak_reservation_accounted() before the graph runs.
    void require_accounted() const {
        if (bytes == 0) { return; }  // no reservation on this route
        if (largest_alloc > bytes) {
            throw std::runtime_error(
                "image peak reservation: a site asked for " + std::to_string(largest_alloc) +
                " bytes, above the " + std::to_string(bytes) +
                " bytes the admission booked as this job's largest single allocation: the ledger's peak arm "
                "is under the site it prices, and the lane would ask the driver for bytes nobody reserved");
        }
    }
};

// The serving layer calls this BEFORE it prices a job and refuses on its words. It returns
// std::optional<std::string> rather than std::expected because this header is compiled by translation
// units pinned to C++20 (src/serve builds with -std:c++20, and the CUDA lane too), which is exactly why
// check_vae_topology -- a C++23-only host gate -- lives in a different header. Same stance as that one:
// an admission that cannot name what it is reserving for is refused, not guessed.
//
// image_device_need() itself stays constexpr and noexcept: pure arithmetic that charges what a request
// declares. A request that declares a lane without saying what runs through it has to be stopped at the
// door instead of being billed zero for a lane that then holds live bytes nobody reserved. Each branch
// names the field it refused, because the caller is another engineer fixing an admission, not a client.
[[nodiscard]] inline std::optional<std::string> check_image_device_need_request(
    const ImageDeviceNeedRequest& req) {
    if (req.vision.hidden == 0) {
        // No lane, so nothing may name references to it: a text-to-image job that declares reference
        // planes has lost its lane dimensions somewhere upstream, and pricing it as text-to-image would
        // reserve nothing for a tower that then runs.
        if (req.reference_lanes != 0 || req.reference_patches != 0) {
            return std::string(
                "the request declares " + std::to_string(req.reference_lanes) + " reference lane(s) at " +
                std::to_string(req.reference_patches) +
                " patches but carries no vision lane (vision.hidden == 0), so the reference tower that "
                "will run has nothing reserved for it: hand the request the bound vision lane's shape");
        }
        return std::nullopt;
    }
    if (req.reference_lanes == 0 || req.reference_patches == 0) {
        return std::string(
            "the request declares a vision lane at " + std::to_string(req.vision.hidden) +
            " hidden but no reference plane (reference_lanes == " + std::to_string(req.reference_lanes) +
            ", reference_patches == " + std::to_string(req.reference_patches) +
            "): the tower's live set is sized from the plane it is handed, so the caller must declare the "
            "widest of the reference planes prepare_reference_planes produced, in patches");
    }
    // The same bound run_vision_tower enforces on the count it is handed, checked here too so an
    // admission never reserves for a plane the lane would refuse at run time.
    if (req.reference_patches > kVisionWorstReferencePatches) {
        return std::string("the request declares a reference plane of " +
                           std::to_string(req.reference_patches) +
                           " patches, above the " + std::to_string(kVisionWorstReferencePatches) +
                           " the worst legal reference plane produces and the ceiling the vision "
                           "tower itself refuses");
    }
    return std::nullopt;
}

} // namespace infernix::models::qwen_image

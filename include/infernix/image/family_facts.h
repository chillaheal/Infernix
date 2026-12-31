#pragma once

// The records the picture seam speaks by value. The image layer's PreparedJob and FamilyArtifactFacts
// (infernix/image/job_types.h) carry these, and the serving route -- which reaches a model only through
// the public Engine and may not include models at all (docs/maintainer/engine-architecture.md, "Source
// layering") -- reads a job's price off them. So they are the SEAM's data contract and live in the seam's
// header root: plain data, std-only, C++20-visible (the CUDA lane compiles them at its own standard, and
// the lane's readers/binders, which are the only producers, stay in the model layer that fills them).
//
// Ownership stays where the arithmetic is: read_dit_dims, read_vae_topology, check_vae_topology,
// bind_image_vae, bind_image_vision and compute_resident_ledger live in src/models/qwen_image and are the
// only producers of every field below. What moved is the declaration of the SHAPE, not the code that
// derives it, so the price a family computes and the bytes the job takes are still read off one object and
// cannot drift apart. A family that changes its geometry changes this contract, and the seam gate names
// the file when it does.

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

namespace infernix::image {

// ---- the DiT, the VAE decoder chain and the resident inventory -------------------------------------
// (models/qwen_image/image_weights.h, models/qwen_image/artifact_constants.h)

// The DiT architecture dimensions, derived from the artifact's "dit" component config with the
// recipe's own expressions.
struct DiTDims {
    std::uint32_t layers  = 0;
    std::uint32_t heads   = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t hidden  = 0; // heads * head_dim
    std::uint32_t intermediate = 0; // hidden * mlp_ratio
    std::uint32_t image_in  = 0; // in_channels * patch_size^2 (dit/img_in columns)
    std::uint32_t image_out = 0; // out_channels * patch_size^2 (dit/proj_out rows)
    std::uint32_t context_in = 0;
    float eps = 0.0F;
};

// One stage of the artifact's VAE decoder chain, as the binding builds it from the artifact's own
// "vae" component config and as BOTH of its consumers read it: image_pipeline.cu runs these channel
// widths and image_device_need.h charges for exactly the same ones. There is no second copy -- the
// header array and the two channel literals this record replaced are gone, and an artifact that
// declares a chain this build does not run is refused by read_vae_topology rather than drawn with
// another family's geometry.
struct VaeStage {
    std::uint32_t channels_in  = 0; // the channels the bound conv takes in
    std::uint32_t channels_out = 0; // ... and the ones it writes out
    // The code's live-buffer inventory at this stage, in whole [channels_out, side, side] planes: the
    // count is read off image_pipeline.cu, not off the artifact, because it is what THIS build
    // allocates. `att` keeps the qkv buffer (3C), its attention output (C) and the still-live input
    // (C) at the spatial_attn call (:207-222); `dup_up` holds the upsampled input, the duplicated
    // shortcut and the conv output at the DOUBLED resolution (:252-264); `dresnet` holds its input,
    // shortcut and two conv outputs (:161-192). A stage whose inventory changes changes the ledger's
    // peak with it, which is why the number lives with the stage instead of beside it.
    std::uint32_t planes       = 0;
    bool doubles_side          = false; // the stage works at the doubled side after its upsample

    friend bool operator==(const VaeStage&, const VaeStage&) = default;
};

// The image route's decoder geometry, read FROM the artifact's "vae" component config by
// read_vae_topology and verified against every bound decoder weight by check_vae_topology
// (src/models/qwen_image/image_weights.cpp) before the binding returns. Zero in any field means NEVER
// READ: the only producer is read_vae_topology (plus the code-owned calibration the family's binding
// stamps below), and an image job refuses an unread set before it allocates anything.
//
// Nothing here may fall back to a compiled value: an artifact that says nothing about its decoder must
// not be decoded with the decoder of another family, and the ledger must not reserve bytes for planes
// the graph never allocates. The shipped family's values -- the 1152-channel deepest level halving to
// 144, the 64-wide latent, the 16x downscale, the 64 per-channel statistics -- are what the live
// artifact declares and what tests/convert/fixtures/qwen_image_vae_config.json carries; the guards read
// them through this reader rather than pinning them here.
struct VaeTopology {
    std::uint32_t latent_channels   = 0; // the artifact's z_dim: the latent plane the DiT's image_in is
    std::uint32_t spatial_downscale = 0; // the artifact's scale_factor_spatial: pixels per latent row
    VaeStage mid_stage{};                // the deepest level: two resnets and one attention, no doubling
    std::vector<VaeStage> up_stages;     // the decoder's up blocks, deepest first: the graph AND the ledger
    std::uint32_t final_channels    = 0; // the last stage's width plus the artifact's out_channels
    std::uint32_t denorm_elements   = 0; // the per-channel latent mean/std the route normalizes with
    // The bytes this build holds resident for the decode, COMPUTED: the device footprint of the decoder
    // operands the binding bound, read off their stored geometries. read_vae_topology leaves it zero --
    // only the binding can answer for the bytes of objects it has bound -- and bind_image_vae stamps the
    // computed figure once the roles exist; check_vae_topology refuses a topology that never got the
    // stamp, because an admission decision taken from a zero allowance would refuse nothing at all.
    // It is the decoder's half of the resident inventory, and the ledger's vae_decoder_bytes field is the
    // same function over the same references (image_weights.h: bound_decoder_device_bytes).
    std::uint64_t weight_resident_bytes = 0;

    friend bool operator==(const VaeTopology&, const VaeTopology&) = default;
};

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

// Every byte the image job holds resident on the card, as ONE record the binder fills: the account is
// read once, by the admission that prices the job and by the lane that runs it. It is a product of the
// binding, not of the artifact alone -- the bytes are the ones the loader bound -- so the ledger names
// the binding that produced it. No field of it is a constant, no field of it is a default, and no field
// of it is a sum the header computes: every figure is the binder's own measurement of its own objects,
// one, the binder is what fills it, and an inventory the producer cannot name is an inventory nobody
// took. Every field is plain data so the CUDA lane, pinned to C++20, reads it the same way.
//
// Each field is the sum, over the named bound references, of
// object_device_bytes(object_geom(reader.geometry(part.object))) (image_device_util.h:466-500) -- the
// bytes the DEVICE holds the object in, which for a RowScale FP8 role is [codes][one BF16 scale per
// row] and not its stored size. No container walk, no re-read, no format guessed: the references are
// the ones DiTWeights / VaeWeights / TextTowerWeights already hold, in the order the pipeline uploads
// them, so the account and the upload cannot be two different lists.
//
// block_slot_bytes is ONE block's nine roles, because the route streams blocks and keeps exactly
// kImageResidentBlocks slots resident (image_device_need.h); the ledger multiplies it, this never does.
// text_tower_bytes is the whole tower's per-layer roles TIMES ONE LAYER: text_tower.cu streams one
// layer's 11 Uploadeds at a time, so the lane is resident for a layer, not for 36 of them, and the
// embedding table (which the tower dequantizes once and keeps) is counted on its own.
struct ResidentLedger {
    std::uint64_t dit_top_level_bytes = 0; // the eight resident Uploaded + d_tnorm
    std::uint64_t block_slot_bytes    = 0; // ONE block's nine roles as the device holds them
    std::uint64_t vae_decoder_bytes   = 0; // every bound decoder operand
    std::uint64_t vae_encoder_bytes   = 0; // every bound encoder operand (#75)
    std::uint64_t text_tower_bytes    = 0; // every bound prompt-tower operand (one layer live)
    std::uint64_t unmodeled_bytes     = 0; // the measured residual, one stamp
    // ---- PEAK BOUNDS, not billing: the widest SINGLE Buf this group uploads ----
    //
    // These fields are NOT part of total() or inventory_bytes(), and must never join them. The sums above
    // bill every byte the job holds; a job that holds them still asks the DRIVER for them ONE BUF AT A TIME
    // (upload_streamed allocates one Buf per Uploaded, image_device_util.h), and the admission's committed
    // reservation is the largest SINGLE allocation of that scope. So the peak needs a max where the account
    // needs a sum, and the two must come from the same enumeration of the same bound references -- which is
    // why this is a field the binder fills rather than a figure the ledger re-derives somewhere else.
    //
    // The top-level group needs no field: its nine shapes are refused at bind time unless they are exactly
    // the dims' own (bind_dit's take() checks every stored shape against the derived one), so the ledger
    // states that max as the closed form dit_top_level_max_object_bytes(dims) beside image_block_bytes, and
    // the artifact-backed suite checks it against the bound objects. A block slot needs none either: the
    // CopyLane allocates a whole slot as one Buf, so block_slot_bytes IS its single allocation. What is left
    // is the decoder's operand set, whose roles the topology declares and the container stores: the widest
    // single one of them is the figure below, computed by the same call that produces vae_decoder_bytes.
    std::uint64_t vae_decoder_max_operand_bytes = 0; // the widest single operand the decode graph uploads
    //
    // THE BINDER'S OWN WEIGHT OBJECTS, the pair the review of this term's Important 2 named as absent from the
    // peak's arm list. Both are read off DiTWeights just above (max_object_bytes / max_block_object_bytes),
    // where bind_dit's take() folds the STREAMED bound of every reference it resolves: over the nine resident
    // top-level roles into the first, and separately over ONE block's nine roles into the second (one block is
    // resident at a time, so that figure is a single object's bytes and never a slot's sum). They are STORED
    // object bytes, which for the two representations this lane uploads -- contiguous BF16, and RowScale FP8
    // held as [codes][one BF16 scale per row] -- are the same bytes Buf::alloc is handed. That equality is not
    // assumed: compute_resident_ledger cross-checks each figure against the device bytes of the same bound
    // references and refuses the artifact the moment an object the site allocates is wider than the figure the
    // peak prices it at, the direction that would leave a buffer above the reservation.
    //
    // The paragraph above says the top-level group "needs no field" and a slot "needs none either", and both
    // statements are about the figures they name: dit_top_level_max_object_bytes is the closed form over the
    // nine shapes bind_dit refuses any other of, and block_slot_bytes IS one slot's single allocation. Neither
    // is the binder's own high-water mark -- the closed form cannot see an object the top-level list does not
    // enumerate, and a slot is nine objects, not the widest of them. These two fields are that figure, filled
    // by the binder, read by the peak's two newest arms (image_device_need.h, PeakClaimSite::kWeightObject and
    // kBlockObject), and they join NEITHER total() NOR inventory_bytes() for the reason the block above gives:
    // every byte in them is already billed, in full, by the sums above.
    std::uint64_t dit_max_object_bytes = 0;       // DiTWeights::max_object_bytes, the binder's widest object
    std::uint64_t dit_max_block_object_bytes = 0; // one block's widest single role, from the same fold
    // constexpr: image_device_need() is constexpr and calls this, and the ledger stays evaluable in a
    // constant expression (a static_assert over a request is how the lane checks its own arithmetic).
    [[nodiscard]] constexpr std::uint64_t total() const noexcept {
        return dit_top_level_bytes + block_slot_bytes + vae_decoder_bytes + vae_encoder_bytes +
               text_tower_bytes + unmodeled_bytes;
    }
    // What the job holds resident ONCE: everything above except the block slot, which is per-slot and
    // billed blocks_resident times by the ledger. This is the field the resident term is built from.
    //
    // The distinction is not pedantry, it is the billing: a slot is not one thing the job holds, it is
    // kImageResidentBlocks things, and a route that double-buffers pays for two. Folding a single slot
    // into total() and multiplying blocks on top of that bills a two-slot route for three slots -- 208
    // MiB of admission the card never spends, on the shipped shape -- which is the same class of error
    // as not billing the scale planes at all, in the other direction. tests/test_image_device_need.cpp
    // walks every field of the inventory, one at a time, from a zero-filled base, and asserts a declared
    // byte moves the admission by exactly one byte: that is what keeps these two accounts honest.
    [[nodiscard]] constexpr std::uint64_t inventory_bytes() const noexcept {
        return total() - block_slot_bytes;
    }
};

// ---- the vision lane's geometry and its conditioned picture rows -----------------------------------
// (models/qwen_image/image_weights.h, models/qwen_image/text_tower.h)

// The Qwen3-VL vision tower's geometry, derived from the artifact's "text" component config's
// "vision_config" with the converter's own expressions (tools/convert/qwen_image.py::_build_vision).
// Read here rather than through models/qwen3_5/config.cpp: that parser requires the LLM route's
// member set and rejects the members this architecture carries (out_hidden_size,
// deepstack_visual_indexes), and its merger width is taken from a TextConfig the image route has.
struct VisionDims {
    std::uint32_t depth        = 0;
    std::uint32_t hidden       = 0;
    std::uint32_t intermediate = 0;
    std::uint32_t heads        = 0;
    std::uint32_t head_dim     = 0; // hidden / heads
    std::uint32_t patch        = 0;
    std::uint32_t temporal     = 0;
    std::uint32_t merge        = 0; // spatial_merge_size
    std::uint32_t position_rows = 0; // num_position_embeddings
    std::uint32_t position_grid_side = 0; // sqrt(position_rows)
    std::uint32_t out_hidden   = 0; // the merger's output width (the text tower's hidden)
    std::uint32_t patch_width  = 0; // 3 * temporal * patch * patch (vision/patch_embedding columns)
    std::uint32_t merger_width = 0; // merge^2 * hidden (the deepstack LayerNorm's width)
    // vision_config.deepstack_visual_indexes: the zero-based vision block AFTER which that block's
    // hidden states are tapped and pushed through deepstack merger #index. Empty == no taps.
    std::vector<std::uint32_t> deepstack_indexes;
};

// The image side of one conditioned prompt, normally filled straight from a VisionTowerOutput:
// `merger_rows` replaces the embedding rows at the pad tokens (in pad order), and `deepstack_rows[i]`
// is ADDED to the hidden rows at those same tokens after decoder layer i -- the reference adds the
// deepstack embeds to text decoder layers 0..len-1 by list position, not by the vision tap index
// (diffusers-reference modeling_qwen3_vl.py:847-852). An empty `deepstack_rows` is the ablated
// forward (the M2 comparison's zeroed-adds variant), not an error.
struct ConditionedVision {
    std::vector<std::uint16_t> merger_rows;                  // [pad_count * hidden] BF16 bits
    std::vector<std::vector<std::uint16_t>> deepstack_rows;  // each [pad_count * hidden] BF16 bits
    // M-RoPE needs the picture's geometry: each maximal run of pad tokens is ONE image, whose PRE-merge
    // patch grid (t, h, w) -- the same numbers as VisionItemGeometry, in patch units -- fixes the three
    // rotary axes of those rows. Grids are in pad order; a run with no grid behind it throws.
    std::vector<std::array<int, 3>> grids;
    std::uint32_t merge = 2U; // vision_config.spatial_merge_size
};

} // namespace infernix::image

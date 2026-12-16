#pragma once

// Host-side binding of the Qwen-Image-2.1 image job's weights from a production .infernix artifact.
// The logical parameter names, shapes and representations are the converter recipe's contract
// (tools/convert/qwen_image.py): the recipe's header makes those names the operand authority the
// loader binds to, and it derives every shape from the artifact's own component config. All
// parameters bind at Residency::Streamed -- the weights stay in the artifact's files and an image
// job reads each object through bounded staging (peak == one object) and uploads it into the VRAM
// its interlude yielded; nothing weight-sized is materialized up front.
//
// This binding IS the loader gate: a missing binding, a shape that differs from the Binding
// coverage, or a representation that differs from the recipe's (the 17 quantized roles are FP8 E4M3
// row-scaled, everything else direct BF16) throws artifact::ArtifactError when the plan is built --
// before any quiesce, yield or device work.

#include "artifact/binder.h"
#include "models/qwen_image/artifact_constants.h"

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace infernix::models::qwen_image {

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

struct TextTowerDims {
    std::uint32_t layers  = 0;
    std::uint32_t hidden  = 0;
    std::uint32_t heads   = 0;
    std::uint32_t kv_heads = 0;
    std::uint32_t head_dim = 0;
    std::uint32_t intermediate = 0;
    std::uint32_t vocab   = 0;
    float rope_theta = 0.0F;
    float eps        = 0.0F; // rms_norm_eps
    // text_config.rope_scaling, read from the artifact and never defaulted: the M-RoPE axis split (T, H,
    // W pair counts over the head's head_dim/2 pairs) and whether pairs are assigned to axes by the
    // interleaved walk (pair i -> axis i % 3) that the tower's rotation kernel implements. A tower whose
    // rotation the engine cannot describe from its own config is a tower that must not run --
    // text_tower.cu's checked_dims refuses these fields when they are absent or do not describe the
    // head, which is what "fail closed" means here.
    std::array<std::uint32_t, 3> mrope_section{};
    bool mrope_interleaved = false;
};

// One streamed reference per DiT-block role (the seven recipe-quantized linears plus the two
// BF16 QK norms the qualified block forward consumes).
struct DiTBlockWeights {
    artifact::ParameterReference q, k, v, attention_output, query_norm, key_norm;
    artifact::ParameterReference mlp_gate, mlp_up, mlp_down;
};

struct DiTWeights {
    DiTDims dims;
    // The denoise schedule's constants, read from the artifact's "scheduler" component by
    // read_scheduler_config while the plan is being built. An artifact that cannot express the
    // supported FlowMatchEulerDiscrete scheme never gets here: bind_dit refuses it, so a zero set
    // (NEVER READ) cannot reach a job. docs/maintainer/qwen-image-2-1-variables.md.
    SchedulerConstants scheduler;
    // The three rope axes the joint sequence is rotated on, read from the artifact's own "dit"
    // component config by read_dit_rope_axes: the checkpoint's transformer/config.json declares them
    // (the shipped architecture {16, 56, 56} over a 128-wide head) and the rope emitter sizes every row
    // from them. An artifact whose axes do not describe a scheme this build rotates never gets here --
    // bind_dit refuses it -- so a zero set (NEVER READ) cannot reach a job. The rotary BASE is not here:
    // rope.h's kQwenImageRopeTheta is a pipeline implementation default the artifact is never asked to
    // declare, and an artifact that does declare a "rope_theta" is refused by the same reader unless it
    // agrees with that constant (verified, never adopted).
    DitRopeAxes rope{};
    artifact::ParameterReference img_in, proj_out, modulation, norm_out;
    artifact::ParameterReference txt_in_in, txt_in_out, txt_in_norm;
    artifact::ParameterReference time_linear_1, time_linear_2;
    std::vector<DiTBlockWeights> blocks;
    // Streaming bounds of the plan: the largest single object any demand addresses.
    std::uint64_t max_object_bytes       = 0;
    std::uint64_t max_block_object_bytes = 0; // one block's nine roles (one block resident at a time)
};

struct TextTowerWeights {
    TextTowerDims dims;
    artifact::ParameterReference embed_tokens, final_norm;
    struct Layer {
        artifact::ParameterReference input_norm, post_attention_norm;
        artifact::ParameterReference q, k, v, query_norm, key_norm, attention_output;
        artifact::ParameterReference mlp_gate, mlp_up, mlp_down;
    };
    std::vector<Layer> layers;
    std::uint64_t max_object_bytes = 0;
};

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

// One vision encoder block: the two LayerNorms, the three QKV roles the converter split out of the
// fused source row band (each with its own bias slice), the attention projection and the MLP.
struct VisionBlockWeights {
    artifact::ParameterReference norm1_weight, norm1_bias, norm2_weight, norm2_bias;
    artifact::ParameterReference q, q_bias, k, k_bias, v, v_bias;
    artifact::ParameterReference attention_output, attention_output_bias;
    artifact::ParameterReference fc1, fc1_bias, fc2, fc2_bias;
};

// One Qwen3VLVisionPatchMerger: LayerNorm, fc1 + bias, exact GELU, fc2 + bias. The LayerNorm's width
// is the difference between the two variants -- the main merger normalizes the pre-merge hidden
// (hidden), a deepstack merger the merged row (merger_width); both keep fc1 at merger_width and fc2
// at out_hidden. Qwen3VLVisionPatchMerger.forward normalizes the merged view only when its
// use_postshuffle_norm is set, so which of the two widths applies follows from the width itself.
struct VisionMergerWeights {
    artifact::ParameterReference norm_weight, norm_bias, fc1, fc1_bias, fc2, fc2_bias;
};

struct VisionWeights {
    VisionDims dims;
    artifact::ParameterReference patch_embedding, patch_embedding_bias, position_embedding;
    std::vector<VisionBlockWeights> blocks;
    VisionMergerWeights merger;                 // norm width == dims.hidden
    std::vector<VisionMergerWeights> deepstack; // norm width == dims.merger_width, one per index
    std::uint64_t max_object_bytes = 0;
};

// The time embedder's input width: 2 x 128 sinusoidal widths, the recipe's fixed input. Declared here,
// beside the binding that demands the operand at it, because the resident ledger prices
// dit/time_embed/linear_1 from it and the ledger's independent account reads it from here -- the value
// is the recipe's, and it is stated once in the build.
inline constexpr std::uint64_t kTimeEmbedInputDim = 256;

// The one resident figure the artifact cannot answer for.
//
// Everything else the lane keeps on the device for the job's lifetime is a bound object with a stored
// geometry, and is computed from it (compute_resident_ledger below, and ResidentLedger in
// image_device_need.h for what each field means and why the binder, not the ledger, owns it). What has
// no object to read is the residue of THIS build's runtime: the LLM's weights being restored over the
// top of the job when the interlude ends, and the bytes the cudaMallocAsync pool keeps reserved after a
// free so the next allocation does not pay for one. Neither is in the container, so neither is
// derivable; an over-estimated need refuses a job that might have run, an under-estimated one OOMs it.
//
// HOW THIS NUMBER WAS SET, and it is the only number in the resident account that is not the artifact's.
// It is the retired 3072 MiB weight-resident calibration this constant replaces -- set 2026-11-08 from the
// stage bench (image-spike/stage_bench_A_full_overlap.err.log) and the ledger qualification
// (tests/models/qwen_image/test_image_need_ledger_real.cu), last re-certified by 8dc9c63 -- LESS the four
// computed fields as the shipped artifact's binding reports them. Measured 2026-11-29 by
// tests/models/qwen_image/test_image_resident_ledger.cpp on
// models/Qwen-Image-2.1-FP8-v5.infernix (16,620,722,944 bytes), which prints all of them on every run:
//
//   dit_top_level_bytes   T =   238,051,328   (227 MiB)
//   vae_decoder_bytes     D =   506,140,968   (482 MiB)
//   vae_encoder_bytes     E =   155,833,408   (148 MiB)
//   text_tower_bytes      W =   815,674,624   (777 MiB)
//   -------------------------------------------------
//   T + D + E + W         = 1,715,700,328   (1,636 MiB)
//   3072 MiB              = 3,221,225,472
//   the difference        = 1,505,525,144   <-- the literal below
//
// The block slot is deliberately NOT subtracted: the ledger bills it kImageResidentBlocks times
// (image_device_need.h), so it is not part of what this stamp stands for. Subtracting it would take the
// resident term from the certified 3072 MiB + 2 slots down to 3072 MiB + 1 -- 208 MiB of admission
// vanishing because two places each counted a slot once too often.
//
// The subtraction is what makes this change admissible at all: the resident term the certified rows were
// qualified against stays byte-for-byte where it was, and the pieces of it become accounted. The only
// movement this task introduces is the +180,224 bytes the two slots' RowScale scale planes are worth --
// the ledger under-billed those, and now it does not. Nothing here was tuned to a new peak: the cert that
// drives that is task 5's single free-card window, and the 512 MiB interlude floor the old calibration
// left headroom for is still inside this number.
//
// It is NOT slack to spend. Raising it is the cheap way to make a cert pass, and the cert's rows are the
// check on it; the artifact test is the check that it is not quietly doing the artifact's work. Stamped
// once, here, and never at a call site.
inline constexpr std::uint64_t kImageResidentUnmodeledBytes = 1505525144ULL;

// The named VAE-decoder parameters the production decode route consumes, keyed by their artifact binding
// names ("vae/..." -- the recipe maps every VAE source tensor one-to-one as a direct BF16 parameter, so
// the source key IS the contract), together with the decoder geometry the artifact declared them under.
// The decode walks a fixed chain: every operand it needs is a key here, bound at the shape the topology
// says it has, and a role the artifact no longer stores throws at bind time, not mid-decode. The
// topology is the ONE copy of the channel widths in the build: the CUDA decode graph reads it off this
// object (image_pipeline.cu) and the VRAM ledger charges for exactly the same fields
// (image_device_need.h), so nothing in the tree keeps a second literal of a width this artifact owns.
struct VaeWeights {
    VaeTopology topology;
    std::map<std::string, artifact::ParameterReference> by_name;
    std::uint64_t max_object_bytes = 0;
};

// The VAE per-channel latent denormalization pair (docs/maintainer/qwen-image-2-1-variables.md
// "Fixed model constants"): the artifact's "vae" component config carries the recipe's stored
// arrays; resolution-independent, read once and never a per-job input.
struct VaeDenorm {
    std::vector<float> mean; // [image_in]
    std::vector<float> std;  // [image_in]
};

// Read the denormalization pair from the artifact's "vae" component config. A missing key, a non-array
// value, a non-number entry or a length mismatch throws artifact::ArtifactError -- including a pair whose
// length disagrees with the bound topology's denorm_elements, which is the artifact-owned latent width
// read_vae_topology verified against the checkpoint's own "z_dim": the statistics and the latent plane are
// one declaration, and the caller passes the topology the SAME binding produced (never a defaulted one),
// so the route can never denormalize a plane against a pair the artifact did not describe.
[[nodiscard]] VaeDenorm read_vae_denorm(artifact::Binder& binder, const VaeTopology& topology);

// What the lane keeps on the device for the whole job, counted from the geometry of every object the
// binding bound. The VRAM ledger (image_device_need.h) bills this; the binder is its only producer.
//
// It lives here, beside the producer, and not in the ledger header: the ledger header includes this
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

// The #75 reference/edit encode chain's named operands: the encoder + quant_conv the route binds at
// this build's own channel table. It is a table, and it is the ONLY copy of it -- bind_image_vae binds
// exactly these roles, and the resident ledger bills exactly these bytes -- so the encode chain the
// serve runs and the admission that pays for it cannot be two lists that learned to disagree. The
// channel widths stay compiled literals, and the RETAINED COMPILED LITERAL marker that discloses that
// sits with the table's definition (image_weights.cpp), where the widths are written.
struct VaeEncoderOperand {
    std::string name;
    artifact::Shape shape;
};
[[nodiscard]] std::vector<VaeEncoderOperand> vae_encoder_operands();

// The device bytes every operand above occupies: all of them are direct BF16, so a stored object is
// uploaded as-is. One derivation, read by the binder's ledger and by the suite that prices a job.
[[nodiscard]] std::uint64_t vae_encoder_resident_bytes();

// The decoder's resident bytes from its declared topology alone -- the same operand table bind_image_vae
// binds its roles from, all direct BF16, so a shape's elements times two. It is the container-free twin of
// what the binding computes from the bound objects' geometries, for a host guard that has the artifact's
// committed vae/config.json and no container to open: tests/models/qwen_image/vae_topology_fixture.h
// stamps a topology with it, and the artifact-backed suite pins the two accounts together.
// Throws artifact::ArtifactError on a topology the chain's own rules refuse.
[[nodiscard]] std::uint64_t vae_decoder_resident_bytes(const VaeTopology& topology);

// The WIDEST single operand of that same table -- the largest one Buf the decode graph uploads, not their
// sum. It is the decoder's arm of the committed peak (image_device_need.h, predicted_peak): the graph
// uploads each operand through its own Uploaded (image_pipeline.cu, VaeGraph::d3 / dl), so the lane asks the
// driver for one buffer of this size during the decode, and a reservation priced only over the activation
// planes leaves it unbilled by the peak and invisible to the guard at the site.
//
// The container-free twin of what compute_resident_ledger fills the field with from the bound references:
// one operand table, two customers, the same relationship vae_decoder_resident_bytes has to
// bound_decoder_device_bytes. Every operand is direct BF16 (the same fact that makes the sum an elements
// times two), so a shape's elements times the element width is the bytes its Buf carries.
// Throws artifact::ArtifactError on a topology the chain's own rules refuse.
[[nodiscard]] std::uint64_t vae_decoder_max_operand_bytes(const VaeTopology& topology);

// The resident inventory of a bound image job, computed from the artifact the caller passed. Throws
// artifact::ArtifactError when a bound object's geometry is not a representation this lane uploads
// (the same refusal object_device_bytes makes), and when the block-slot account computed from the
// bound objects drifts from the derivation image_block_bytes states -- the two accounts of a resident
// block are not allowed to disagree quietly, and the ledger bills the derived one.
[[nodiscard]] ResidentLedger compute_resident_ledger(const artifact::Reader& reader,
                                                    const DiTWeights& dit,
                                                    const VaeWeights& vae,
                                                    const TextTowerWeights& tower) noexcept(false);

// Resolve every logical DiT / text-tower / VAE (decoder + #75 encoder/quant_conv) parameter through
// the caller's Binder (so the caller's finish() sees one combined, streamed-only MaterializationPlan).
[[nodiscard]] DiTWeights bind_dit(artifact::Binder& binder);
[[nodiscard]] TextTowerWeights bind_text_encoder(artifact::Binder& binder);
[[nodiscard]] VaeWeights bind_image_vae(artifact::Binder& binder);

// The FP8 RowScale text/embed_tokens plane decoded ONCE into [vocab, hidden] row-major BF16 bits --
// value = e4m3 code * the row's BF16 scale, rounded to BF16 (the production route's quantization
// error, disclosed with the tower's device gate). run_text_tower and run_conditioned_text_tower gather
// from exactly this, so the dequantization the serve route caches is the same code the tower tests gate.
// A plane that is not [codes][scales] FP8 RowScale, or one shorter than its geometry, throws
// std::runtime_error.
[[nodiscard]] std::vector<std::byte> dequantize_embed_table(artifact::Reader& reader, const TextTowerWeights& tower);
// The vision tower an edit conditions the text tower on: every vision/* parameter of the recipe
// (patch embedding, position table, the depth blocks, the main merger and one merger per
// deepstack_visual_indexes entry), all direct BF16 -- the FP8 recipe never names a vision role. A
// component config without vision_config, a role the artifact does not store, or a shape that
// differs from the recipe throws artifact::ArtifactError when the plan is built.
[[nodiscard]] VisionWeights bind_image_vision(artifact::Binder& binder);

} // namespace infernix::models::qwen_image

// check_vae_topology returns std::expected, which -- exactly as in artifact_constants.h -- the project
// compiles only where it builds at C++23 (the CUDA lane is pinned to C++20, whose standard library does
// not provide it). The record it checks is plain data and stays visible to every translation unit; the
// check itself is called from the host binding path, before bind_image_vae returns, and never from a
// device translation unit.
#ifdef INFERNIX_IMAGE_READS_ARTIFACT_CONSTANTS
#    include <expected>

namespace infernix::models::qwen_image {

// Verify the artifact-declared decoder topology against the references the binding actually resolved:
// every operand the CUDA decode graph consumes must be bound at exactly the shape the topology says it
// has, and the topology must be self-consistent with the one chain this build runs (a stage that does not
// continue its predecessor's channels, a doubling pattern other than "every up block except the last", or
// an unstamped calibration is a topology nothing ran). The first deviation is returned naming the role,
// its stage and index, and the expected-versus-bound shape -- never the first one that happens to match.
//
// It is a hard gate, not a report: bind_image_vae calls it before returning, so a refusal stops the
// binding the same way a missing role does, and no job is ever decoded with a geometry the artifact did
// not declare. THREE representations have to agree for it to pass, and the third is the artifact's, not a
// restatement of the second:
//   1. the artifact's declared config, read by read_vae_topology into `topology` and expanded into the
//      operand table vae_decoder_operands builds from it;
//   2. the shape each operand's bound ParameterReference carries -- which Binder::binding took from the
//      REQUEST of bind_image_vae, itself made at the same table, so on its own this is representation 1
//      read a second time, and it is only a check against a plan assembled somewhere else;
//   3. the shape the artifact's own entry DECLARES for the tensor the operand occupies, read from
//      `stored` (the Reader's directory) through the binding's parts -- the fact the Binder can only
//      check for a whole-object binding, and the one that catches a conv_in stored [1152, 16, 9, 1]
//      against a declared [1152, 16, 3, 3]: equal element counts, so binding and comparison 2 pass.
// An operand whose binding does not occupy one whole stored tensor is refused with the rest: the graph
// addresses each operand as the single tensor its declared shape describes, so a plan built from parts of
// several tensors has no declared shape to verify against and is not admissible. The shipped artifact
// binds each decoder role one-to-one (measured in its conversion report, 136 vae/decoder* records, each
// naming one object and the full [0:elements] range), so this refuses no honest artifact.
// With all three read, a pass is verification rather than a tautology, and a topology that was never read
// (every field zero) is refused outright.
[[nodiscard]] std::expected<void, std::string> check_vae_topology(const VaeTopology& topology,
                                                                  const VaeWeights& weights,
                                                                  const artifact::Directory& stored);

} // namespace infernix::models::qwen_image
#endif // INFERNIX_IMAGE_READS_ARTIFACT_CONSTANTS

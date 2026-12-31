// The image VRAM ledger and the CUDA decoder graph read ONE artifact-owned VAE topology (plan
// 2026-11-14-image-fail-closed, Task 5): the stage and channel data the ledger charges for is the same
// data the graph runs, built by the binding from the artifact's own "vae" component config and never
// from a compiled header literal.
//
// This suite proves two things, in the plan's own words: that the shipped family's certified numbers
// did not move when the literals became fields, and that ANOTHER family is expressible. A second
// topology with its own channels and its own decoder width must drive a different vae_peak; if the
// ledger still read its geometry from a header array, the foreign row below could not move and the seam
// would not be real.
//
// The shipped topology is produced by the PRODUCTION reader (read_vae_topology) over the committed
// artifact document, so neither a test-side literal nor an edited fixture can quietly move what the
// ledger certifies. The bound-weight shapes check_vae_topology compares against are written as the
// artifact stores them (the converter packs every vae/* tensor one-to-one at its source shape) rather
// than derived from the topology, so the acceptance is a comparison of two independent representations
// and not a tautology.
//
// Host-only: no GPU, no server, no device allocation. The last section opens the live .infernix container
// named by INFERNIX_TEST_ARTIFACT through the production reader and FAILS (exit 1) when that variable is
// unset or names an unreadable file. The registration helper grants the entry a SKIP_RETURN_CODE of 77
// (tests/cmake/InfernixTests.cmake:32-36), but that code counts only when the test exits 77 and this gate
// no longer does that for a missing artifact -- ctest suppresses stdout on success, and a suite that
// reported a clean pass while never opening the shipped container certified nothing.
// The fixture-only gates above still run first, so a host without the container gets the
// reader's and the ledger's verdicts -- it just cannot also claim the shipped artifact was verified.

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "artifact/schema.h"
#include "models/qwen_image/artifact_constants.h"
#include "models/qwen_image/image_device_need.h"
#include "models/qwen_image/image_weights.h"
#include "models/qwen_image/vae_topology_fixture.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <expected>
#include <filesystem>
#include <string>
#include <vector>

namespace qi      = infernix::models::qwen_image;
namespace qt      = infernix::tests::qwen_image;
namespace artifact = infernix::artifact;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& name) {
    std::printf("%s: %s\n", ok ? "ok" : "FAIL", name.c_str());
    if (!ok) ++g_failures;
}

void check_detail(bool ok, const std::string& name, const std::string& detail) {
    std::printf("%s: %s%s%s\n", ok ? "ok" : "FAIL", name.c_str(), detail.empty() ? "" : " -- ",
                detail.c_str());
    if (!ok) ++g_failures;
}

std::string shapes(const artifact::Shape& expected, const artifact::Shape& actual) {
    const auto join = [](const artifact::Shape& s) {
        std::string text = "[";
        for (std::size_t i = 0; i < s.size(); ++i) {
            if (i != 0) text += ",";
            text += std::to_string(s[i]);
        }
        return text + "]";
    };
    return "expected " + join(expected) + ", the bound weight is " + join(actual);
}

// ---- the certified route, copied from tests/test_image_device_need.cpp row for row ----
//
// The ledger's own suite pins this route (its kGoldenT2I768Bytes is this test's kCertifiedShippedTotal,
// the same number its report line prints). Nothing here is invented: the same DiT dimensions, the same
// snapped 768x768 canvas, the same 32 kept prompt rows, the same two resident DiT block slots, and the
// zeroed edit route. If any of it moves, the certified text-to-image admission regressed.
infernix::image::DiTDims certified_dims() {
    infernix::image::DiTDims d;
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

// The byte-for-byte pin is copied from the ledger suite's own lock (its kGoldenT2I768Bytes), which is
// where this route's certified admission lives. Two facts belong with that number, both verified rather
// than assumed. (1) The value is the one THIS tree prints, and it is not the value the ledger suite's
// file committed: 8986a6e3 ("serve: charge the VAE decoder what it actually holds") replaced the
// decoder's max(channels_in, channels_out) charge with the stage's true output width, lowering this row
// by exactly the 972 MiB the {576,288} stage double-counted, and never re-certified the lock -- so HEAD
// itself printed "golden 768x768 text32 ref0: 5195682816 bytes" and failed its own byte-identical
// check (verified by running the suite with this task's changes stashed away, and again with them
// restored: the same 5195682816 both times). (2) Therefore Task 5 moved no byte of the certified
// admission: the artifact-owned topology reproduces the header arrays it replaced, stage for stage,
// planes and channels and doublings alike, which expect_shipped() below checks field by field. The
// suite's own comment on that constant says what to do with a diff here: explain it, do not edit it --
// the explanation is 8986a6e3, and the figure is the one HEAD measures.
// (3) Task 1 ("derive the image lane's resident VRAM from the bound artifact geometries") moved it by
// exactly +180224 bytes, and the reason is one line of arithmetic: image_block_bytes billed a resident
// block's FP8 RowScale roles as codes only, while the device holds [codes][one BF16 scale per row] --
// 4*hidden + 2*intermediate + hidden rows at two bytes, 90112 bytes per slot. The certified route keeps two
// resident slots, so the row rises by 2 * 90112 = 180224. Nothing else in the resident term moved: the
// retired 3072 MiB calibration splits into 227 MiB of top-level operands, 208 MiB per slot, 482 MiB of
// decoder, 148 MiB of encoder, 777 MiB of tower and the 1435 MiB measured residue, which sums to the same
// 3072 MiB inventory the constant asserted. The figure below is the one the ledger suite prints, and the
// two suites build the resident inventory from one builder (qt::shipped_resident_ledger), so they cannot
// drift apart.
// (4) Task 2 ("bill every device buffer the image lane allocates") moved it by +6,211,968 bytes, and the
// two suites moved TOGETHER because they price this row from one builder: the diff is the activation side
// the ledger had never reserved, and its per-term form is in the comment beside kGoldenT2I768Bytes in
// tests/test_image_device_need.cpp (the same file whose report line printed both figures). Read here in the
// terms this suite owns: vae_peak did NOT move -- the widest simultaneous decode stage is still the
// certified 972 MiB the gates below compute from the topology's own stages, which is why they pass
// unchanged -- because the final latent upload the task added (d_vae.alloc(Cin*Hl*Wl*2),
// image_pipeline.cu:1492-1496) is a latent and is billed in latent_and_velocity with the lane's other
// latents. The rest of the diff is the time embedder's seven buffers (:800-807, 148,480 bytes) and the
// prompt text tower's nineteen device buffers (text_tower.cu:196-242, 5,768,576 bytes at the certified
// row's 32 kept prompt rows). Nothing this suite certifies about the decoder moved: a reviewer who wants
// 5195863040 back has to stop billing buffers the pipeline allocates, not re-price a stage.
// (5) Task 3 ("book the peak in admission, assert it at interlude entry, take it early") moved it by
// +339,738,624 bytes = 324 MiB, and the review of that commit moved it BACK to the figure below, because
// this suite's own gates are the proof that the charge was a double one: the certified row's widest
// SIMULTANEOUS decode set is the 972 MiB the gates below compute from the topology's stages -- three planes
// of the {288-channel} stage at the full canvas -- and the LARGEST SINGLE one of them is 288 channels *
// 768 * 768 * 2 = 339,738,624, the same product that reads 2304 MiB at 2048, the single cudaMallocAsync the
// deployed job died on 17 minutes into its draw. That plane was already billed: charging it again billed
// 1296 MiB of decode bytes for the 972 MiB of decode planes the route allocates. The committed reservation
// stands -- the pipeline takes it at the drot site before its first step, sized from the admitted number --
// and it is now the plane the decode writes: VaeGraph::offer_peak_reservation hands those bytes to the stage
// that allocates them, so the job pays for the planes it writes, once, and the seven terms are byte-for-byte
// what they were. The gates below are unchanged, and they are the evidence: vae_peak never moved.
// (6) The whole-branch review's pre-tag fix round (2026-12-16) moved it by -598,016 bytes, every byte of it
// inside rope_and_tables: the row billed the NEGATIVE rope table on a pass that allocates none (2304 rows at
// 256 bytes, the joint plane of a negative prompt this row does not have) and it billed the txt_in_norm
// upload a second time beside the two shared constants (8,192 bytes, one D-wide plane). The arithmetic and
// the tests that pin both halves are in the paragraph beside kGoldenT2I768Bytes in
// tests/test_image_device_need.cpp, whose report line prints this figure. What this suite certifies about the
// decoder did not move, and the gates below are the evidence: vae_peak is the same 972 MiB, and the two
// suites still price the row from one builder, so the two pins still cannot drift apart.
constexpr std::uint64_t kCertifiedShippedTotal = 5201476992ULL; // the ledger suite's own pin

// The certified canvas, priced against the topology the caller names AND the resident inventory the caller
// owns. Both are references: the request refers to them, so the ledger is not a temporary this function
// makes and returns through -- whoever asks for the price keeps the inventory alive for as long as the
// request it prices. price_certified below is the one caller that does both at once, which is why the
// suite's rows do not have to spell the builder out each time.
qi::ImageDeviceNeedRequest request_with(const infernix::image::VaeTopology& topology,
                                       const infernix::image::ResidentLedger& resident) {
    return qi::ImageDeviceNeedRequest{
        .geometry        = qi::ImageGeometry::derive(768, 768),
        .dims            = certified_dims(),
        .text_tokens     = 32,
        .negative_tokens = 0,
        .ref_tokens      = 0,
        .blocks_resident = qi::kImageResidentBlocks,
        .vision_tokens   = 0,
        .vision          = {},
        .vae             = topology,
        // The weight half of the bill is no longer derived from the topology: the admission prices it from
        // the inventory its caller hands it, exactly as serve does (image_generation_service.cpp builds one
        // from the binding and refuses 500 image_need_unpriceable when it is empty). So a guard that leaves
        // it out certifies a route no admission would admit -- and gets a resident term of zero, which is
        // the defect this change closes. The shipped builder, with the decoder half taken from THE TOPOLOGY
        // THIS ROW HANDS: that is what makes the gates below gates. It is the CALLER's object, named in the
        // signature, because the request holds a reference to it.
        .resident        = resident,
    };
}

// The suite's one way to price a row: the certified canvas, the topology the caller names, and the
// inventory that topology implies. The ledger is a local of THIS scope, so the request inside the call
// refers to an object that lives as long as the call: a row cannot hand a request a ledger that dies with
// the expression that built it, which is the lifetime a reference member forces you to think about.
[[nodiscard]] qi::ImageDeviceNeed price_certified(const infernix::image::VaeTopology& topology) {
    const infernix::image::ResidentLedger resident = qt::shipped_resident_ledger(certified_dims(), topology);
    return qi::image_device_need(request_with(topology, resident));
}

// ---- the shipped family's certified geometry, row by row ----

void expect_shipped(const infernix::image::VaeTopology& t, const std::string& who) {
    check(t.latent_channels == 64, who + ": latent_channels is the artifact's z_dim (64)");
    check(t.spatial_downscale == 16, who + ": spatial_downscale is the artifact's scale_factor_spatial (16)");
    check(t.mid_stage.channels_in == 1152 && t.mid_stage.channels_out == 1152 && t.mid_stage.planes == 5 &&
              !t.mid_stage.doubles_side,
          who + ": the mid stage is the certified {1152, 1152, 5, false}");
    const infernix::image::VaeStage certified_up[5] = {
        {1152, 1152, 3, true}, {1152, 1152, 3, true}, {1152, 576, 3, true},
        {576, 288, 3, true},   {288, 144, 3, false},
    };
    check(t.up_stages.size() == 5, who + ": the decoder chain has five up stages");
    for (std::size_t i = 0; i < t.up_stages.size() && i < 5; ++i) {
        const auto& s = t.up_stages[i];
        const auto& c = certified_up[i];
        check(s.channels_in == c.channels_in && s.channels_out == c.channels_out && s.planes == c.planes &&
                  s.doubles_side == c.doubles_side,
              who + ": up stage " + std::to_string(i) + " is the certified {" +
                  std::to_string(c.channels_in) + ", " + std::to_string(c.channels_out) + ", " +
                  std::to_string(c.planes) + ", " + (c.doubles_side ? "true" : "false") + "}");
    }
    check(t.final_channels == 144 + 4, who + ": the final conv is the certified 144-wide plus 4 channels");
    check(t.denorm_elements == 64, who + ": the denormalization guard reads 64 per-channel elements");
    // The resident field is computed, not calibrated, so the lock is on its ACCOUNT rather than on a
    // figure someone measured: it equals the bytes of the decoder operands this topology's own chain
    // binds, and it is not zero. Zero is the case check_vae_topology refuses (an admission priced from a
    // zero resident term reserves nothing for weights that then occupy the device), so a stamped
    // topology has to clear it on the arithmetic, not on a constant copied in.
    const std::uint64_t decoder_bytes = qi::vae_decoder_resident_bytes(t);
    check(t.weight_resident_bytes == decoder_bytes && t.weight_resident_bytes > 0,
          who + ": the resident stamp is the computed decoder bytes (" +
              std::to_string(t.weight_resident_bytes / qi::kImageMiB) + " MiB), never the zero an "
              "admission would price as nothing");
}

// ---- the artifact's stored decoder rows, as the converter packs them ----

// The plan's two shapes, named apart. `shape` is the shape bind_image_vae ASKS for (the topology's, and
// what Binder::binding echoes into the reference); `stored` is the shape the artifact's ENTRY declares
// for the tensor, which defaults to the same and is the gate's third representation. A fixture with one
// field for both cannot express the case that representation exists to catch, so the type is the gate's.
struct Row {
    std::string name;
    artifact::Shape shape;
    std::optional<artifact::Shape> stored;
};

// The artifact-side twin of a bound plan: every row becomes one whole-object TensorObject in a Directory,
// and its ParameterReference carries the Binding that points at it -- the same shape of fact
// bind_image_vae binds over, so check_vae_topology's stored-shape gate has a directory to read. Measured
// against the shipped conversion report (Infernix/out/Qwen-Image-2.1-FP8-v4.infernix.conversion.json):
// each of its 136 vae/decoder* records names one object, one source and the full [0:elements] range,
// which is exactly the whole-object plan built here.
struct StoredPlan {
    artifact::Directory directory;
    qi::VaeWeights      weights;
};

// Every "vae/..." operand of the DECODER chain the qualified route consumes, at the shape the production
// artifact stores it (tools/convert/qwen_image.py maps each source tensor one-to-one as a direct BF16
// parameter). These are the artifact's numbers, typed in as the artifact carries them, so that
// check_vae_topology comparing them against the artifact-DERIVED topology is a real cross-check.
std::vector<Row> shipped_decoder_rows() {
    std::vector<Row> rows;
    const auto add = [&rows](const std::string& name, artifact::Shape shape) {
        rows.push_back(Row{name, std::move(shape)});
    };
    add("vae/post_quant_conv.weight", {64, 64, 1, 1});
    add("vae/post_quant_conv.bias", {64});
    add("vae/decoder.conv_in.weight", {1152, 64, 3, 3});
    add("vae/decoder.conv_in.bias", {1152});
    for (int mid = 0; mid < 2; ++mid) {
        const std::string p = "vae/decoder.mid_block.resnets." + std::to_string(mid) + ".";
        add(p + "conv1.weight", {1152, 1152, 3, 3});
        add(p + "conv1.bias", {1152});
        add(p + "conv2.weight", {1152, 1152, 3, 3});
        add(p + "conv2.bias", {1152});
        add(p + "norm1.gamma", {1152, 1, 1, 1});
        add(p + "norm2.gamma", {1152, 1, 1, 1});
    }
    const std::string attn = "vae/decoder.mid_block.attentions.0.";
    add(attn + "to_qkv.weight", {3 * 1152, 1152, 1, 1});
    add(attn + "to_qkv.bias", {3 * 1152});
    add(attn + "proj.weight", {1152, 1152, 1, 1});
    add(attn + "proj.bias", {1152});
    add(attn + "norm.gamma", {1152, 1, 1});
    const struct { std::uint64_t cin, cout; bool up; } blocks[5] = {
        {1152, 1152, true}, {1152, 1152, true}, {1152, 576, true}, {576, 288, true}, {288, 144, false},
    };
    for (int b = 0; b < 5; ++b) {
        const std::string p    = "vae/decoder.up_blocks." + std::to_string(b) + ".";
        const std::uint64_t cin = blocks[b].cin, cout = blocks[b].cout;
        for (int r = 0; r < 3; ++r) {
            const std::string rp  = p + "resnets." + std::to_string(r) + ".";
            const std::uint64_t rin = r == 0 ? cin : cout;
            add(rp + "conv1.weight", {cout, rin, 3, 3});
            add(rp + "conv1.bias", {cout});
            add(rp + "conv2.weight", {cout, cout, 3, 3});
            add(rp + "conv2.bias", {cout});
            add(rp + "norm1.gamma", {rin, 1, 1, 1});
            add(rp + "norm2.gamma", {cout, 1, 1, 1});
            if (r == 0 && cin != cout) {
                add(rp + "conv_shortcut.weight", {cout, cin, 1, 1});
                add(rp + "conv_shortcut.bias", {cout});
            }
        }
        if (blocks[b].up) {
            add(p + "upsampler.resample.1.weight", {cout, cout, 3, 3});
            add(p + "upsampler.resample.1.bias", {cout});
        }
    }
    add("vae/decoder.norm_out.gamma", {144, 1, 1, 1});
    add("vae/decoder.conv_out.weight", {4, 144, 3, 3});
    add("vae/decoder.conv_out.bias", {4});
    return rows;
}

StoredPlan bind_the_stored_rows(const std::vector<Row>& rows) {
    StoredPlan plan;
    for (const auto& row : rows) {
        artifact::TensorObject tensor;
        tensor.id      = row.name;
        tensor.shape   = row.stored.has_value() ? *row.stored : row.shape;
        tensor.format  = "bf16";
        tensor.layout  = "contiguous_le_v1";
        const std::uint64_t elements = infernix::weight_element_count(tensor.shape);
        tensor.bytes   = elements * 2ULL;
        plan.directory.objects.push_back(artifact::Object{tensor});
        const artifact::ObjectHandle handle{plan.directory.objects.size() - 1ULL};
        plan.directory.object_index.insert_or_assign(tensor.id, handle);

        artifact::Binding binding;
        binding.whole_object = true;
        binding.elements     = elements;
        binding.parts.push_back({handle, 0, elements});

        artifact::ParameterReference ref;
        ref.name      = row.name;
        ref.shape     = row.shape;   // the shape the binding was ASKED for, as Binder::binding echoes it
        ref.binding   = binding;     // the shape the entry declares is reachable only through this
        ref.residency = artifact::Residency::Streamed;
        plan.weights.by_name.insert_or_assign(row.name, std::move(ref));
    }
    return plan;
}

// One gate run, both representations handed over together: the plan and the directory its references'
// bindings point into. The pair is built by one call so no site can price a plan against a directory
// that was not made from it.
std::expected<void, std::string> check_the_stored_rows(const infernix::image::VaeTopology& topology,
                                                       const std::vector<Row>& rows) {
    const StoredPlan plan = bind_the_stored_rows(rows);
    return qi::check_vae_topology(topology, plan.weights, plan.directory);
}

// Any reader verdict, spelled the way the suite reports it: the accepted case names no value, so the
// expected's T does not matter -- both std::expected<void, std::string> (the topology check) and
// std::expected<VaeTopology, std::string> (the reader) print their refusal text and nothing else.
template <typename T>
std::string accepted_or(const std::expected<T, std::string>& result) {
    return result.has_value() ? std::string("accepted") : result.error();
}

// ---- the reader: every structural claim is read from the artifact or refused by name ----

void expect_refuses(nlohmann::json document, const std::string& name,
                    const std::vector<std::string>& needles) {
    const auto result = qi::read_vae_topology(document);
    if (result.has_value()) {
        check_detail(false, name, "the reader ACCEPTED a document it must refuse");
        return;
    }
    bool named = true;
    for (const std::string& needle : needles) {
        if (result.error().find(needle) == std::string::npos) named = false;
    }
    check_detail(named, name, "refusal: " + result.error());
}

void expect_reads(nlohmann::json document, const std::string& name) {
    const auto result = qi::read_vae_topology(document);
    check_detail(result.has_value(), name, accepted_or(result));
}

void gate_reader() {
    expect_reads(qt::qwen_image_2_1_vae_document(), "the committed artifact document is accepted");

    // A key the decoder topology reads must be PRESENT: no compiled fallback stands in for it.
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j.erase("decoder_base_dim");
        expect_refuses(j, "a config without decoder_base_dim is refused", {"decoder_base_dim"});
    }
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j.erase("dim_mult");
        expect_refuses(j, "a config without dim_mult is refused", {"dim_mult"});
    }
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j.erase("z_dim");
        expect_refuses(j, "a config without z_dim is refused", {"z_dim"});
    }
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j.erase("scale_factor_spatial");
        expect_refuses(j, "a config without scale_factor_spatial is refused", {"scale_factor_spatial"});
    }
    // No coercion across JSON types: 144.0 is a different claim from 144.
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j["decoder_base_dim"] = 144.0;
        expect_refuses(j, "a float decoder_base_dim is refused", {"decoder_base_dim", "JSON integer"});
    }
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j["dim_mult"]           = {1.0, 2, 4, 8, 8};
        expect_refuses(j, "a float entry in dim_mult is refused", {"dim_mult"});
    }
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j["dim_mult"]           = {1, 2, 4, 8}; // four levels: the graph runs five up blocks
        expect_refuses(j, "a four-level dim_mult is refused", {"dim_mult"});
    }
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j["dim_mult"]           = {1, 2, 4, 8, 0};
        expect_refuses(j, "a zero-wide level in dim_mult is refused", {"dim_mult"});
    }
    // The PRODUCT of two separately-plausible declarations is what the stage widths are, and the widths
    // are stored and priced as std::uint32_t. Each factor passes its own kVaeLargestPlausibleValue bound
    // (below 2^20), so nothing but a bound on the product itself keeps a hand-authored document from
    // narrowing a gigabyte-wide stage to a truncated width the ledger then charges for free. These two
    // rows are the reviewer's failure case driven through the SAME production reader the shipped document
    // goes through: the first multiplies to exactly 2^32 (which would truncate to 0 -- a zero-channel
    // stage admitted at zero cost), the second to 2^36 at a different stage index, so the guard is shown
    // to bound every stage and not just the deepest one.
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j["decoder_base_dim"]   = 524288; // 2^19, under its own bound
        j["dim_mult"]           = {1, 2, 4, 8, 8192}; // 2^13, under its own bound
        expect_refuses(j, "a stage width whose product exceeds UINT32_MAX is refused naming both keys",
                       {"decoder_base_dim", "dim_mult", "4294967296", "524288", "8192", "4294967295"});
    }
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j["decoder_base_dim"]   = 262144; // 2^18
        j["dim_mult"]           = {1, 2, 4, 262144, 8};
        expect_refuses(j, "the same overflow at another stage index is refused naming that stage",
                       {"decoder_base_dim", "dim_mult", "68719476736", "[3]", "up stage 1"});
    }
    // Structural claims the graph implements unconditionally are VERIFIED, never adopted: a family whose
    // chain differs from the one image_pipeline.cu runs is refused instead of drawn with another
    // family's structure.
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j["num_res_blocks"]     = 3;
        expect_refuses(j, "a chain with a different resnet count is refused", {"num_res_blocks", "3"});
    }
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j["scale_factor_spatial"] = 8; // three doublings, while the chain declares four
        expect_refuses(j, "a spatial downscale the up chain cannot produce is refused",
                       {"scale_factor_spatial", "8"});
    }
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j["scale_factor_spatial"] = 12;
        expect_refuses(j, "a non-power-of-two spatial downscale is refused", {"scale_factor_spatial"});
    }
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j["temperal_downsample"]  = {false, false, false, false};
        expect_refuses(j, "a different temporal scheme is refused", {"temperal_downsample"});
    }
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j["is_residual"]          = false;
        expect_refuses(j, "a non-residual block is refused", {"is_residual", "false"});
    }
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j["attn_scales"]          = {0.5};
        expect_refuses(j, "attention outside the mid block is refused", {"attn_scales"});
    }
    // The per-channel latent statistics ARE the latent width: an artifact that disagrees with itself is
    // refused naming both numbers.
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j["latents_mean"]         = nlohmann::json::array();
        for (int i = 0; i < 32; ++i) j["latents_mean"].push_back(0.0);
        expect_refuses(j, "a denormalization pair that is not z_dim wide is refused",
                       {"latents_mean", "64", "32"});
    }
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j["latents_std"]          = nlohmann::json::array();
        for (int i = 0; i < 64; ++i) j["latents_std"].push_back("3.2");
        expect_refuses(j, "a string in latents_std is refused", {"latents_std"});
    }
    // A family that declares a DIFFERENT latent width is expressible: the width is read, not pinned.
    {
        nlohmann::json j = qt::qwen_image_2_1_vae_document();
        j["z_dim"]                = 32;
        for (const char* key : {"latents_mean", "latents_std"}) {
            nlohmann::json values = nlohmann::json::array();
            for (int i = 0; i < 32; ++i) values.push_back(1.0);
            j[key] = values;
        }
        const auto result = qi::read_vae_topology(j);
        check(result.has_value() && result->latent_channels == 32 && result->denorm_elements == 32,
              "a family declaring a 32-wide latent reads as one");
    }
    // The calibration the reader must NOT invent: it leaves the family's allowance unset so the binding
    // stamps it, and check_vae_topology refuses an unset one.
    {
        const auto result = qi::read_vae_topology(qt::qwen_image_2_1_vae_document());
        check(result.has_value() && result->weight_resident_bytes == 0,
              "the reader leaves the code-owned calibration unset");
    }
}

// ---- the ledger follows the topology ----

void gate_ledger() {
    const infernix::image::VaeTopology shipped = qt::qwen_image_2_1_topology();
    expect_shipped(shipped, "the shipped artifact document");

    const auto shipped_need = price_certified(shipped);
    std::printf("certified 768x768 text32 ref0: %llu bytes (vae_peak %llu MiB)\n",
                static_cast<unsigned long long>(shipped_need.total()),
                static_cast<unsigned long long>(shipped_need.vae_peak / qi::kImageMiB));
    check(shipped_need.total() == kCertifiedShippedTotal,
          "the shipped family's certified total did not move");

    // The certified route's own decoder high-water, spelled as the arithmetic the shipped stages are:
    // the {576, 288} up block is the widest set the graph holds live, three planes at its 288 output
    // channels on the side its four predecessors reach (768), two bytes an element. If the ledger still
    // charged max(channels_in, channels_out) this would read 1944 MiB, and if it read a retired header
    // array it would read whatever that array held; neither is available to it any more.
    constexpr std::uint64_t kShippedVaePeakBytes = 3ULL * 288ULL * 768ULL * 768ULL * 2ULL;
    check(shipped_need.vae_peak == kShippedVaePeakBytes && kShippedVaePeakBytes == 1019215872ULL,
          "the shipped decoder's high-water is the certified 972 MiB, computed from its own stages");

    // A second family is expressible: 24 latent channels, 16x downscale, a different decoder width -- and
    // four up blocks instead of this build's five, which is the plan's own block, kept verbatim. If the
    // ledger still read a header array this row could not move, and the seam would not be real: it walks
    // the vector it is handed, so a different chain is a different number by construction.
    infernix::image::VaeTopology foreign;
    foreign.latent_channels   = 24;
    foreign.spatial_downscale = 16;
    foreign.mid_stage         = infernix::image::VaeStage{1536, 1536, 5, false};
    foreign.up_stages         = {{1536, 1536, 3, true}, {1536, 768, 3, true},
                                 {768, 384, 3, true}, {384, 192, 3, false}};
    foreign.final_channels    = 192 + 4;
    // The family has to declare a denormalization pair as wide as its own latent, which is the fact
    // read_vae_topology enforces (and gate_reader below checks it refuses: "denormalizes 32 ... declares
    // 64"). It reads 64 here because the shipped family does, and this one is a 24-wide family: the
    // operand table that prices its decoder now reads the same topology and refuses the contradiction, so
    // the invented family has to be internally consistent, which is the point of inventing one.
    foreign.denorm_elements   = 24;
    // Deliberately UNstamped. This family declares FOUR up blocks, and the operand table that prices a
    // decoder's bytes is the decode chain this build runs -- five -- so bind_image_vae refuses it
    // ("the VAE topology declares 4 up blocks but image_pipeline.cu runs 5", gate_bound_shapes below).
    // A family the lane cannot bind has no decoder bytes to declare, and a hand-picked allowance is the
    // thing this change retired. What this row is for is the high-water check under it: the ledger walks
    // the stage vector it is handed, and that walk does not consult the operand table.
    foreign.weight_resident_bytes = 0;

    const auto other = price_certified(foreign);
    std::printf("foreign 768x768 text32 ref0: %llu bytes (vae_peak %llu MiB)\n",
                static_cast<unsigned long long>(other.total()),
                static_cast<unsigned long long>(other.vae_peak / qi::kImageMiB));
    // The plan's line was `check(other.vae_peak > shipped.vae_peak, ...)`. It is kept, but against a
    // family that is actually heavier; this one is not, and asserting it here would mean writing a
    // number that is false. The plan's block gives the foreign family FOUR up blocks, so its chain stops
    // doubling after the third: on the same 768^2 canvas it never reaches the pixel side the shipped
    // five-block chain does, and its widest live set is the {768, 384} block at 384^2 -- 324 MiB against
    // the shipped family's 972 MiB. The property the check exists to prove is that the ledger prices the
    // chain it is handed instead of a compile-time table, and that is what these two checks pin, exactly:
    // the foreign high-water is its own stages' arithmetic, and it is not the shipped family's.
    constexpr std::uint64_t kForeignVaePeakBytes = 3ULL * 384ULL * 384ULL * 384ULL * 2ULL;
    check(other.vae_peak == kForeignVaePeakBytes && kForeignVaePeakBytes == 339738624ULL,
          "the foreign family's decoder high-water is what ITS stages produce: three planes at its "
          "{768, 384} block's 384 output channels on the 384^2 side its three upsamplers reach");
    check(other.vae_peak != shipped_need.vae_peak, "the ledger follows the topology, not a literal");
    check(shipped_need.total() == kCertifiedShippedTotal, "the shipped family's certified total did not move");

    // The plan's `other.vae_peak > shipped.vae_peak`, carried by a family that satisfies it: the same
    // five-block scheme this build runs, at a 1.5x wider base (216 instead of 144, so 1728/1728/864/432/
    // 216 -- the same dim_mult [1, 2, 4, 8, 8] shape the shipped artifact declares). A heavier decoder
    // must raise the reservation, and it does: its {864, 432} block at the full 768^2 side is 1458 MiB.
    infernix::image::VaeTopology heavier;
    heavier.latent_channels   = 24;
    heavier.spatial_downscale = 16;
    heavier.mid_stage         = infernix::image::VaeStage{1728, 1728, 5, false};
    heavier.up_stages         = {{1728, 1728, 3, true}, {1728, 1728, 3, true}, {1728, 864, 3, true},
                                 {864, 432, 3, true}, {432, 216, 3, false}};
    heavier.final_channels    = 216 + 4;
    heavier.denorm_elements   = 24;
    heavier.weight_resident_bytes = qi::vae_decoder_resident_bytes(heavier); // its binding's stamp
    const auto heavier_need = price_certified(heavier);
    std::printf("heavier 768x768 text32 ref0: %llu bytes (vae_peak %llu MiB)\n",
                static_cast<unsigned long long>(heavier_need.total()),
                static_cast<unsigned long long>(heavier_need.vae_peak / qi::kImageMiB));
    constexpr std::uint64_t kHeavierVaePeakBytes = 3ULL * 432ULL * 768ULL * 768ULL * 2ULL;
    check(heavier_need.vae_peak > shipped_need.vae_peak &&
              heavier_need.vae_peak == kHeavierVaePeakBytes && kHeavierVaePeakBytes == 1528823808ULL,
          "the ledger follows the topology, not a literal: a wider decoder is priced wider than the "
          "shipped family's certified 972 MiB");

    // The same seam on the RESIDENT half, which is where the retired 3072 MiB lived. The weight term of the
    // bill is the inventory the caller hands it, and the inventory's VAE half is the bytes of the decoder
    // operands THIS topology describes -- the stamp bind_image_vae puts on it, computed here by the same
    // function. So a wider family raises the weight term by its own operand bytes, by no compiled allowance
    // and by nothing else: the delta below is heavier's decoder table minus the shipped one, and a ledger
    // that priced weights from a constant would move 0 bytes. (This family is the one to run the seam on:
    // it declares the five up blocks this build's decode chain runs, so it has a decoder to price, unlike
    // the four-block family above, which the binding refuses outright.)
    const std::uint64_t shipped_decoder_bytes = shipped.weight_resident_bytes;
    const std::uint64_t heavier_decoder_bytes = heavier.weight_resident_bytes;
    check_detail(heavier_decoder_bytes > shipped_decoder_bytes &&
                     heavier_need.resident_weights ==
                         shipped_need.resident_weights - shipped_decoder_bytes + heavier_decoder_bytes,
                 "the resident half of the bill follows the topology's decoder bytes, not a compiled "
                 "allowance",
                 "shipped decoder " + std::to_string(shipped_decoder_bytes) + " B, heavier decoder " +
                     std::to_string(heavier_decoder_bytes) + " B: the bill moved " +
                     std::to_string(heavier_need.resident_weights - shipped_need.resident_weights) +
                     " bytes, wanted " +
                     std::to_string(static_cast<std::int64_t>(heavier_decoder_bytes) -
                                    static_cast<std::int64_t>(shipped_decoder_bytes)));

    // Every term the ledger charges for the decoder comes out of the topology it was handed, one field at
    // a time: the final conv_out's width is the last term's multiplicand, and a stage that does not
    // double takes its side down with it.
    infernix::image::VaeTopology wide_final = shipped;
    wide_final.final_channels = shipped.final_channels + 100000U;
    const auto wide_final_need = price_certified(wide_final);
    check(wide_final_need.vae_peak ==
              static_cast<std::uint64_t>(wide_final.final_channels) * 768ULL * 768ULL * 2ULL &&
              wide_final_need.vae_peak > shipped_need.vae_peak,
          "the final conv's planes follow the topology too: widening conv_out past the widest stage makes "
          "it the high-water, at its own channel count on the full pixel canvas");
    infernix::image::VaeTopology one_doubling = shipped;
    one_doubling.up_stages[3].doubles_side = false; // the third upsampler is switched off
    const auto one_doubling_need = price_certified(one_doubling);
    check(one_doubling_need.vae_peak == 3ULL * 576ULL * 384ULL * 384ULL * 2ULL &&
              one_doubling_need.vae_peak == 509607936ULL,
          "the decoder's high-water follows the stages the graph would double: with one upsample missing "
          "the chain never reaches the 768^2 side, and its widest live set drops to the {1152, 576} block "
          "at 384^2");
}

// ---- check_vae_topology: the topology against the bound weight's actual shape ----

void gate_bound_shapes() {
    const infernix::image::VaeTopology shipped = qt::qwen_image_2_1_topology();

    // The artifact's stored rows agree with the topology derived from the same artifact's config.
    const auto accepted = check_the_stored_rows(shipped, shipped_decoder_rows());
    check_detail(accepted.has_value(), "the bound decoder shapes agree with the artifact-derived topology",
                 accepted_or(accepted));

    // The accepted plan has to carry the THIRD representation for the gates below to mean anything: each
    // role's binding names one whole tensor, and the directory answers that handle with a shape. Without
    // this, a fixture whose references had empty bindings would make every stored-shape refusal below
    // fire on the missing binding instead of on the shape, and the suite would certify nothing.
    {
        const StoredPlan plan = bind_the_stored_rows(shipped_decoder_rows());
        const auto& ref = plan.weights.by_name.at("vae/decoder.conv_in.weight");
        check(ref.binding.whole_object && ref.binding.parts.size() == 1 &&
                  ref.binding.parts.at(0).begin == 0 &&
                  ref.binding.parts.at(0).end == ref.binding.elements &&
                  plan.directory.tensor(ref.binding.parts.at(0).object).shape == ref.shape,
              "the fixture's plan carries a whole stored tensor per role, which is what the gate reads");
    }

    // THE STORED SHAPE, in the case the comparison against the bound reference cannot see: the plan asks
    // for the declared shape -- so the reference-shape comparison passes, as it must -- and the artifact's
    // entry declares a PERMUTATION of it with the same element count. Element count is the only thing
    // Binder::binding compares for a binding it did not get whole, and the conv graph then reads a 9-wide
    // kernel as a 3x3 one over the wrong row stride. This is the artifact/plan the shipped gate let
    // through, which is why the header's claim ("three representations have to agree") had to become true
    // rather than stay a sentence.
    {
        auto rows = shipped_decoder_rows();
        for (auto& row : rows) {
            // [1152, 64, 3, 3] and [1152, 64, 1, 9] each carry 663,552 elements.
            if (row.name == "vae/decoder.conv_in.weight") row.stored = artifact::Shape{1152, 64, 1, 9};
        }
        const auto refused = check_the_stored_rows(shipped, rows);
        check_detail(!refused.has_value() &&
                         refused.error().find("vae/decoder.conv_in.weight") != std::string::npos &&
                         refused.error().find("is stored as [1152, 64, 1, 9]") != std::string::npos,
                     "a decoder conv stored as a same-element-count permutation of its declared shape is "
                     "refused by name",
                     refused.has_value() ? refused.error()
                                         : "the checker ACCEPTED a stored shape nothing verified");
    }
    // The same hole in its Binder-admissible form: a binding stitched from two parts of one tensor, whose
    // coverage equals the declared element count. Binder::binding checks the stored shape only for a
    // whole-object binding, so this plan is built; the gate has to refuse it, because a plan the Binder
    // can build and the gate cannot verify is exactly the plan a loader gate is for.
    {
        const std::vector<Row> rows = shipped_decoder_rows();
        StoredPlan plan = bind_the_stored_rows(rows);
        auto& ref = plan.weights.by_name.at("vae/decoder.conv_in.weight");
        const std::uint64_t full = ref.binding.elements;
        const artifact::ObjectHandle handle = ref.binding.parts.at(0).object;
        ref.binding.whole_object = false;
        ref.binding.parts        = {{handle, 0, full / 2ULL}, {handle, full / 2ULL, full}};
        const auto refused = qi::check_vae_topology(shipped, plan.weights, plan.directory);
        check_detail(!refused.has_value() &&
                         refused.error().find("vae/decoder.conv_in.weight") != std::string::npos &&
                         refused.error().find("does not occupy one whole stored tensor") != std::string::npos,
                     "an operand bound from parts of a tensor is refused, not admitted on its element count",
                     refused.has_value() ? refused.error()
                                         : "the checker ACCEPTED an operand whose shape it cannot read");
    }

    // A stage whose bound conv is not the topology's width stops the binding, naming the role, the
    // stage index and both shapes.
    {
        auto rows = shipped_decoder_rows();
        for (auto& row : rows) {
            if (row.name == "vae/decoder.up_blocks.2.resnets.1.conv2.weight") row.shape[0] = 1152;
        }
        const auto refused = check_the_stored_rows(shipped, rows);
        check_detail(!refused.has_value() &&
                         refused.error().find("up_blocks.2") != std::string::npos &&
                         refused.error().find("resnets.1") != std::string::npos,
                     "a deviating up stage is refused naming its index",
                     refused.has_value() ? "the checker ACCEPTED a deviating weight" : refused.error());
    }
    {
        auto rows = shipped_decoder_rows();
        for (auto& row : rows) {
            if (row.name == "vae/decoder.conv_in.weight") row.shape[1] = 16;
        }
        const auto refused = check_the_stored_rows(shipped, rows);
        check_detail(!refused.has_value() && refused.error().find("conv_in") != std::string::npos,
                     "a decoder input that is not the latent width is refused",
                     refused.has_value() ? "the checker ACCEPTED a deviating weight" : refused.error());
    }
    {
        auto rows = shipped_decoder_rows();
        for (auto& row : rows) {
            if (row.name == "vae/decoder.norm_out.gamma") row.shape[0] = 1152;
        }
        const auto refused = check_the_stored_rows(shipped, rows);
        check_detail(!refused.has_value() && refused.error().find("norm_out") != std::string::npos,
                     "a final norm that is not the last stage's width is refused",
                     refused.has_value() ? "the checker ACCEPTED a deviating weight" : refused.error());
    }
    // A role the artifact no longer stores is refused by name -- at bind time, not mid-decode.
    {
        auto rows = shipped_decoder_rows();
        rows.erase(std::remove_if(rows.begin(), rows.end(),
                                  [](const Row& r) {
                                      return r.name == "vae/decoder.up_blocks.4.resnets.0.conv_shortcut.weight";
                                  }),
                   rows.end());
        const auto refused = check_the_stored_rows(shipped, rows);
        check_detail(!refused.has_value() &&
                         refused.error().find("conv_shortcut") != std::string::npos &&
                         refused.error().find("up_blocks.4") != std::string::npos,
                     "a missing decoder role is refused naming it",
                     refused.has_value() ? "the checker ACCEPTED an incomplete chain" : refused.error());
    }
    // The other direction: another family's topology does not fit the shipped family's weights, and the
    // FIRST deviation is reported with its name and both shapes -- not quietly repaired with a compiled
    // default. The family is the ledger gate's heavier one (a five-block scheme, which is what the graph
    // runs, at 1.5x the widths, 24 latent channels and its own 24-element statistics so that the check
    // gets past the self-consistency rules and lands on a real convolution). Its first operand is
    // post_quant_conv, which the shipped artifact stores as [64, 64, 1, 1] and a 24-channel latent needs
    // as [24, 24, 1, 1] -- the refusal has to say which role, what it found and what it wanted.
    {
        infernix::image::VaeTopology foreign;
        foreign.latent_channels       = 24;
        foreign.spatial_downscale     = 16;
        foreign.mid_stage             = infernix::image::VaeStage{1728, 1728, 5, false};
        foreign.up_stages             = {{1728, 1728, 3, true}, {1728, 1728, 3, true}, {1728, 864, 3, true},
                                         {864, 432, 3, true}, {432, 216, 3, false}};
        foreign.final_channels        = 216 + 4;
        foreign.denorm_elements       = 24;
        foreign.weight_resident_bytes = 512ULL * qi::kImageMiB;
        const auto refused = check_the_stored_rows(foreign, shipped_decoder_rows());
        check_detail(!refused.has_value() &&
                         refused.error().find("vae/post_quant_conv.weight") != std::string::npos &&
                         refused.error().find("[24, 24, 1, 1]") != std::string::npos &&
                         refused.error().find("[64, 64, 1, 1]") != std::string::npos,
                     "another family's topology is refused against the shipped weights, naming the first "
                     "role and both shapes",
                     refused.has_value() ? "the checker ACCEPTED another family" : refused.error());
    }
    // The plan's four-up-block family is refused too, and for the structural reason: image_pipeline.cu's
    // chain runs exactly kQwenImageVaeUpBlocks up blocks, so a shorter decoder has resnets and resamplers
    // this build never calls and weights it cannot name.
    {
        infernix::image::VaeTopology four_blocks;
        four_blocks.latent_channels       = 24;
        four_blocks.spatial_downscale     = 16;
        four_blocks.mid_stage             = infernix::image::VaeStage{1536, 1536, 5, false};
        four_blocks.up_stages             = {{1536, 1536, 3, true}, {1536, 768, 3, true},
                                             {768, 384, 3, true}, {384, 192, 3, false}};
        four_blocks.final_channels        = 192 + 4;
        four_blocks.denorm_elements       = 24;
        four_blocks.weight_resident_bytes = 512ULL * qi::kImageMiB;
        const auto refused = check_the_stored_rows(four_blocks, shipped_decoder_rows());
        check_detail(!refused.has_value() &&
                         refused.error().find("up blocks") != std::string::npos &&
                         refused.error().find("4") != std::string::npos,
                     "a decoder with a different number of up blocks is refused naming both counts",
                     refused.has_value() ? "the checker ACCEPTED a shorter chain" : refused.error());
    }
    // An unread or unset topology cannot be admitted: the ledger would be charging for a decoder nobody
    // bound.
    {
        const auto refused = check_the_stored_rows(infernix::image::VaeTopology{}, shipped_decoder_rows());
        check_detail(!refused.has_value(), "an unset topology is refused",
                     refused.has_value() ? "the checker ACCEPTED an unset topology" : refused.error());
    }
    {
        infernix::image::VaeTopology unstamped = shipped;
        unstamped.weight_resident_bytes = 0;
        const auto refused = check_the_stored_rows(unstamped, shipped_decoder_rows());
        check_detail(!refused.has_value() &&
                         refused.error().find("weight_resident_bytes") != std::string::npos,
                     "a family that never stamped its calibration is refused",
                     refused.has_value() ? "the checker ACCEPTED an unstamped calibration" : refused.error());
    }
    {
        infernix::image::VaeTopology wrong_floor = shipped;
        wrong_floor.denorm_elements = 32;
        const auto refused = check_the_stored_rows(wrong_floor, shipped_decoder_rows());
        check_detail(!refused.has_value(), "a denormalization width that disagrees with the latent width is refused",
                     refused.has_value() ? "the checker ACCEPTED a disagreement" : refused.error());
    }
}

// ---- the live artifact through the production reader (fails closed when the artifact is absent) ----

void gate_real_artifact() {
    // No quiet skip. The registration helper does grant this host-only entry a SKIP_RETURN_CODE of 77
    // (tests/cmake/InfernixTests.cmake:32-36), but that code counts only when the test EXITS 77, and this
    // gate no longer does that for a missing artifact: ctest suppresses stdout on success, so a run that
    // exited 77 without ever opening the shipped .infernix container reported a clean pass with the two
    // pins below unexecuted, which is precisely the blindness the certified VAE
    // topology exists to remove. The harness that certifies the image lane names the artifact through the
    // environment and existence-checks it, so an unset or absent INFERNIX_TEST_ARTIFACT here is a
    // misconfigured run rather than a legitimate host-only run, and it FAILS. The precedent is the
    // sibling suite's artifact gate (tests/models/qwen_image/test_image_artifact_constants.cpp), and the
    // fixture-only gates in main() ran before this point, so a host without the container still gets the
    // reader's and the ledger's verdicts -- it simply cannot also claim the shipped artifact was verified.
    const char* env = std::getenv("INFERNIX_TEST_ARTIFACT");
    if (env == nullptr || env[0] == '\0') {
        check_detail(false, "the artifact-backed gates have an artifact to open",
                     "INFERNIX_TEST_ARTIFACT is not set, so the live container's decoder topology was "
                     "never read -- this suite does not pass while skipping its real work");
        return;
    }
    std::ifstream probe(env, std::ios::binary);
    if (!probe) {
        check_detail(false, "the artifact-backed gates can open the artifact they were named",
                     std::string("INFERNIX_TEST_ARTIFACT names ") + env +
                         ", which is not a readable file, so the live decoder topology was never read");
        return;
    }
    probe.close();

    // Host-only metadata read: the reader opens the container's header lazily; nothing here touches a
    // device or starts a server.
    // Braces, not parentheses: Reader's one-argument constructor would otherwise be parsed as a function
    // declaration and this would not be a reader at all.
    const infernix::artifact::Reader reader{std::filesystem::path(env)};
    const infernix::artifact::Directory& directory = reader.directory();
    if (directory.components.find("vae") == directory.components.end()) {
        // An artifact packed before the converter carried the VAE config must NOT bind: refusing it is
        // the point of the change, so no job is decoded with a compiled decoder geometry.
        std::printf("ok: the live artifact carries no vae component -- the strict reader must refuse it\n");
        return;
    }
    const auto live = qi::read_vae_topology(directory.component("vae").config);
    if (!live.has_value()) {
        check_detail(false, "the live artifact's vae component is accepted", live.error());
        return;
    }
    // Stamp the resident field the way the binding does before gating: read_vae_topology leaves it zero
    // because it is not a claim of the checkpoint's (artifact_constants.h:147-152), and bind_image_vae is
    // what sets it. Gating the raw reader output instead asked the artifact to declare a number only this
    // build can produce, and the gate failed on a topology that was never meant to carry it.
    //
    // The binding's stamp is computed now -- from the bound objects' geometries
    // (bound_decoder_device_bytes, image_weights.cpp) -- and this is the container-free twin of it, from
    // the operand table the topology describes. The artifact-backed resident-ledger suite is what pins the
    // two accounts together, so stamping here cannot certify a decoder the binder would price differently.
    infernix::image::VaeTopology live_stamped = *live;
    live_stamped.weight_resident_bytes = qi::vae_decoder_resident_bytes(live_stamped);
    expect_shipped(live_stamped, "the live artifact");
    const infernix::image::VaeTopology committed = qt::qwen_image_2_1_topology();
    check(live->latent_channels == committed.latent_channels &&
              live->spatial_downscale == committed.spatial_downscale &&
              live->mid_stage.channels_in == committed.mid_stage.channels_in &&
              live->mid_stage.channels_out == committed.mid_stage.channels_out &&
              live->final_channels == committed.final_channels &&
              live->denorm_elements == committed.denorm_elements &&
              live->up_stages == committed.up_stages,
          "the committed document and the live artifact declare one decoder topology");
}

} // namespace

int main() {
    try {
        gate_reader();
        gate_ledger();
        gate_bound_shapes();
        gate_real_artifact();
    } catch (const std::exception& e) {
        std::printf("FAIL: uncaught exception: %s\n", e.what());
        ++g_failures;
    }
    if (g_failures != 0) {
        std::printf("IMAGE_VAE_TOPOLOGY_TEST: FAIL (%d check(s))\n", g_failures);
        return 1;
    }
    std::printf("IMAGE_VAE_TOPOLOGY_TEST: PASS\n");
    return 0;
}

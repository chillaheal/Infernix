// The VAE decoder topology the shipped image family runs on, read from the COMMITTED artifact document
// (tests/convert/fixtures/qwen_image_vae_config.json -- the reference checkpoint's own vae/config.json,
// which the converter packs verbatim as the artifact's "vae" component, tools/convert/qwen_image.py:
// records["vae"] = {"config": _load_config(root / "vae" / "config.json")}) through the PRODUCTION
// reader (src/models/qwen_image/artifact_constants.cpp), not from literals in a test.
//
// Why: the point of the change is that the decoder's stage and channel data comes from the artifact and
// that the VRAM ledger and the CUDA decode graph read the SAME copy of it. A guard carrying its own
// copy of the channel numbers would keep passing on hand-written values while the shipped artifact said
// something else -- the exact failure this lane closes -- and would never notice the ledger and the
// graph disagreeing.
//
// The resident field (VaeTopology::weight_resident_bytes) is NOT the reader's: read_vae_topology leaves it
// zero and the binding stamps it, because it describes bytes this build holds, not bytes the checkpoint
// declares. This helper stamps it the way bind_image_vae now does -- computed from the operand table the
// topology describes -- so a guard can never certify a route that could not be bound, and cannot certify
// one whose resident bytes the binder would price differently.
//
// Header-only, host tests only: the reader returns std::expected, which this tree compiles per target at
// C++23 (the CUDA lane stays at C++20 and does not use this header). The target must be registered with
// NEEDS_SOURCE_DIR so the committed document is found from the source tree.

#pragma once

#include "artifact/schema.h" // ArtifactError: what the operand table throws for a chain it cannot price
#include "models/qwen_image/artifact_constants.h"
#include "models/qwen_image/image_device_need.h"
#include "models/qwen_image/image_weights.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace infernix::tests::qwen_image {

// The one path a guard may take a VAE topology from. Never a fallback value: an unreadable or refusing
// document is a hard failure of the guard, because a guard that silently drew its own decoder geometry
// would certify nothing.
[[nodiscard]] inline infernix::models::qwen_image::VaeTopology qwen_image_2_1_topology() {
#ifndef INFERNIX_SOURCE_DIR
    throw std::runtime_error(
        "the VAE topology comes from the committed artifact document, which this target cannot locate: "
        "register it with NEEDS_SOURCE_DIR");
#else
    const std::string path =
        std::string(INFERNIX_SOURCE_DIR) + "/tests/convert/fixtures/qwen_image_vae_config.json";
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open the committed VAE document " + path +
                                 ", which the decoder's topology is read from");
    }
    std::ostringstream text;
    text << in.rdbuf();
    const nlohmann::json document = nlohmann::json::parse(text.str(), nullptr, /*allow_exceptions=*/false);
    if (document.is_discarded()) {
        throw std::runtime_error("the committed VAE document " + path + " is not valid JSON");
    }
    const auto topology = infernix::models::qwen_image::read_vae_topology(document);
    if (!topology.has_value()) {
        throw std::runtime_error("the committed VAE document is refused by the reader: " + topology.error());
    }
    infernix::models::qwen_image::VaeTopology out = *topology;
    // Computed, not stamped from a constant: the bytes of the decoder operands the binding binds, read
    // off the operand table the topology describes. bind_image_vae stamps the same account from the bound
    // objects' geometries (bound_decoder_device_bytes), and test_image_resident_ledger.cpp is what proves
    // the two agree on the shipped artifact -- so a guard here cannot certify a decoder whose bytes the
    // binder would price differently.
    out.weight_resident_bytes = infernix::models::qwen_image::vae_decoder_resident_bytes(out);
    return out;
#endif
}

// The committed document itself, for a guard that must hand the reader a mutated copy of what ships.
[[nodiscard]] inline nlohmann::json qwen_image_2_1_vae_document() {
#ifndef INFERNIX_SOURCE_DIR
    throw std::runtime_error("the VAE document cannot be located without NEEDS_SOURCE_DIR");
#else
    const std::string path =
        std::string(INFERNIX_SOURCE_DIR) + "/tests/convert/fixtures/qwen_image_vae_config.json";
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open the committed VAE document " + path);
    }
    std::ostringstream text;
    text << in.rdbuf();
    nlohmann::json document = nlohmann::json::parse(text.str(), nullptr, /*allow_exceptions=*/false);
    if (document.is_discarded()) {
        throw std::runtime_error("the committed VAE document " + path + " is not valid JSON");
    }
    return document;
#endif
}

// ---- the resident inventory a host guard prices the shipped route with ----
//
// image_device_need no longer prices weights from a compiled allowance: it prices them from the ledger the
// caller hands it (and serve refuses a job whose ledger is empty), so every host guard that certifies a
// route has to build the same inventory the binding reports. It lives here, beside the topology stamp it
// shares, so there is ONE shipped inventory in the host tests: tests/test_image_device_need.cpp certifies
// its rows against it, and tests/models/qwen_image/test_image_vae_topology.cpp certifies the same route
// against the same builder, which is what makes the two suites' goldens the same number.

// The independent account of the eight resident top-level DiT uploads plus d_tnorm, stated from the dims
// the way the pipeline allocates them (image_pipeline.cu:1004-1011, and image_pipeline.cu:846-847 for txt_in_norm).
// Deliberately NOT a call into the binder's own loop: an inventory checked against the sum that produced it
// checks nothing, so this is the closed form compute_resident_ledger has to agree with, and
// tests/models/qwen_image/test_image_resident_ledger.cpp is what makes it agree on the real container.
[[nodiscard]] inline std::uint64_t expected_dit_top_level_bytes(
    const infernix::models::qwen_image::DiTDims& dims) {
    namespace qi = infernix::models::qwen_image;
    const std::uint64_t d = dims.hidden, cin = dims.image_in, cout = dims.image_out;
    const std::uint64_t ctx = dims.context_in;
    const auto fp8 = [](std::uint64_t rows, std::uint64_t cols) {
        return rows * cols + rows * 2ULL; // [codes][one BF16 scale per row]
    };
    return d * cin * 2ULL +                                   // img_in        bf16 [hidden, image_in]
           fp8(d, ctx) +                                      // txt_in_in     fp8  [hidden, context_in]
           fp8(d, d) +                                        // txt_in_out    fp8  [hidden, hidden]
           d * qi::kTimeEmbedInputDim * 2ULL +                // time_linear_1 bf16 [hidden, 256]
           d * d * 2ULL +                                     // time_linear_2 bf16 [hidden, hidden]
           4ULL * d * d * 2ULL +                              // modulation    bf16 [4*hidden, hidden]
           d * d * 2ULL +                                     // norm_out      bf16 [hidden, hidden]
           cout * d * 2ULL +                                  // proj_out      bf16 [image_out, hidden]
           ctx * 2ULL;                                        // txt_in_norm   bf16 [context_in]
}

// The WIDEST SINGLE Buf that same list uploads. Each of the nine resident top-level operands is its own
// Uploaded, and every Uploaded owns one Buf, so the lane asks the driver for one buffer of this size while
// it brings the loop up (image_pipeline.cu:1004-1011, and image_pipeline.cu:846-847 for txt_in_norm) -- the
// number the job's committed peak has to clear, and the reason the sum above is not enough: a reservation
// sized at the route's widest ACTIVATION plane is no reservation at all for a job whose largest single
// allocation is a weight it never writes until the upload fills it.
//
// It is max()'d over the SAME nine terms expected_dit_top_level_bytes sums, one by one, so the sum and this
// bound cannot be two lists -- and it is the closed form the ledger's own arm
// (image_device_need.h, dit_top_level_max_object_bytes) has to agree with, which is what
// tests/models/qwen_image/test_image_resident_ledger.cpp checks against the bound objects' geometries on
// the shipped container (the same two-accounts check image_block_bytes gets for a block slot).
[[nodiscard]] inline std::uint64_t expected_dit_max_top_level_object_bytes(
    const infernix::models::qwen_image::DiTDims& dims) {
    namespace qi = infernix::models::qwen_image;
    const std::uint64_t d = dims.hidden, cin = dims.image_in, cout = dims.image_out;
    const std::uint64_t ctx = dims.context_in;
    const auto fp8 = [](std::uint64_t rows, std::uint64_t cols) {
        return rows * cols + rows * 2ULL; // [codes][one BF16 scale per row]
    };
    std::uint64_t widest = 0;
    for (const std::uint64_t one : {d * cin * 2ULL,                                   // img_in
                                    fp8(d, ctx),                                      // txt_in_in
                                    fp8(d, d),                                        // txt_in_out
                                    d * qi::kTimeEmbedInputDim * 2ULL,                // time_linear_1
                                    d * d * 2ULL,                                     // time_linear_2
                                    4ULL * d * d * 2ULL,                              // modulation
                                    d * d * 2ULL,                                     // norm_out
                                    cout * d * 2ULL,                                  // proj_out
                                    ctx * 2ULL}) {                                    // txt_in_norm
        if (one > widest) { widest = one; }
    }
    return widest;
}

// The tower's bytes, stated as a literal because no host guard can derive them: the resident roles are the
// dequantized embedding table, the final norm and ONE layer (text_tower.cu streams a layer at a time into the
// same live set), and their shapes come from the artifact's "text" component config -- vocab 151936, GQA 32/8
// heads, a 12288-wide MLP -- which is NOT committed under tests/ (the vae and scheduler documents are; this
// one is not). So the figure is stated here, and it is CHECKED there:
// tests/models/qwen_image/test_image_resident_ledger.cpp includes this header, binds the tower from the real
// container through the production binder, computes the field from the bound geometries, and asserts
// ledger.text_tower_bytes == qt::kShippedTextTowerBytes -- so a literal that stops matching the artifact
// fails THAT suite, naming the field and both numbers. The two host suites' goldens move with a stale
// literal, but that is a symptom and not the check: the check is the assertion in the artifact-backed suite,
// and without it the figure below is a number nothing verifies.
//
// The other constant shipped_resident_ledger fills from is qi::kImageResidentUnmodeledBytes (production code,
// models/qwen_image/image_weights.h) -- the measured residue of the route, bytes this build allocates that no
// stored geometry names. It is NOT pinned the same way as the tower's figure, and it cannot be: the
// artifact-backed suite's assertion on it (test_image_resident_ledger.cpp, (h)) compares the field against
// the very constant production stamps it from, so it is a tripwire on the wiring -- that the ledger still
// carries the stamp -- and no evidence for the number, whose only support is the measurement behind it and
// the cert's measured peak. Between the two assertions, then, every figure the host suites bill weights
// with is a public derivation they re-run themselves, a constant the container is made to answer for, or
// this one stamp, which is a measurement.
inline constexpr std::uint64_t kShippedTextTowerBytes = 815674624ULL;

// The shipped family's resident inventory at the given DiT dims and decoder topology. Every field is the
// same public derivation the binder bills -- image_block_bytes for the slot (with the FP8 RowScale scale
// planes), the committed topology's stamped decoder bytes, the encoder operand table the binder binds from
// -- except the tower, above. The slot is a FIELD, not part of the inventory: the admission bills it once
// per resident slot, so a route with kImageResidentBlocks slots pays for exactly that many.
[[nodiscard]] inline infernix::models::qwen_image::ResidentLedger shipped_resident_ledger(
    const infernix::models::qwen_image::DiTDims& dims,
    const infernix::models::qwen_image::VaeTopology& topology) {
    namespace qi = infernix::models::qwen_image;
    qi::ResidentLedger r;
    r.dit_top_level_bytes = expected_dit_top_level_bytes(dims);
    r.block_slot_bytes    = qi::image_block_bytes(dims);
    r.vae_decoder_bytes   = topology.weight_resident_bytes;
    r.vae_encoder_bytes   = qi::vae_encoder_resident_bytes();
    r.text_tower_bytes    = kShippedTextTowerBytes;
    r.unmodeled_bytes     = qi::kImageResidentUnmodeledBytes;
    // A PEAK BOUND, not a billed byte: the widest single operand the decode graph uploads, which is one Buf
    // of its own and so a single allocation the committed reservation has to clear
    // (image_device_need.h, the arms beside resident_weights). It is filled from the same public,
    // container-free derivation the binder's ledger fills the field with --
    // vae_decoder_max_operand_bytes over the operand table the topology declares -- and
    // tests/models/qwen_image/test_image_resident_ledger.cpp is what makes the bound and the bound objects
    // agree on the shipped container. It moves total() and inventory_bytes() by nothing, which is the check
    // this suite's own additivity guard holds every billed field to.
    //
    // Only for a chain THAT COULD BE BOUND, which is the same condition production prices under. Two of this
    // tree's hand-made families are not: the four-up-block foreign family (whose weight_resident_bytes is 0 by
    // that suite's own design, because bind_image_vae refuses it) and a shipped copy with one upsampler
    // switched off, whose stamp it inherited rather than earned. For either, the operand table the max is read
    // from is the one the binding would have refused, so there is no decoder to upload and the field stays 0
    // exactly as compute_resident_ledger would leave it; the family's billed bytes still come from the stamp it
    // carries, which is what those suites are testing (the ledger walks the stage vector it is handed).
    // tests/test_image_device_need.cpp's additivity guard drives the nonzero case on the shipped table, and
    // tests/models/qwen_image/test_image_resident_ledger.cpp is what ties the bound to the bound objects on the
    // real container; PeakReservation::require_accounted is what refuses a CUDA caller that left it 0.
    if (topology.weight_resident_bytes != 0) {
        try {
            r.vae_decoder_max_operand_bytes = qi::vae_decoder_max_operand_bytes(topology);
        } catch (const infernix::artifact::ArtifactError& refusal) {
            // Unbindable chain: no bound decoder, no operand bytes, nothing to price. Stated so a reader
            // does not mistake the zero for a field the builder forgot.
            (void)refusal;
        }
    }
    return r;
}

} // namespace infernix::tests::qwen_image

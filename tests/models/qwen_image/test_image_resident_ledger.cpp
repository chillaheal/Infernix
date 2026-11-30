// Host gate for the resident ledger (image-lane VRAM admission, task 1): open the REAL image artifact,
// bind the three components a job binds through the production binders, and prove that the resident
// inventory the admission now prices weights from is the artifact's own bytes -- computed from the stored
// geometry of every object the binding bound -- and not the 3072 MiB constant this change retired.
//
// What this suite is the only witness of:
//   * the numbers the host suites cannot derive. Their certified rows are priced from ONE builder,
//     qt::shipped_resident_ledger (tests/models/qwen_image/vae_topology_fixture.h), and every field of it
//     is a public derivation the assertions below re-run on the container -- image_block_bytes, the decoder
//     operand table, the encoder operand table, the closed form over the dims -- except two figures it takes
//     from a constant: the tower's bytes (qt::kShippedTextTowerBytes, because the text component's config is
//     not committed under tests/) and the unmodeled stamp (qi::kImageResidentUnmodeledBytes, because no
//     stored geometry names those bytes). Both are asserted against the computed field below, naming the
//     field and both numbers, so a stale literal fails HERE -- not as a host golden that moved by 777 MiB
//     with nothing saying why.
//   * the representation. Every FP8 RowScale role has to be billed as [codes][one BF16 scale per row], the
//     bytes Buf::alloc is handed for it. An inventory that read the stored size instead is short by every
//     scale plane, which is the under-billing this task closes, and the scale-plane assertions below are
//     what notice it.
//   * the two accounts of a resident block. image_block_bytes derives a slot from the dims, the binder
//     computes one from nine bound geometries, and compute_resident_ledger refuses the two apart. This
//     suite asserts they are equal on the shipped artifact -- a derivation that agrees only on the host
//     side of its own definition is not an account.
//
// Skips (77) without INFERNIX_TEST_ARTIFACT / when the named artifact is absent, the same gate the loader
// gate beside it uses (test_image_dit_weights.cpp): this is host work, no GPU, no server, no device
// allocation -- the ledger is arithmetic over geometry records, and that is what makes it testable here.
#include "artifact/binder.h"
#include "artifact/reader.h"
#include "models/qwen_image/image_device_need.h"
#include "models/qwen_image/image_weights.h"
// The host suites' shipped inventory builder and the two constants it fills from. This suite is what ties
// them to the container, so it includes the header it checks rather than carrying a copy of the figures.
#include "models/qwen_image/vae_topology_fixture.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace qt = infernix::tests::qwen_image;

namespace {

using namespace infernix;
using namespace infernix::artifact;
using namespace infernix::models::qwen_image;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

void require_eq(std::uint64_t actual, std::uint64_t expected, const std::string& what) {
    if (actual != expected) {
        throw std::runtime_error(what + ": got " + std::to_string(actual) + " bytes (" +
                                std::to_string(actual / (1024ULL * 1024ULL)) + " MiB), expected " +
                                std::to_string(expected) + " bytes (" +
                                std::to_string(expected / (1024ULL * 1024ULL)) + " MiB)");
    }
}

void require_nonzero(std::uint64_t bytes, const std::string& what) {
    if (bytes == 0) {
        throw std::runtime_error(what + " is 0: an artifact that bound this has nothing accounted for it, "
                                       "and an admission priced on a zero resident term reserves nothing "
                                       "for weights that then occupy the device");
    }
}

// The device bytes one BF16 operand occupies: stored as-is. The independent account, written from the
// shapes the recipe declares -- deliberately NOT object_device_bytes, and NOT compute_resident_ledger's
// own loop, so an agreement here is a check rather than a tautology.
std::uint64_t bf16_bytes(std::uint64_t rows, std::uint64_t cols) { return rows * cols * 2ULL; }
std::uint64_t fp8_bytes(std::uint64_t rows, std::uint64_t cols) {
    return rows * cols + rows * 2ULL; // [codes][one BF16 scale per row]
}

void report(const char* name, std::uint64_t bytes) {
    std::cout << "  " << name << " = " << bytes << " bytes (" << (bytes / (1024ULL * 1024ULL)) << " MiB)\n";
}

} // namespace

int main() {
    try {
        const char* env = std::getenv("INFERNIX_TEST_ARTIFACT");
        if (env == nullptr || std::string_view(env).empty()) {
            std::cout << "INFERNIX_TEST_ARTIFACT unset; skipping resident-ledger gate\n";
            return 77;
        }
        const std::filesystem::path path(env);
        std::error_code ec;
        if (!std::filesystem::exists(path, ec)) {
            std::cout << "artifact absent; skipping resident-ledger gate: " << env << "\n";
            return 77;
        }

        // Bound exactly what a job binds, with the production binders, in one Binder -- the same combined
        // streamed-only plan the executor finishes. The ledger is then computed over the references that
        // plan resolved, so "bound" here means bound, not named.
        const Reader reader(path);
        Binder binder(reader);
        const DiTWeights       dit   = bind_dit(binder);
        const VaeWeights       vae   = bind_image_vae(binder);
        const TextTowerWeights tower = bind_text_encoder(binder);
        (void)std::move(binder).finish();

        const ResidentLedger ledger = compute_resident_ledger(reader, dit, vae, tower);

        std::cout << "resident ledger for " << path.string() << ":\n";
        report("dit_top_level_bytes", ledger.dit_top_level_bytes);
        report("block_slot_bytes", ledger.block_slot_bytes);
        report("vae_decoder_bytes", ledger.vae_decoder_bytes);
        report("vae_encoder_bytes", ledger.vae_encoder_bytes);
        report("text_tower_bytes", ledger.text_tower_bytes);
        report("unmodeled_bytes", ledger.unmodeled_bytes);
        report("inventory_bytes", ledger.inventory_bytes());
        report("total", ledger.total());

        // (a) Nothing in a real artifact's inventory is zero. A field at zero means the ledger stopped
        // reading a component, which is an admission that reserves nothing for weights that exist.
        require_nonzero(ledger.dit_top_level_bytes, "dit_top_level_bytes");
        require_nonzero(ledger.block_slot_bytes, "block_slot_bytes");
        require_nonzero(ledger.vae_decoder_bytes, "vae_decoder_bytes");
        require_nonzero(ledger.vae_encoder_bytes, "vae_encoder_bytes");
        require_nonzero(ledger.text_tower_bytes, "text_tower_bytes");
        require_nonzero(ledger.unmodeled_bytes, "unmodeled_bytes");

        // (b) The eight resident top-level uploads plus d_tnorm, priced from the dims by the closed form
        // the pipeline's allocation sites imply (image_pipeline.cu:938-945, image_pipeline.cu:795-796). This is the
        // independent account: it walks the shapes, not the bound references.
        const DiTDims& d = dit.dims;
        const std::uint64_t want_top =
            bf16_bytes(d.hidden, d.image_in) +                       // img_in
            fp8_bytes(d.hidden, d.context_in) +                      // txt_in_in
            fp8_bytes(d.hidden, d.hidden) +                           // txt_in_out
            bf16_bytes(d.hidden, kTimeEmbedInputDim) +               // time_linear_1
            bf16_bytes(d.hidden, d.hidden) +                          // time_linear_2
            bf16_bytes(4ULL * d.hidden, d.hidden) +                   // modulation
            bf16_bytes(d.hidden, d.hidden) +                          // norm_out
            bf16_bytes(d.image_out, d.hidden) +                       // proj_out
            d.context_in * 2ULL;                                      // txt_in_norm
        require_eq(ledger.dit_top_level_bytes, want_top, "dit_top_level_bytes");

        // (c) The decoder's bytes, pinned at what the shipped v5 container measures: 506140968 B, the
        // convolutions and norms of the decode chain this build runs, 482 MiB of the 3072 MiB inventory.
        // This is the figure the retired 3072 MiB constant hid -- it was a single hand-tuned number, so a
        // ledger that lost a decoder stage, or read the encoder as the whole VAE, billed the same 3072 MiB
        // and nothing noticed. Here it is one number, and the day the derivation moves, this names it.
        // (e) is the derivation check (table equality, container-free and container-bound); this is the
        // magnitude, so the pair says both that the account is computed and that it is the shipped one.
        require_eq(ledger.vae_decoder_bytes, 506140968ULL,
                   "vae_decoder_bytes (the shipped v5 decoder's measured resident bytes)");
        require(ledger.vae_decoder_bytes > 3ULL * ledger.vae_encoder_bytes,
                "vae_decoder_bytes is not the dominant VAE term: the decode chain this build runs is "
                "wider than the encode chain, and an inventory that mixed the two tables up shows here");

        // (d) The two accounts of a resident slot agree exactly. image_block_bytes derives it from the
        // dims; the binder computes it from nine bound geometries; equality is the seam.
        require_eq(ledger.block_slot_bytes, image_block_bytes(dit.dims), "block_slot_bytes");
        // And the scale planes are IN it: the same figure without them is what the ledger billed before
        // this change, and it is short by exactly the FP8 roles' rows, two bytes each.
        const std::uint64_t scales =
            (4ULL * d.hidden + 2ULL * d.intermediate + d.hidden) * 2ULL;
        require_eq(ledger.block_slot_bytes,
                   4ULL * d.hidden * d.hidden + 3ULL * d.intermediate * d.hidden + scales +
                       2ULL * d.head_dim * 2ULL,
                   "block_slot_bytes (codes + scale planes + the two BF16 norms)");

        // (e) The decoder and the encoder are the tables the binder binds, priced from the container as
        // well as from the table: the stamp bind_image_vae put on the topology, and the encoder list the
        // binder's add() loop walks, are the same bytes.
        require_eq(ledger.vae_decoder_bytes, vae.topology.weight_resident_bytes,
                   "the topology's resident stamp (it must BE the computed decoder bytes)");
        require_eq(ledger.vae_decoder_bytes, vae_decoder_resident_bytes(vae.topology),
                   "vae_decoder_bytes against the container-free operand-table derivation");
        require_eq(ledger.vae_encoder_bytes, vae_encoder_resident_bytes(),
                   "vae_encoder_bytes against the encoder table the binder binds from");

        // (f) The tower: the embedding table it dequantizes once and keeps, its final norm, and ONE
        // layer's roles -- not all 36, which the lane streams. This is the figure the host suite pins as
        // kShippedTextTowerBytes; the text component's config is not committed under tests/, so this is
        // the one resident field a host suite cannot derive on its own, and this is where it is checked.
        const std::uint64_t want_tower =
            fp8_bytes(tower.dims.vocab, tower.dims.hidden) +                // embed_tokens
            tower.dims.hidden * 2ULL +                                    // final_norm
            fp8_bytes(static_cast<std::uint64_t>(tower.dims.heads) * tower.dims.head_dim,
                      tower.dims.hidden) +                                // q
            2ULL * fp8_bytes(static_cast<std::uint64_t>(tower.dims.kv_heads) * tower.dims.head_dim,
                             tower.dims.hidden) +                         // k + v
            2ULL * tower.dims.head_dim * 2ULL +                           // query_norm + key_norm
            fp8_bytes(tower.dims.hidden,
                      static_cast<std::uint64_t>(tower.dims.heads) * tower.dims.head_dim) + // attn out
            2ULL * fp8_bytes(tower.dims.intermediate, tower.dims.hidden) +                 // gate + up
            fp8_bytes(tower.dims.hidden, tower.dims.intermediate) +                        // down
            2ULL * tower.dims.hidden * 2ULL;                              // the two layer norms
        require_eq(ledger.text_tower_bytes, want_tower, "text_tower_bytes");
        // ...and the figure the host suites bill with is THAT figure. Both host suites price their
        // certified rows from qt::shipped_resident_ledger, whose tower field is this literal, and the text
        // component's config is not committed under tests/, so they cannot derive it -- they take it on
        // trust, and this is where the trust is paid for. A literal that stops matching the container
        // fails here, naming the field and both numbers; the host goldens moving by 777 MiB is the symptom
        // this check exists to explain, not the check.
        require_eq(ledger.text_tower_bytes, qt::kShippedTextTowerBytes,
                   "text_tower_bytes against the host fixture literal "
                   "tests/models/qwen_image/vae_topology_fixture.h::kShippedTextTowerBytes, which "
                   "tests/test_image_device_need.cpp and tests/models/qwen_image/"
                   "test_image_vae_topology.cpp price every certified row from");

        // (g) The inventory is the sum of its parts, and the slot is not inside it: a two-slot route pays
        // for two, not three.
        require_eq(ledger.inventory_bytes(),
                   ledger.dit_top_level_bytes + ledger.vae_decoder_bytes + ledger.vae_encoder_bytes +
                       ledger.text_tower_bytes + ledger.unmodeled_bytes,
                   "inventory_bytes (the five fields the job holds once)");
        require_eq(ledger.total(), ledger.inventory_bytes() + ledger.block_slot_bytes,
                   "total (the inventory plus one slot, the ledger multiplying the rest)");

        // (h) The retired calibration is not hiding as a new constant: the resident term the ledger
        // produces for the shipped route has to be the bytes the artifact accounts for, plus the one
        // measured stamp, and the stamp is what the old 3072 MiB left over once the artifact's own bytes
        // were counted. Printed so the cert re-pin (task 5) can read the figure off a run.
        // The stamp is asserted for a NARROWER reason than the tower's figure above, and the difference is
        // the point. The tower's bytes are derivable from bound geometry, so :208 is a real cross-check
        // against the fixture's literal. This stamp's VALUE cannot be checked from the container at all:
        // it is the measured residue of the route -- bytes this build allocates that no stored geometry
        // names -- so nothing here can answer for the number, and the cert's measured peak (task 5) is its
        // only evidence. What this check is, is a tripwire on the WIRING: compute_resident_ledger stamps
        // the field from kImageResidentUnmodeledBytes (image_weights.cpp:866), so the ledger's own
        // unmodeled term is that constant by construction, and an as-is equality check on the value is
        // vacuous. It earns its place by failing when production stops stamping the field -- zeroing the
        // term, deriving it from geometry, moving it out of the inventory, renaming the constant -- which
        // would otherwise surface as a host golden that moved by the stamp's bytes with nothing naming it.
        require_eq(ledger.unmodeled_bytes, kImageResidentUnmodeledBytes,
                   "unmodeled_bytes is still stamped from kImageResidentUnmodeledBytes (a wiring check: "
                   "the figure itself is a measurement, not an artifact-derived quantity)");
        const std::uint64_t resident_term =
            ledger.inventory_bytes() + kImageResidentBlocks * ledger.block_slot_bytes;
        report("resident_weights (2 slots)", resident_term);
        report("kImageResidentUnmodeledBytes", kImageResidentUnmodeledBytes);

        // (i) The prompt tower's ACTIVATIONS, against the bound tower's own geometry.
        //
        // The ledger bills the tower's nineteen device buffers (text_tower.cu:196-242) -- ten sD-wide
        // planes, three at the KV width, three at the MLP width, plus the position table, the pad indexes,
        // the deepstack taps and the rope inverse -- inside ImageDeviceNeed::latent_and_velocity. The
        // request carries no TextTowerDims and must not grow one: a field the serving layer does not fill
        // is an activation the admission stops reserving, which is the exact class of hole this ledger
        // exists to close. So the ledger prices those planes at the widest widths its fields allow -- the
        // DiT's context_in for the tower's hidden, the same context_in for the KV planes (a GQA tower's
        // kv_heads*head_dim cannot exceed its hidden), the DiT's intermediate for the MLP planes -- and its
        // comment claims each is an upper bound, never a shortfall.
        //
        // That claim is about the ARTIFACT, and only this suite can read the artifact: the host suites have
        // no container, which is why they take the tower's resident bytes on trust from the fixture and this
        // file pays for that trust. A tower whose hidden, KV width or MLP width outgrows the width the
        // ledger bills is a tower whose activations the admission reserves less than it allocates, and it
        // fails HERE on the bound geometry, naming all six numbers.
        const std::uint64_t t_hidden = tower.dims.hidden;
        const std::uint64_t t_kv     = static_cast<std::uint64_t>(tower.dims.kv_heads) * tower.dims.head_dim;
        const std::uint64_t t_mlp    = tower.dims.intermediate;
        const std::uint64_t billed_hidden = dit.dims.context_in;
        const std::uint64_t billed_mlp =
            dit.dims.intermediate > billed_hidden ? dit.dims.intermediate : billed_hidden;
        require_eq(t_hidden, billed_hidden,
                   "the width the ledger bills the tower's ten sD planes at IS the bound tower's hidden "
                   "(the DiT's context_in, the width bind_dit demands txt_in_in at)");
        // t_kv is kv_heads*head_dim: a COLUMN count, the width of one plane's row. The bytes a row of it
        // costs are t_kv * 2 (BF16), which is what the live-set figure below multiplies by, and the
        // comparison here is width against width -- the label used to call the column count "bytes/row",
        // which is a factor of two off and named the wrong thing in the failure line.
        require(t_kv <= billed_hidden,
                "the ledger bills the tower's three sKV planes at the hidden; a tower whose "
                "kv_heads*head_dim exceeds it is under-reserved: kv width " + std::to_string(t_kv) +
                    " columns, billed width " + std::to_string(billed_hidden) +
                    " columns (a row of that plane is " + std::to_string(t_kv * 2ULL) + " bytes)");
        require(t_mlp <= billed_mlp,
                "the ledger bills the tower's three sI planes at the wider of the DiT's intermediate and "
                "the hidden; a tower with a wider MLP is under-reserved: tower intermediate " +
                    std::to_string(t_mlp) + " columns, billed width " + std::to_string(billed_mlp));
        {
            // The same contract in one figure: what the tower really allocates for the certified row, and
            // what the term that bills it reserves. base is the part of latent_and_velocity that is not the
            // tower -- the [ref+target] latent, its projected hidden, the three text stages, the latent the
            // decode is handed -- all read off the bound dims, so what is left is the tower's share.
            constexpr std::uint64_t kRows = 32; // the certified 768x768 text32 row
            const std::uint64_t true_live =
                10ULL * kRows * t_hidden * 2ULL + 3ULL * kRows * t_kv * 2ULL +
                3ULL * kRows * t_mlp * 2ULL + 3ULL * kRows * 4ULL + 1024ULL;
            const std::uint64_t target = 48ULL * 48ULL; // ImageGeometry::derive(768, 768).tokens
            const std::uint64_t base =
                target * dit.dims.image_in * 2ULL + target * dit.dims.hidden * 2ULL +
                3ULL * kRows * dit.dims.hidden * 2ULL +
                static_cast<std::uint64_t>(dit.dims.image_in) * 48ULL * 48ULL * 2ULL;
            const ImageDeviceNeedRequest req{
                .geometry        = ImageGeometry::derive(768, 768),
                .dims            = dit.dims,
                .text_tokens     = static_cast<std::uint32_t>(kRows),
                .blocks_resident = kImageResidentBlocks,
                .vae             = vae.topology,
                .resident        = ledger,
            };
            const std::uint64_t billed = image_device_need(req).latent_and_velocity - base;
            require(billed >= true_live,
                    "the ledger's tower share under-reserves the bound tower's live set: billed " +
                        std::to_string(billed) + " bytes for " + std::to_string(kRows) +
                        " prompt rows, the tower allocates " + std::to_string(true_live));
            std::cout << "  prompt tower: billed " << billed << " bytes >= the bound tower's live "
                      << true_live << " bytes at " << kRows << " rows (hidden " << t_hidden << ", kv "
                      << t_kv << ", mlp " << t_mlp << ")\n";
        }

        std::cout << "image resident-ledger gate passed: dit_top=" << ledger.dit_top_level_bytes
                  << " slot=" << ledger.block_slot_bytes << " vae_dec=" << ledger.vae_decoder_bytes
                  << " vae_enc=" << ledger.vae_encoder_bytes << " tower=" << ledger.text_tower_bytes
                  << " unmodeled=" << ledger.unmodeled_bytes << " resident=" << resident_term << "\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "image resident-ledger gate FAILED: " << error.what() << "\n";
        return 1;
    }
}

// Oracle for the FULL Qwen-Image-2.1 DiT top level (num_layers=1 build): the host-side joint
// assembly from the PRODUCTION modules, plus a naive-float32 re-derivation of the upstream forward.
//
// WHAT IS COMPARED, and what is NOT, per the lane's own rule that a suite must not certify a thing it
// never calls:
//   * COMPARED AGAINST PRODUCTION (the "PRODUCTION LEG" below, all host-callable infernix_qwen_image):
//     the DiT joint mask from build_img_mask (src/models/qwen_image/img_mask.cpp), gated for exact
//     equality against the dumped in_img_mask; the joint text+image repeat_interleave assembly from
//     build_joint_layout (joint_layout.cpp) -- its repeats, its expanded image-pad mask, its img_in
//     scatter rows and its modulation split -- gated for exact equality against the assembly this file
//     performs by hand; and the 3-axis RoPE positional grid from build_joint_rope (rope.cpp), gated at
//     the a-priori 1e-2 anchor tolerance infernix_image_rope_prod_test uses for this same dumped
//     geometry. A change to img_mask.cpp, joint_layout.cpp or rope.cpp fails this suite, naming the
//     row it moved on. The scatter-row gate is the one that matters most: the joint-sequence
//     text-index defect this lane shipped with put the text rows on pad-token embeddings, and it was
//     invisible precisely because nothing compared the map against the placement.
//   * NOT compared against production: the projections, the timestep embedding, the modulation, the
//     block, and the norm_out/proj_out tail. Those are the engine's CUDA legs -- run_block
//     (dit_block.cpp) and run_image_job (image_pipeline.cu) -- which cannot execute in a host process.
//     They are qualified on device against this same dump by
//     infernix_image_toplevel_prod_cuda_test and infernix_image_pipeline_prod_cuda_test. The float32
//     graph this file re-derives qualifies the UPSTREAM reference's self-consistency (the numbers every
//     on-device gate in the lane is measured against), and it passes with the engine broken. It is
//     stated this way rather than described as qualifying the forward.
//
// Needs the oracle .npy dump (INFERNIX_IMAGE_ORACLE = the dir holding tensors/,
// tensors_toplevel_weights/, tensors_block_weights/). Skips (77) when absent.

#include "models/qwen_image/img_mask.h"
#include "models/qwen_image/joint_layout.h"
#include "models/qwen_image/rope.h"
#include "qwen_image_oracle_ref.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <vector>

namespace qo = qioracle;
namespace qi = infernix::models::qwen_image;

int main() {
    const char* root_env = std::getenv("INFERNIX_IMAGE_ORACLE");
    if (root_env == nullptr || root_env[0] == '\0') {
        std::printf("SKIP: INFERNIX_IMAGE_ORACLE not set\n");
        return 77;
    }
    const std::string root(root_env);
    const std::string T = qo::join(root, "tensors");
    const std::string TW = qo::join(root, "tensors_toplevel_weights");
    const std::string BW = qo::join(root, "tensors_block_weights");

    auto F = [&](const std::string& dir, const std::string& name) { return qo::read_npy(qo::join(dir, name)).floats(); };

    // ---- constants (from tensors/manifest.json) ----
    const std::size_t D = 4096;
    const std::size_t heads = 32;
    const std::size_t head_dim = D / heads;    // 128
    const float EPS = 1e-6F;
    const std::size_t text_prefix = 8;
    const std::size_t H = 8, W = 8;
    const std::size_t img_tokens = H * W;      // 64
    const std::size_t slots = 16;              // target_tokens / 4
    const std::size_t vlm = text_prefix + slots;  // 24
    const std::size_t S = text_prefix + img_tokens;  // 72
    const std::size_t td = 256;
    const double time_factor = 1000.0;

    // ---- inputs ----
    const std::vector<float> in_hidden = F(T, "in_hidden_states.npy");       // [64,64]
    const std::vector<float> in_enc = F(T, "in_encoder_hidden_states.npy");  // [8,4096]
    const std::vector<float> in_t = F(T, "in_timestep.npy");                 // [1]
    const std::vector<std::uint8_t> in_mask = qo::read_npy(qo::join(T, "in_img_mask.npy")).bools();  // [24]

    // ---- toplevel weights ----
    const std::vector<float> w_img_in = F(TW, "toplevel_img_in_weight.npy");                    // [4096,64]
    const std::vector<float> w_tnorm = F(TW, "toplevel_txt_in_text_norm_weight.npy");           // [4096]
    const std::vector<float> w_in_layer = F(TW, "toplevel_txt_in_in_layer_weight.npy");         // [4096,4096]
    const std::vector<float> w_out_layer = F(TW, "toplevel_txt_in_out_layer_weight.npy");       // [4096,4096]
    const std::vector<float> w_tl1 = F(TW, "toplevel_time_text_embed_timestep_embedder_linear_1_weight.npy");  // [4096,256]
    const std::vector<float> w_tl2 = F(TW, "toplevel_time_text_embed_timestep_embedder_linear_2_weight.npy");  // [4096,4096]
    const std::vector<float> w_mod = F(TW, "toplevel_modulation_1_weight.npy");                 // [16384,4096]
    const std::vector<float> w_nolin = F(TW, "toplevel_norm_out_linear_weight.npy");            // [4096,4096]
    const std::vector<float> w_proj = F(TW, "toplevel_proj_out_weight.npy");                    // [64,4096]

    // ---- block-0 weights (owned so the BlockWeights pointers stay valid) ----
    qo::BlockWeights bw;
    static std::vector<std::vector<float>> owned;
    owned.reserve(9);
    owned.push_back(F(BW, "blk0_attn_to_q_weight.npy"));
    owned.push_back(F(BW, "blk0_attn_to_k_weight.npy"));
    owned.push_back(F(BW, "blk0_attn_to_v_weight.npy"));
    owned.push_back(F(BW, "blk0_attn_to_out_0_weight.npy"));
    owned.push_back(F(BW, "blk0_attn_norm_q_weight.npy"));
    owned.push_back(F(BW, "blk0_attn_norm_k_weight.npy"));
    owned.push_back(F(BW, "blk0_img_mlp_proj_weight.npy"));
    owned.push_back(F(BW, "blk0_img_mlp_gate_layer_weight.npy"));
    owned.push_back(F(BW, "blk0_img_mlp_out_weight.npy"));
    bw.to_q = &owned[0];
    bw.to_k = &owned[1];
    bw.to_v = &owned[2];
    bw.to_out = &owned[3];
    bw.norm_q = &owned[4];
    bw.norm_k = &owned[5];
    bw.mlp_proj = &owned[6];
    bw.mlp_gate = &owned[7];
    bw.mlp_out = &owned[8];

    int failures = 0;
    auto check = [&](const char* name, const std::vector<float>& got, const std::vector<float>& ref, double tol) {
        const double r = qo::rel_fro(got, ref);
        const bool ok = (r < tol) && std::isfinite(r);
        std::printf("  %-16s rel_fro=%.3e  tol=%.1e  %s\n", name, r, tol, ok ? "OK" : "FAIL");
        if (!ok) ++failures;
    };

    // ---- img_in ----
    std::vector<float> hs_img;
    qo::matmul_xwt(in_hidden, w_img_in, hs_img, img_tokens, D, 64);
    check("img_in", hs_img, F(T, "img_in.npy"), 2e-3);

    // ---- txt_in (ZeroCenterRMSNorm -> in_layer -> gelu(tanh) -> out_layer) ----
    std::vector<float> tn, tmid;
    qo::zerocenter_rmsnorm(in_enc, tn, w_tnorm, EPS);
    qo::matmul_xwt(tn, w_in_layer, tmid, text_prefix, D, D);
    for (float& x : tmid) x = qo::gelu_tanh(x);
    std::vector<float> txt_out;
    qo::matmul_xwt(tmid, w_out_layer, txt_out, text_prefix, D, D);
    check("txt_in", txt_out, F(T, "txt_in.npy"), 2e-3);

    // ---- timestep embedding with causal_condition t-doubling: rows [t, 0] ----
    std::vector<float> tvec = {in_t[0], 0.0F};
    std::vector<float> tproj = qo::temporal_timesteps(tvec, td, time_factor);  // [2,256]
    std::vector<float> temb_a, temb;
    qo::matmul_xwt(tproj, w_tl1, temb_a, 2, D, td);
    for (float& x : temb_a) x = qo::silu(x);
    qo::matmul_xwt(temb_a, w_tl2, temb, 2, D, D);  // [2,4096]
    check("temb", temb, F(T, "temb.npy"), 2e-3);

    // ---- global modulation = Linear(SiLU(temb)), [2, 4D] ----
    std::vector<float> silu_temb(temb.size());
    for (std::size_t i = 0; i < temb.size(); ++i) silu_temb[i] = qo::silu(temb[i]);
    std::vector<float> modulation;
    qo::matmul_xwt(silu_temb, w_mod, modulation, 2, 4 * D, D);
    check("modulation", modulation, F(T, "modulation.npy"), 2e-3);

    // ---- token metadata + RoPE positional grid ----
    std::vector<std::uint8_t> tmask(S);
    for (std::size_t s = 0; s < S; ++s) tmask[s] = (s >= text_prefix) ? 1 : 0;
    const std::vector<std::uint8_t> ref_tmask = qo::read_npy(qo::join(T, "block_target_mask.npy")).bools();
    {
        int tm_bad = 0;
        for (std::size_t s = 0; s < S; ++s) if ((ref_tmask[s] ? 1 : 0) != tmask[s]) ++tm_bad;
        std::printf("  %-16s mismatches=%d  %s\n", "target_mask", tm_bad, tm_bad ? "FAIL" : "OK");
        if (tm_bad) ++failures;
    }
    const std::vector<float> rot = qo::build_rope(text_prefix, H, W);  // [72,64] re/im interleaved
    check("rotary", rot, F(T, "block_rotary.npy"), 5e-3);

    // ---- joint assembly: [txt_out(8), zeros(16)] repeat_interleave([1*8,4*16]) + place img_in ----
    std::vector<std::size_t> repeats(vlm);
    for (std::size_t i = 0; i < vlm; ++i) repeats[i] = in_mask[i] ? 4 : 1;
    std::vector<float> joint_rows(vlm * D, 0.0F);
    for (std::size_t r = 0; r < text_prefix; ++r)
        for (std::size_t d = 0; d < D; ++d) joint_rows[r * D + d] = txt_out[r * D + d];
    // remaining slots stay zero
    std::vector<float> block_in(S * D, 0.0F);
    std::vector<std::uint8_t> ipad(S, 0);
    {
        std::size_t pos = 0;
        for (std::size_t r = 0; r < vlm; ++r) {
            for (std::size_t k = 0; k < repeats[r]; ++k, ++pos) {
                ipad[pos] = in_mask[r] ? 1 : 0;
                for (std::size_t d = 0; d < D; ++d) block_in[pos * D + d] = joint_rows[r * D + d];
            }
        }
        qo::require(pos == S, "joint expansion length mismatch");
    }
    {
        std::size_t it = 0;
        for (std::size_t s = 0; s < S; ++s) {
            if (!ipad[s]) continue;
            for (std::size_t d = 0; d < D; ++d) block_in[s * D + d] = hs_img[it * D + d];
            ++it;
        }
        qo::require(it == img_tokens, "image placement count mismatch");
    }
    check("block_in", block_in, F(T, "block_in.npy"), 2e-3);

    // =============== PRODUCTION LEG: what the engine itself owns of this forward ==================
    // The graph above is this file's naive-float32 re-derivation of the upstream top level; it passes
    // with the engine broken. What the engine owns on the host -- the joint mask, the joint index map
    // (repeats, the img_in scatter rows, the modulation split), and the rope table -- is called from
    // production here and gated against the same dump and against the assembly above, so a change in
    // src/models/qwen_image/img_mask.cpp, joint_layout.cpp or rope.cpp fails this suite. The production
    // CUDA legs of this forward (the img_in/txt_in/time-embed projections, the block, the
    // norm_out/proj_out tail) are run_block (dit_block.cpp) + run_image_job (image_pipeline.cu), which
    // cannot execute in a host process; they are qualified on device against this same dump by
    // infernix_image_toplevel_prod_cuda_test and infernix_image_pipeline_prod_cuda_test.
    {
        const qi::DitRopeAxes axes{{16, 56, 56}};

        // (1) The DiT joint mask, from the production rule (base rows ++ target_slots ones), against
        // the dumped in_img_mask. Exact: a 0/1 map has no tolerance to discuss.
        const std::vector<std::uint8_t> base(in_mask.begin(), in_mask.begin() + text_prefix);
        const std::vector<std::uint8_t> prod_mask =
            qi::build_img_mask(base.data(), 1, static_cast<int>(text_prefix), static_cast<int>(slots));
        {
            std::size_t bad = 0, first = 0;
            if (prod_mask.size() != vlm) { bad = 1; }
            else {
                for (std::size_t i = 0; i < vlm; ++i) {
                    if ((prod_mask[i] ? 1 : 0) != (in_mask[i] ? 1 : 0)) { if (bad == 0) first = i; ++bad; }
                }
            }
            std::printf("  %-16s mismatches=%zu of %zu  %s\n", "prod img_mask", bad, vlm,
                        bad ? "FAIL" : "OK");
            if (bad) {
                std::printf("      first at base row %zu: production %d, dump %d\n", first,
                            first < prod_mask.size() ? (prod_mask[first] ? 1 : 0) : -1,
                            first < vlm ? (in_mask[first] ? 1 : 0) : -1);
                ++failures;
            }
        }

        // (2) The joint index map, from production, against the assembly the file just did by hand.
        const std::vector<qi::ImageShape> shapes{qi::ImageShape{1, static_cast<long long>(H),
                                                               static_cast<long long>(W)}};
        const qi::JointLayout layout = qi::build_joint_layout(
            axes, std::span<const std::uint8_t>(in_mask.data(), vlm),
            std::span<const qi::ImageShape>(shapes));
        {
            int bad = 0;
            if (layout.expanded_len != static_cast<long long>(S)) {
                std::printf("  %-16s FAIL (production expanded_len %lld, the dump's S %zu)\n",
                            "prod expanded", layout.expanded_len, S);
                ++bad;
            }
            std::vector<long long> want_pad(S), want_scatter(S), want_target(S);
            for (std::size_t s = 0; s < S; ++s) {
                want_pad[s] = ipad[s] ? 1 : 0;
                want_target[s] = tmask[s] ? 1 : 0;
            }
            {
                std::size_t it = 0;
                for (std::size_t s = 0; s < S; ++s) {
                    want_scatter[s] = ipad[s] ? static_cast<long long>(it++) : -1LL;
                }
            }
            const auto cmp_u8 = [&](const char* name, const std::vector<std::uint8_t>& got,
                                    const std::vector<long long>& want) {
                std::size_t diff = 0, first = 0;
                if (got.size() != want.size()) { ++diff; }
                else for (std::size_t i = 0; i < got.size(); ++i)
                    if ((got[i] ? 1 : 0) != want[i]) { if (diff == 0) first = i; ++diff; }
                std::printf("  %-16s mismatches=%zu of %zu  %s\n", name, diff, want.size(),
                            diff ? "FAIL" : "OK");
                if (diff) {
                    std::printf("      first at %zu: local %lld, production %d\n", first, want[first],
                        first < got.size() ? (got[first] ? 1 : 0) : -1);
                    ++bad;
                }
            };
            const auto cmp_i32 = [&](const char* name, const auto& got,
                                     const std::vector<long long>& want) {
                std::size_t diff = 0, first = 0;
                if (got.size() != want.size()) { ++diff; }
                else for (std::size_t i = 0; i < got.size(); ++i)
                    if (static_cast<long long>(got[i]) != want[i]) { if (diff == 0) first = i; ++diff; }
                std::printf("  %-16s mismatches=%zu of %zu  %s\n", name, diff, want.size(),
                            diff ? "FAIL" : "OK");
                if (diff) {
                    std::printf("      first at %zu: local %lld, production %d\n", first, want[first],
                        first < got.size() ? got[first] : 0);
                    ++bad;
                }
            };
            cmp_i32("prod repeats", layout.repeats,
                    std::vector<long long>(repeats.begin(), repeats.end()));
            cmp_u8("prod img_pad", layout.expanded_image_pad_mask, want_pad);
            cmp_i32("prod scatter", layout.scatter_row, want_scatter);
            cmp_u8("prod target", layout.target_token_mask, want_target);
            // (3) The rope table the forward feeds the block: production's, against the dumped one.
            // Tolerance 1e-2 is infernix_image_rope_prod_test's a-priori anchor for this same dumped
            // geometry (8 text rows, an 8x8 grid), copied, not narrowed.
            const std::vector<float> prod_rot =
                qi::build_joint_rope(axes, static_cast<int>(text_prefix), static_cast<int>(H),
                                     static_cast<int>(W));
            const std::vector<float> dumped_rot = F(T, "block_rotary.npy");
            if (prod_rot.size() != S * 128 || dumped_rot.size() != S * 128) {
                std::printf("  %-16s FAIL (prod %zu, dumped %zu, expected %zu)\n", "prod rope",
                            prod_rot.size(), dumped_rot.size(), S * 128);
                ++bad;
            } else {
                double d_sq = 0.0, r_sq = 0.0;
                for (std::size_t i = 0; i < prod_rot.size(); ++i) {
                    const double dv = static_cast<double>(prod_rot[i]) - static_cast<double>(dumped_rot[i]);
                    d_sq += dv * dv;
                    r_sq += static_cast<double>(dumped_rot[i]) * static_cast<double>(dumped_rot[i]);
                }
                const double rel = std::sqrt(d_sq) / (std::sqrt(r_sq) + 1e-30);
                std::printf("  %-16s rel=%.3e  tol=%.1e  %s\n", "prod rope", rel, 1e-2,
                            (rel < 1e-2 && std::isfinite(rel)) ? "OK" : "FAIL");
                if (!(rel < 1e-2 && std::isfinite(rel))) ++bad;
            }
            failures += bad;
        }
    }
        // =============== END PRODUCTION LEG ========================================================

    // ---- the block (already independently qualified) ----
    std::vector<float> block_out;
    qo::block_forward(block_in, modulation, rot, tmask, bw, S, D, heads, text_prefix, EPS, block_out);
    check("block_out", block_out, F(T, "block_out.npy"), 2e-3);

    // ---- norm_out (scale-only AdaLayerNormContinuous) ----
    std::vector<float> nlin, scale_sel, normed, norm_outv;
    qo::matmul_xwt(silu_temb, w_nolin, nlin, 2, D, D);
    scale_sel.assign(S * D, 0.0F);
    for (std::size_t s = 0; s < S; ++s) {
        const std::size_t row = tmask[s] ? 0 : 1;
        for (std::size_t d = 0; d < D; ++d) scale_sel[s * D + d] = nlin[row * D + d];
    }
    qo::layernorm(block_out, normed, S, D, EPS);
    norm_outv.assign(S * D, 0.0F);
    for (std::size_t i = 0; i < S * D; ++i) norm_outv[i] = normed[i] * (1.0F + scale_sel[i]);
    check("norm_out", norm_outv, F(T, "norm_out.npy"), 2e-3);

    // ---- proj_out -> sample ----
    std::vector<float> sample;
    qo::matmul_xwt(norm_outv, w_proj, sample, S, 64, D);
    check("sample", sample, F(T, "sample.npy"), 2e-3);

    if (failures) {
        std::printf("IMAGE_FORWARD_TEST: FAIL (%d stage(s))\n", failures);
        return 1;
    }
    std::printf("IMAGE_FORWARD_TEST: PASS (S=%zu D=%zu heads=%zu head_dim=%zu prefix=%zu)\n", S, D, heads, head_dim, text_prefix);
    return 0;
}

// Qualification of the PRODUCTION Qwen-Image-2.1 flow-match schedule (FlowMatchEulerDiscreteScheduler)
// against an independent float32 re-derivation and the upstream dump.
//
// WHAT IS COMPARED, and against what, per section, because the file has three subjects and the reader
// must be able to tell them apart:
//   * SECTIONS 1-3 (mu, sigmas, timesteps) compare the PRODUCTION schedule --
//     infernix::models::qwen_image::calculate_shift + build_schedule (src/models/qwen_image/scheduler.cpp)
//     built from the SchedulerConstants the PRODUCTION reader read out of the COMMITTED artifact document
//     (tests/convert/fixtures/qwen_image_scheduler_config.json, through read_scheduler_config) -- against
//     TWO things: an independent naive-float32 re-derivation kept in this file (bit-for-bit, the same
//     arithmetic restated, which is what makes a production drift show as a difference rather than as a
//     tautology), and the upstream diffusers dump in oracle/tensors_scheduler/ (rel_fro, the external
//     anchor). A change to the production schedule therefore fails this suite; that is the point.
//   * SECTION 4 (the Euler step) is NOT production-qualified here. The production step rule
//     prev = sample + (sigma_next - sigma) * model_output is applied inside the CUDA denoise loop
//     (src/models/qwen_image/image_pipeline.cu) and is qualified on device by
//     infernix_image_pipeline_prod_cuda_test. What section 4 checks is this file's own float32
//     re-derivation of that rule against the dumped trajectory -- an external check of the RULE as
//     stated, with no production code in the loop. It is kept because the rule is the sampler's
//     contract, not because it certifies the engine.
//   * The six scheduler constants are NOT literals of this file any more: they arrive from the
//     production reader over the committed document (the block below that pins them against the values
//     the dump was generated with, so a document that moved fails here and says which number moved).
//
// The initial latent (traj[0]) and the per-step model_output (noise_pred) are the sampler's INPUTS and
// are read straight from the dump -- this suite qualifies the step RULE and the schedule, not NumPy's
// RNG. The reference trajectory comes from the real diffusers scheduler.
//
// Skips (77) when INFERNIX_IMAGE_ORACLE is unset. Host-only: no GPU, no artifact, no server.

#include "models/qwen_image/image_job.h"
#include "models/qwen_image/scheduler.h"
#include "qwen_image_oracle_ref.h"
#include "scheduler_constants_fixture.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

namespace qo = qioracle;
namespace qi = infernix::models::qwen_image;

// The geometry the dump was generated for (oracle/tensors_scheduler/manifest.json): 50 steps, the
// 4096-token latent grid the dump's schedule is shifted at, an 8-element per-step vector. These are
// properties of the DUMP, not of the schedule, so they stay here.
static const std::size_t kN = 50, kImageSeq = 4096, kD = 8;

// The six scheduler values the dump was generated with, as recorded in
// oracle/tensors_scheduler/manifest.json. They are the EXPECTED side of a pin, not the input: the
// schedule below is built from the constants the PRODUCTION reader reads out of the committed
// artifact document, and section 0 requires the two to agree, naming the field that moved. A document
// that drifted from the dump therefore fails this suite instead of silently retargeting it.
struct DumpConstants { const char* key; double got; double want; };
static constexpr double kDumpBaseSeq = 256.0, kDumpMaxSeq = 8192.0;
static constexpr double kDumpBaseShift = 0.5, kDumpMaxShift = 0.9;
static constexpr double kDumpNumTrain = 1000.0, kDumpShiftTerminal = 0.02;

int main() {
    // The production leg (sections 0-3: the committed document, the production constants, the
    // production schedule against this file's independent re-derivation) needs NO external data and
    // runs FIRST, unconditionally: it must not be reachable only on a machine that happens to hold the
    // upstream dump. The dump-gated external anchors follow it, and skip (77) without INFERNIX_IMAGE_ORACLE.
    int failures = 0;
    auto check = [&](const char* name, double r, double tol) {
        const bool ok = (r < tol) && std::isfinite(r);
        std::printf("  %-16s rel=%.3e  tol=%.1e  %s\n", name, r, tol, ok ? "OK" : "FAIL");
        if (!ok) ++failures;
    };
    // Bit-for-bit agreement between the PRODUCTION schedule and this file's independent re-derivation.
    // The two are written from the same spec in two places, so equality is the discriminator: it fails
    // when scheduler.cpp changes its arithmetic and the dump's 2e-5 tolerance would absorb the move.
    auto check_bits = [&](const char* name, const std::vector<float>& prod,
                          const std::vector<float>& local, const char* field,
                          std::size_t local_index) {
        std::size_t bad = 0;
        std::size_t first = 0;
        if (prod.size() != local.size()) {
            std::printf("  %-16s FAIL (production %s has %zu entries, the re-derivation %zu)\n", name,
                        field, prod.size(), local.size());
            ++failures;
            return;
        }
        for (std::size_t i = 0; i < prod.size(); ++i) {
            if (prod[i] != local[i]) { if (bad == 0) first = i; ++bad; }
        }
        std::printf("  %-16s mismatches=%zu of %zu  %s\n", name, bad, prod.size(),
                    bad == 0 ? "OK" : "FAIL");
        if (bad != 0) {
            std::printf("      first at %s[%zu]: production %.9g, re-derivation %.9g\n", field, first,
                        static_cast<double>(prod[first]), static_cast<double>(local[local_index + first]));
            ++failures;
        }
    };

    // ---- 0. the constants the schedule is built from: the PRODUCTION reader over the committed ----
    // ----    artifact document, pinned against the values the dump was generated with.            ----
    qi::SchedulerConstants cfg;
    try {
        cfg = infernix::tests::qwen_image::scheduler_constants_from_artifact();
    } catch (const std::exception& error) {
        std::printf("  %-16s FAIL (%s)\n", "artifact-fixture", error.what());
        std::printf("IMAGE_SCHEDULER_TEST: FAIL (1 stage(s))\n");
        return 1;
    }
    {
        const DumpConstants pins[] = {
            {"base_image_seq_len",  static_cast<double>(cfg.base_image_seq_len),  kDumpBaseSeq},
            {"base_shift",          cfg.base_shift,                               kDumpBaseShift},
            {"max_image_seq_len",   static_cast<double>(cfg.max_image_seq_len),   kDumpMaxSeq},
            {"max_shift",           cfg.max_shift,                                kDumpMaxShift},
            {"num_train_timesteps", static_cast<double>(cfg.num_train_timesteps), kDumpNumTrain},
            {"shift_terminal",      cfg.shift_terminal,                           kDumpShiftTerminal},
        };
        for (const auto& p : pins) {
            const bool ok = (p.got == p.want);
            std::printf("  %-16s got=%.10g want=%.10g  %s\n", p.key, p.got, p.want, ok ? "OK" : "FAIL");
            if (!ok) ++failures;
        }
        if (failures) {
            std::printf("IMAGE_SCHEDULER_TEST: FAIL (%d stage(s)) -- the committed scheduler document no "
                        "longer describes the dump this suite is qualified against\n", failures);
            return 1;
        }
    }
    const double kBaseSeq = static_cast<double>(cfg.base_image_seq_len);
    const double kMaxSeq  = static_cast<double>(cfg.max_image_seq_len);
    const double kBaseShift = cfg.base_shift;
    const double kMaxShift  = cfg.max_shift;
    const double kNumTrain  = static_cast<double>(cfg.num_train_timesteps);
    const double kShiftTerminal = cfg.shift_terminal;

    // ---- 1. calculate_shift (linear on image_seq_len) -> mu: PRODUCTION against the re-derivation ----
    const double m = (kMaxShift - kBaseShift) / (kMaxSeq - kBaseSeq);
    const double b = kBaseShift - m * kBaseSeq;
    const double mu_local = static_cast<double>(kImageSeq) * m + b;
    const double mu = qi::calculate_shift(cfg, kImageSeq); // the schedule the serve route draws with
    const bool mu_ok = (mu == mu_local);
    std::printf("  %-16s production=%.10f re-derivation=%.10f  %s\n", "mu", mu, mu_local,
                mu_ok ? "OK" : "FAIL");
    if (!mu_ok) ++failures;

    // ---- 2. input sigmas: np.linspace(1, 1/N, N) ----
    std::vector<double> sig_in(kN);
    for (std::size_t i = 0; i < kN; ++i)
        sig_in[i] = 1.0 + (1.0 / static_cast<double>(kN) - 1.0) * static_cast<double>(i) / static_cast<double>(kN - 1);

    // ---- 3. dynamic exponential shift + stretch-to-terminal, in float32 (the pipeline boundary) ----
    // The re-derivation, kept as the independent side of the production comparison below.
    const float emu = static_cast<float>(std::exp(mu_local));
    std::vector<float> sig32(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        const float t = static_cast<float>(sig_in[i]);          // set_timesteps casts to float32
        const float inv = 1.0F / t - 1.0F;                       // (1/t - 1)**1.0
        sig32[i] = emu / (emu + inv);                            // time_shift_exponential(mu, 1.0, t)
    }
    // stretch_shift_to_terminal: scale = (1 - t[-1]) / (1 - shift_terminal)
    const float one_minus_last = 1.0F - sig32[kN - 1];
    const float scale = one_minus_last / (1.0F - static_cast<float>(kShiftTerminal));
    std::vector<float> sigmas(kN + 1, 0.0F);
    for (std::size_t i = 0; i < kN; ++i) sigmas[i] = 1.0F - ((1.0F - sig32[i]) / scale);
    sigmas[kN] = 0.0F;                                           // terminal sigma (invert_sigmas False)

    std::vector<float> timesteps(kN);
    for (std::size_t i = 0; i < kN; ++i) timesteps[i] = sigmas[i] * static_cast<float>(kNumTrain);

    // THE PRODUCTION SCHEDULE, on the same constants, the same step count and the same mu the serve
    // route computes for this geometry (src/models/qwen_image/scheduler.cpp, called here exactly as
    // ImageJob::schedule calls it).
    const qi::Schedule prod = qi::build_schedule(cfg, kN, qi::calculate_shift(cfg, kImageSeq));
    check_bits("sigmas (prod)", prod.sigmas, sigmas, "sigmas", 0);
    check_bits("timesteps (prod)", prod.timesteps, timesteps, "timesteps", 0);
    // ...and the terminal-sigma contract, asserted on production's own vectors, not on the local ones.
    {
        const bool terminal_ok = prod.sigmas.size() == kN + 1 && prod.sigmas[kN] == 0.0F &&
                                 prod.timesteps.size() == kN;
        std::printf("  %-16s sigmas=%zu timesteps=%zu last=%g  %s\n", "schedule shape",
                    prod.sigmas.size(), prod.timesteps.size(),
                    prod.sigmas.empty() ? 0.0 : static_cast<double>(prod.sigmas.back()),
                    terminal_ok ? "OK" : "FAIL");
        if (!terminal_ok) ++failures;
    }

    // The production gate above is the suite's credential and it has now run; a failure there is a
    // failure of the suite even on a machine that has no dump to check against.
    if (failures) {
        std::printf("IMAGE_SCHEDULER_TEST: FAIL (%d production stage(s))\n", failures);
        return 1;
    }

    // ---- 5. the EXTERNAL anchors: the upstream diffusers dump. Skips (77) when it is absent. ----
    const char* root_env = std::getenv("INFERNIX_IMAGE_ORACLE");
    if (root_env == nullptr || root_env[0] == '\0') {
        std::printf("SKIP: INFERNIX_IMAGE_ORACLE not set (the production leg above ran and passed)\n");
        return 77;
    }
    const std::string S = qo::join(std::string(root_env), "tensors_scheduler");
    auto F8 = [&](const std::string& n) { return qo::read_npy(qo::join(S, n)).doubles(); };
    auto F32 = [&](const std::string& n) { return qo::read_npy(qo::join(S, n)).floats(); };
    const std::vector<double> sigmas_in_ref = F8("scheduler_sigmas_input.npy");   // [50] f64
    const std::vector<double> sigmas_ref = F8("scheduler_sigmas.npy");            // [51] f64
    const std::vector<float> timesteps_ref = F32("scheduler_timesteps.npy");      // [50] f32
    const std::vector<float> traj_ref = F32("scheduler_latent_traj.npy");         // [51,1,8] f32
    const std::vector<float> pred_ref = F32("scheduler_noise_pred.npy");          // [50,1,8] f32

    check("sigmas_input", qo::rel_fro_d(sig_in, sigmas_in_ref), 1e-12);
    std::vector<double> sigmas_d(kN + 1), ts_d(kN);
    for (std::size_t i = 0; i <= kN; ++i) sigmas_d[i] = static_cast<double>(prod.sigmas[i]);
    for (std::size_t i = 0; i < kN; ++i) ts_d[i] = static_cast<double>(prod.timesteps[i]);
    check("sigmas", qo::rel_fro_d(sigmas_d, sigmas_ref), 2e-5);
    std::vector<double> ts_ref_d(ts_d.size());
    for (std::size_t i = 0; i < kN; ++i) ts_ref_d[i] = static_cast<double>(timesteps_ref[i]);
    check("timesteps", qo::rel_fro_d(ts_d, ts_ref_d), 2e-5);

    // ---- 4. Euler step: prev = sample + (sigma_next - sigma) * model_output (float32) ----
    // traj[0] (init latent) and pred (model outputs) are the sampler's inputs, read from the dump.
    // The RULE applied here is this file's own: the production step lives in the CUDA denoise loop
    // (src/models/qwen_image/image_pipeline.cu) and is qualified on device by
    // infernix_image_pipeline_prod_cuda_test. The dt it steps with is PRODUCTION's -- the sigma pair
    // comes out of build_schedule above, so a schedule that moved changes this trajectory too.
    std::vector<float> x(traj_ref.begin(), traj_ref.begin() + kD);  // [1,8]
    std::vector<double> got_all, ref_all;
    for (std::size_t i = 0; i < kN; ++i) {
        const float dt = prod.sigmas[i + 1] - prod.sigmas[i];
        for (std::size_t d = 0; d < kD; ++d) {
            x[d] = x[d] + dt * pred_ref[i * kD + d];
            got_all.push_back(static_cast<double>(x[d]));
            ref_all.push_back(static_cast<double>(traj_ref[(i + 1) * kD + d]));
        }
    }
    check("latent_traj", qo::rel_fro_d(got_all, ref_all), 2e-4);

    if (failures) {
        std::printf("IMAGE_SCHEDULER_TEST: FAIL (%d stage(s))\n", failures);
        return 1;
    }
    std::printf("IMAGE_SCHEDULER_TEST: PASS (N=%zu D=%zu mu=%.6f)\n", kN, kD, mu);
    return 0;
}

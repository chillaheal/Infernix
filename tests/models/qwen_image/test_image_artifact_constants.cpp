// The image lane reads its scheduler and DiT-rope constants FROM the artifact and refuses an
// unhandled scheme. This suite is the reader gate (Task 9): it qualifies
// read_scheduler_config / read_dit_rope_axes (src/models/qwen_image/artifact_constants.{h,cpp})
// against the REAL metadata the converter packs -- the committed copy of the reference checkpoint's
// own scheduler/scheduler_config.json, tests/convert/fixtures/qwen_image_scheduler_config.json, read
// from disk rather than hand-copied into a literal -- and against every deviation the supported
// FlowMatchEulerDiscrete path must refuse.
//
// Why the fixture and not a literal: the point of the change is that the shipped artifact declares
// these numbers. A test that pasted its own copy would pass on a hand-written JSON while the shipped
// artifact said something else.
//
// Host-only, no GPU, no server. The last section reads the live artifact through the production reader
// and is named by INFERNIX_TEST_ARTIFACT: unset or unreadable FAILS (exit 1), it does not skip. The
// registration helper grants the entry a SKIP_RETURN_CODE of 77 (tests/cmake/InfernixTests.cmake:32-36),
// but that code is honoured only when the test itself exits 77, and this suite no longer does that for a
// missing artifact: ctest suppresses stdout on success, so a suite that exited 77 while never opening the
// shipped container had reported a clean pass. INFERNIX_TEST_ARTIFACT_LEGACY is likewise not optional
// once the live artifact is named: the
// bind_dit no-scheduler refusal is a check, so a run that names one artifact and not the other FAILS
// rather than skipping green.

#include "models/qwen_image/artifact_constants.h"
#include "models/qwen_image/image_weights.h"
#include "models/qwen_image/rope.h"
#include "models/qwen_image/scheduler.h"

#include "artifact/binder.h"
#include "artifact/reader.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace qi = infernix::models::qwen_image;

#ifndef INFERNIX_SOURCE_DIR
#    define INFERNIX_SOURCE_DIR "."
#endif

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

// The committed scheduler document, verbatim from the reference checkpoint (Task 8).
const char* kFixturePath =
    INFERNIX_SOURCE_DIR "/tests/convert/fixtures/qwen_image_scheduler_config.json";

nlohmann::json read_json_file(const std::string& path, bool& ok) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        ok = false;
        std::printf("FAIL: cannot open the committed scheduler fixture %s\n", path.c_str());
        return nlohmann::json();
    }
    std::ostringstream text;
    text << in.rdbuf();
    ok = true;
    return nlohmann::json::parse(text.str(), nullptr, false);
}

std::string describe(const std::string& needle, const std::string& haystack) {
    return "refusal names \"" + needle + "\"; message: " + haystack;
}

// The supported path's own scheduler document, as the artifact carries it.
nlohmann::json supported_config() {
    bool ok = false;
    nlohmann::json j = read_json_file(kFixturePath, ok);
    if (!ok) std::exit(1);
    return j;
}

// read_scheduler_config must refuse and say which key (and, for a deviating value, which value).
void expect_refuses(const nlohmann::json& config, const std::string& name,
                    const std::vector<std::string>& needles) {
    const auto result = qi::read_scheduler_config(config);
    if (result.has_value()) {
        check(false, name + " (refused)");
        return;
    }
    bool all = true;
    for (const std::string& needle : needles) {
        if (result.error().find(needle) == std::string::npos) all = false;
    }
    check_detail(all, name, describe(needles.empty() ? "?" : needles[0], result.error()));
}

// ...and accept, with every constant equal to the shipped value.
void expect_scheduler_values(const qi::SchedulerConstants& c, const std::string& name) {
    const bool ok = c.base_image_seq_len == 256 && c.base_shift == 0.5 && c.max_image_seq_len == 8192 &&
                    c.max_shift == 0.9 && c.num_train_timesteps == 1000 && c.shift_terminal == 0.02;
    check_detail(ok, name,
                 "base_image_seq_len=" + std::to_string(c.base_image_seq_len) +
                     " base_shift=" + std::to_string(c.base_shift) +
                     " max_image_seq_len=" + std::to_string(c.max_image_seq_len) +
                     " max_shift=" + std::to_string(c.max_shift) +
                     " num_train_timesteps=" + std::to_string(c.num_train_timesteps) +
                     " shift_terminal=" + std::to_string(c.shift_terminal));
}

// ---- the artifact's own scheduler document ----

void gate_shipped_metadata() {
    const nlohmann::json config = supported_config();
    const auto constants = qi::read_scheduler_config(config);
    if (!constants.has_value()) {
        check_detail(false, "the shipped scheduler document is accepted", constants.error());
        return;
    }
    check(true, "the shipped scheduler document is accepted");
    expect_scheduler_values(*constants, "the six constants are the artifact's own values");

    // The same numbers the certified scheduler guards qualify: 512x512 -> 1024 latent tokens -> the
    // mu the production pipeline oracle pins. If the reader fed anything else to the scheduler, this
    // is where the certified number moves.
    const double mu = qi::calculate_shift(*constants, 1024);
    const double mu_ref = 0.5387096774193548; // tensors_pipeline/schedule.json (dump_pipeline.py)
    check_detail(mu == mu_ref, "the artifact-fed mu equals the certified pipeline mu",
                 "got " + std::to_string(mu) + " want " + std::to_string(mu_ref));

    // The schedule the same constants build is the one the guards gate: terminal sigma exact, and the
    // last denoise sigma at the artifact's own shift_terminal.
    const qi::Schedule schedule = qi::build_schedule(*constants, 40, mu);
    const bool bounds = schedule.sigmas.size() == 41 && schedule.timesteps.size() == 40 &&
                        schedule.sigmas[0] == 1.0F && schedule.sigmas[40] == 0.0F &&
                        schedule.timesteps[39] == schedule.sigmas[39] * 1000.0F;
    check(bounds, "the artifact-fed schedule keeps the certified bounds");
    const float terminal = schedule.sigmas[39];
    check_detail(std::fabs(terminal - static_cast<float>(constants->shift_terminal)) < 1e-5F,
                 "the artifact's shift_terminal is the last denoise sigma",
                 "sigmas[39]=" + std::to_string(terminal));
}

// ---- the strict typing the reader insists on ----

void gate_strict_typing() {
    struct Case {
        const char* key;
        nlohmann::json value;
        const char* name;
    };
    const nlohmann::json base = supported_config();

    // An integer the JSON writes as a float is a different promise: 256 ok, 256.0 refused.
    for (const char* key : {"base_image_seq_len", "max_image_seq_len", "num_train_timesteps"}) {
        nlohmann::json j = base;
        const double value = j.at(key).get<double>();
        j[key] = value;
        expect_refuses(j, std::string(key) + " as a JSON float is refused", {key});
    }
    // A boolean the JSON writes as 1 is a different promise: true ok, 1 refused.
    for (const char* key : {"use_dynamic_shifting", "use_karras_sigmas", "use_beta_sigmas",
                            "use_exponential_sigmas", "invert_sigmas", "stochastic_sampling"}) {
        nlohmann::json j = base;
        j[key] = 1;
        expect_refuses(j, std::string(key) + " as an integer is refused", {key});
        nlohmann::json s = base;
        s[key] = "true";
        expect_refuses(s, std::string(key) + " as a string is refused", {key});
    }
    // A string only as a string.
    {
        nlohmann::json j = base;
        j["time_shift_type"] = 3;
        expect_refuses(j, "time_shift_type as a number is refused", {"time_shift_type"});
    }
    // A float the JSON writes as an integer: shift 1.0 ok, 1 refused.
    {
        nlohmann::json j = base;
        j["shift"] = 1;
        expect_refuses(j, "shift as a JSON integer is refused", {"shift"});
    }
    // Non-finite floats are refused, not compared.
    for (const char* key : {"base_shift", "max_shift", "shift_terminal", "shift"}) {
        for (double bad : {std::nan(""), HUGE_VAL, -HUGE_VAL}) {
            nlohmann::json j = base;
            j[key] = bad;
            expect_refuses(j, std::string(key) + " non-finite is refused", {key});
        }
    }
}

// ---- every mode flag is verified, not just the six numbers ----

void gate_mode_flags() {
    const nlohmann::json base = supported_config();

    // Each flag flipped to the other legal value is an unhandled scheme: refuse, naming the key and
    // the offending value.
    for (const char* key : {"use_dynamic_shifting", "use_karras_sigmas", "use_beta_sigmas",
                            "use_exponential_sigmas", "invert_sigmas", "stochastic_sampling"}) {
        nlohmann::json j = base;
        const bool expected = j.at(key).get<bool>();
        j[key] = !expected;
        expect_refuses(j, std::string(key) + " flipped is refused", {key, expected ? "false" : "true"});
    }
    {
        nlohmann::json j = base;
        j["time_shift_type"] = "linear";
        expect_refuses(j, "a non-exponential time shift is refused", {"time_shift_type", "linear"});
    }
    {
        nlohmann::json j = base;
        j["shift"] = 2.0;
        expect_refuses(j, "a shift other than 1.0 is refused", {"shift", "2"});
    }

    // A key the supported path never read is a scheme it cannot express.
    {
        nlohmann::json j = base;
        j["use_lms"] = true;
        expect_refuses(j, "an unknown scheme key is refused", {"use_lms"});
    }
    // Another sampler class is not this sampler.
    {
        nlohmann::json j = base;
        j["_class_name"] = "DDPMScheduler";
        expect_refuses(j, "another sampler class is refused", {"_class_name", "DDPMScheduler"});
    }
    // Anything the reader must have is refused by name when it is gone.
    for (const char* key : {"base_image_seq_len", "base_shift", "max_image_seq_len", "max_shift",
                            "num_train_timesteps", "shift_terminal", "use_dynamic_shifting",
                            "time_shift_type", "use_karras_sigmas", "use_beta_sigmas",
                            "use_exponential_sigmas", "invert_sigmas", "shift", "stochastic_sampling",
                            "_class_name"}) {
        nlohmann::json j = base;
        j.erase(key);
        expect_refuses(j, std::string("a missing ") + key + " is refused", {key});
    }
    // The values the scheduler divides by, or the linear shift would silently become inf/NaN.
    for (const char* key : {"base_image_seq_len", "max_image_seq_len", "num_train_timesteps"}) {
        nlohmann::json j = base;
        j[key] = 0;
        expect_refuses(j, std::string(key) + " zero is refused", {key});
        nlohmann::json n = base;
        n[key] = -1;
        expect_refuses(n, std::string(key) + " negative is refused", {key});
    }
    {
        nlohmann::json j = base;
        j["max_image_seq_len"] = j["base_image_seq_len"];
        expect_refuses(j, "max_image_seq_len == base_image_seq_len is refused", {"max_image_seq_len",
                                                                                "base_image_seq_len"});
    }
    {
        nlohmann::json j = base;
        j["shift_terminal"] = 1.0;
        expect_refuses(j, "shift_terminal 1.0 is refused", {"shift_terminal"});
        nlohmann::json n = base;
        n["shift_terminal"] = -0.01;
        expect_refuses(n, "a negative shift_terminal is refused", {"shift_terminal"});
        // The float32 end of the same range. The stretch divides by
        // 1.0F - static_cast<float>(shift_terminal) (scheduler.cpp), and every double in
        // [1 - 2^-25, 1) rounds to exactly 1.0F, which makes that divisor 0.0F: scale = x/0 = inf and
        // every sigma comes back 1.0F, so the draw IS the initial-noise picture and nothing refused it.
        // A double range check admits all of them, which is what the gate used to be.
        for (const double near_one : {0.99999999, 0.999999999, 1.0 - 1e-9}) {
            nlohmann::json f = base;
            f["shift_terminal"] = near_one;
            expect_refuses(f, "a shift_terminal whose float32 1 - shift_terminal is 0.0F is refused",
                           {"shift_terminal", "1 - shift_terminal"});
        }
        // The other side of the same line: 0.9999 is 2.4e-4 from 1.0 in double and 1.00013e-4 in float32,
        // a divisor the schedule can divide by, and the schedule it produces is finite end to end. The
        // shipped document declares 0.02, so this is the boundary, not the certified row.
        nlohmann::json ok = base;
        ok["shift_terminal"] = 0.9999;
        const auto accepted = qi::read_scheduler_config(ok);
        bool sigmas_finite = accepted.has_value();
        if (accepted.has_value()) {
            const qi::Schedule schedule = qi::build_schedule(*accepted, 10, 0.5);
            for (const float sigma : schedule.sigmas) { sigmas_finite = sigmas_finite && std::isfinite(sigma); }
        }
        check_detail(sigmas_finite,
                     "a shift_terminal whose float32 divisor is above zero binds, and its schedule is "
                     "finite",
                     accepted.has_value() ? "accepted, all sigmas finite" : accepted.error());
    }
    // A document that is not an object at all.
    expect_refuses(nlohmann::json::array(), "a non-object scheduler document is refused", {"scheduler"});
}

// ---- the DiT rope axes the artifact declares ----

// A dit document that declares the shipped architecture: the axes the checkpoint's
// transformer/config.json carries (verified against the live artifact's own dit component below, and
// against two independent diffusers-dumped rotary tables in infernix_image_rope_prod_test) and the head
// width those axes have to add up to. The deviations below are hand-written against THIS document
// because the strictness is what is under test; the shipped values themselves are gated twice, once
// here through the production reader and once by the rope oracle's bitwise comparison.
nlohmann::json supported_dit_config() {
    return nlohmann::json{{"_class_name", "QwenImage2Transformer2DModel"},
                          {"attention_head_dim", 128},
                          {"axes_dims_rope", {16, 56, 56}}};
}

void expect_rope_axes(const nlohmann::json& config, const std::string& name,
                      const std::uint32_t a, const std::uint32_t b, const std::uint32_t c) {
    const auto axes = qi::read_dit_rope_axes(config);
    if (!axes.has_value()) {
        check_detail(false, name, axes.error());
        return;
    }
    const bool ok = axes->axes[0] == a && axes->axes[1] == b && axes->axes[2] == c;
    check_detail(ok, name, "axes=" + std::to_string(axes->axes[0]) + "," +
                               std::to_string(axes->axes[1]) + "," + std::to_string(axes->axes[2]));
}

void expect_rope_refuses(const nlohmann::json& config, const std::string& name,
                         const std::vector<std::string>& needles) {
    const auto result = qi::read_dit_rope_axes(config);
    if (result.has_value()) {
        check(false, name + " (refused)");
        return;
    }
    bool all = true;
    for (const std::string& needle : needles) {
        if (result.error().find(needle) == std::string::npos) all = false;
    }
    check_detail(all, name, describe(needles.empty() ? "?" : needles[0], result.error()));
}

void gate_rope_axes() {
    expect_rope_axes(supported_dit_config(), "the artifact's rope axes are accepted", 16, 56, 56);

    // An axis the JSON writes as a float or a string is a different promise: 16 ok, 16.0 refused.
    for (const char* bad : {"16.0", "\"16\""}) {
        nlohmann::json j = supported_dit_config();
        j["axes_dims_rope"] = nlohmann::json::parse(
            std::string("[") + bad + ", 56, 56]");
        expect_rope_refuses(j, std::string("a rope axis written as ") + bad + " is refused",
                            {"axes_dims_rope"});
    }
    // Not an array at all, or not exactly the three axes the DiT rotates on.
    {
        nlohmann::json j = supported_dit_config();
        j["axes_dims_rope"] = 128;
        expect_rope_refuses(j, "rope axes that are not an array are refused", {"axes_dims_rope"});
    }
    for (const char* document : {"[16, 56]", "[16, 56, 56, 8]"}) {
        nlohmann::json j = supported_dit_config();
        j["axes_dims_rope"] = nlohmann::json::parse(document);
        expect_rope_refuses(j, std::string("a rope axis list of ") + std::string(document) +
                                   " is refused",
                            {"axes_dims_rope", "three"});
    }
    {
        nlohmann::json j = supported_dit_config();
        j.erase("axes_dims_rope");
        expect_rope_refuses(j, "a missing axes_dims_rope is refused", {"axes_dims_rope"});
        nlohmann::json h = supported_dit_config();
        h.erase("attention_head_dim");
        expect_rope_refuses(h, "a missing attention_head_dim is refused", {"attention_head_dim"});
        nlohmann::json f = supported_dit_config();
        f["attention_head_dim"] = 128.0;
        expect_rope_refuses(f, "attention_head_dim as a JSON float is refused", {"attention_head_dim"});
    }
    // A zero, a negative or an odd axis cannot emit whole (cos, sin) pairs.
    for (const char* document : {"[0, 56, 72]", "[-16, 56, 144]", "[17, 55, 56]"}) {
        nlohmann::json j = supported_dit_config();
        j["axes_dims_rope"] = nlohmann::json::parse(document);
        expect_rope_refuses(j, std::string("the rope axes ") + std::string(document) + " are refused",
                            {"axes_dims_rope"});
    }
    // The axes have to rotate the whole head: their sum is attention_head_dim, and the emitted table is
    // sum/2 interleaved (cos, sin) pairs -- attention_head_dim/2 -- wide. A document that adds up to
    // anything else is refused by name and by both numbers.
    {
        nlohmann::json j = supported_dit_config();
        j["axes_dims_rope"] = {16, 56, 55}; // 127, and odd
        expect_rope_refuses(j, "rope axes that do not add up to the head are refused",
                            {"axes_dims_rope", "attention_head_dim"});
        nlohmann::json h = supported_dit_config();
        h["axes_dims_rope"] = {16, 56, 40}; // 112, all even: still not the head
        expect_rope_refuses(h, "rope axes narrower than the head are refused",
                            {"axes_dims_rope", "attention_head_dim"});
        nlohmann::json o = supported_dit_config();
        o["attention_head_dim"] = 126; // the axes sum to 128, an odd-narrowed head cannot be rotated
        expect_rope_refuses(o, "an attention_head_dim the axes cannot add up to is refused",
                            {"axes_dims_rope", "attention_head_dim"});
    }
    // A document that is not an object at all.
    expect_rope_refuses(nlohmann::json::array(), "a non-object dit document is refused", {"dit"});

    // The table's width comes from the ARTIFACT's axes: a different, legal architecture gets its own
    // width, so nothing in the emitter is pinned at the shipped 64 pairs.
    {
        const auto other = qi::read_dit_rope_axes(nlohmann::json{{"attention_head_dim", 24},
                                                                {"axes_dims_rope", {8, 8, 8}}});
        if (!other.has_value()) {
            check_detail(false, "a second, legal rope architecture is accepted", other.error());
        } else {
            const std::size_t row_floats = qi::rope_row_floats(*other);
            const std::vector<float> table = qi::build_joint_rope(*other, 3, 2, 2);
            check_detail(row_floats == 24 && table.size() == 7 * 24,
                         "a legal other architecture emits its own table width",
                         "row=" + std::to_string(row_floats) + " floats=" + std::to_string(table.size()));
        }
        const auto shipped = qi::read_dit_rope_axes(supported_dit_config());
        if (!shipped.has_value()) {
            check_detail(false, "the shipped architecture's axes are readable", shipped.error());
        } else {
            const std::vector<float> table = qi::build_joint_rope(*shipped, 3, 2, 2);
            check_detail(qi::rope_row_floats(*shipped) == 128 && table.size() == 7 * 128,
                         "the shipped architecture keeps the certified table width",
                         "row=" + std::to_string(qi::rope_row_floats(*shipped)) +
                             " floats=" + std::to_string(table.size()));
        }
    }
    // Theta is the supported pipeline implementation's default and the artifact is never ASKED to declare
    // one (the shipped dit config declares none, and no theta key was introduced for tidiness). But an
    // artifact that DOES declare one is stating which rotary scheme it was trained under, so a theta that
    // disagrees with this build's has to refuse rather than be silently rotated at the code's value: the
    // same fail-closed rule the scheduler side applies to a foreign "_class_name" or a "use_lms" flag, and
    // the contract this lane's text tower already keeps (its rope_theta is read from the artifact and
    // refused when absent, image_weights.cpp). An AGREING declaration is the one theta key that binds, and
    // it changes no byte -- the emitter still rotates at the code's theta, so the certified numbers cannot
    // move.
    {
        check(qi::kQwenImageRopeTheta == 10000.0F,
              "the rope theta is the documented pipeline implementation default");
        expect_rope_refuses(nlohmann::json{{"attention_head_dim", 128}, {"axes_dims_rope", {16, 56, 56}},
                                           {"rope_theta", 7000.0}},
                            "an artifact-declared rope_theta that disagrees with the pipeline is refused",
                            {"rope_theta", "7000.0", "kQwenImageRopeTheta"});
        expect_rope_refuses(nlohmann::json{{"attention_head_dim", 128}, {"axes_dims_rope", {16, 56, 56}},
                                           {"rope_theta", 10000}},
                            "a rope_theta written as a JSON integer is refused",
                            {"rope_theta", "JSON float"});
        expect_rope_refuses(nlohmann::json{{"attention_head_dim", 128}, {"axes_dims_rope", {16, 56, 56}},
                                           {"rope_theta", "10000.0"}},
                            "a rope_theta written as a string is refused",
                            {"rope_theta", "JSON float"});
        expect_rope_refuses(nlohmann::json{{"attention_head_dim", 128}, {"axes_dims_rope", {16, 56, 56}},
                                           {"rope_theta", nullptr}},
                            "a rope_theta that is not a number is refused", {"rope_theta"});
        const auto agreeing =
            qi::read_dit_rope_axes(nlohmann::json{{"attention_head_dim", 128},
                                                  {"axes_dims_rope", {16, 56, 56}},
                                                  {"rope_theta", 10000.0}});
        if (!agreeing.has_value()) {
            check_detail(false, "a rope_theta that agrees with the pipeline is accepted",
                         agreeing.error());
        } else {
            const std::vector<float> declared  = qi::build_joint_rope(*agreeing, 3, 2, 2);
            const auto plain                   = qi::read_dit_rope_axes(supported_dit_config());
            const std::vector<float> untouched = qi::build_joint_rope(*plain, 3, 2, 2);
            check_detail(declared == untouched && declared.size() == 7 * 128,
                         "an agreeing rope_theta declares the same scheme and changes no byte",
                         "floats=" + std::to_string(declared.size()));
        }
    }
}

// ---- the declared numbers must be able to PRODUCE a schedule (fail-closed at the reader) ----
//
// The six constants are not merely read, they are USED: calculate_shift extrapolates LINEARLY in the
// latent token count, and build_schedule runs std::exp(mu) on the result and multiplies the sigmas by
// num_train_timesteps in float32. So a hand-edited metadata file can declare a document that reads
// perfectly and draws garbage. The concrete case is one mistyped last digit -- base_image_seq_len 256
// with max_image_seq_len 257 beside the shipped base_shift 0.5 / max_shift 0.9 puts mu at ~1221 for an
// ordinary 1024-token job, exp() returns inf, the float32 cast feeds emu / (emu + inv), and EVERY sigma
// and timestep comes out NaN. Nothing downstream ever looks at the schedule it emits, and before this
// branch the two shifts were compiled constants, so the hole belongs to the artifact. These cases pin
// that the reader refuses such a document BY NAME at read time -- which is bind_dit's first statement
// (src/models/qwen_image/image_weights.cpp), before any allocation or yield -- and that the bound is the
// artifact's to satisfy rather than an accident of the shipped file: the legal extremes still bind.

void gate_schedule_is_computable() {
    const nlohmann::json base = supported_config();

    // The reviewer's document: a one-token window the declared shifts cannot fit inside. Refused naming
    // all four keys the window is made of, the mu it produces, and the range it fell outside -- an
    // operator editing the file has to be able to read WHICH of the four to fix.
    {
        nlohmann::json j = base;
        j["base_image_seq_len"] = 256;
        j["max_image_seq_len"]  = 257;
        expect_refuses(j, "a window too narrow to carry the shift it declares is refused",
                       {"base_image_seq_len", "max_image_seq_len", "base_shift", "max_shift", "mu"});
    }
    // The same route from the shift side: each float beyond what the schedule can compute, refused by the
    // key that is out of range, and the message printing the bound it actually enforces (both ends, since
    // the predicate is inclusive -- a value exactly at an end is admitted, see below).
    for (const char* key : {"base_shift", "max_shift"}) {
        // 88.72 is log(FLT_MAX): the bound is the float32 one, because the schedule's own emu is
        // static_cast<float>(std::exp(mu)). 120.0 is inside what DOUBLE can compute (log(DBL_MAX) is
        // 709.78) and outside what the schedule can use, which is the band the old 700.0 admitted.
        for (const double bad : {88.72, 120.0, 709.0, 1.0e6, -90.0, -1.0e6}) {
            nlohmann::json j = base;
            j[key] = bad;
            expect_refuses(j,
                           std::string(key) + " outside the range the schedule can compute is refused",
                           {key, "80.0", "-80.0"});
        }
    }
    // THE FLOAT32 BAND THE OLD BOUND LEFT OPEN, in the document that measures it: mu is linear in the
    // token count, so a shift this small is legal at one token, draws an ordinary 1024x1024 canvas --
    // 4096 latent tokens, mu = 139.98, exp(mu) = 5.7e60, a finite double the (float) cast turns into
    // +inf -- and was admitted by a window bounded against log(DBL_MAX) = 709.78. Every sigma of such a
    // schedule is NaN, and the guard's own words promise that shape is refused, not drawn.
    {
        nlohmann::json j = base;
        j["base_image_seq_len"] = 1;
        j["max_image_seq_len"]  = 2;
        j["base_shift"]         = 0.0;
        j["max_shift"]          = 0.03418136;  // mu(20480) = 700.0 on the nose, mu(4096) = 139.98
        expect_refuses(j, "a window whose mu is finite in double and inf in float32 is refused",
                       {"base_image_seq_len", "max_image_seq_len", "base_shift", "max_shift", "mu"});
        // The arithmetic the refusal is about, stated once so the bound is not taken on trust: at
        // 4096 tokens the double exp() is finite and its float32 cast is not.
        const qi::SchedulerConstants reviewer{
            .base_image_seq_len  = 1,
            .base_shift          = 0.0,
            .max_image_seq_len   = 2,
            .max_shift           = 0.03418136,
            .num_train_timesteps = 1000,
            .shift_terminal      = 0.02};
        const double mu = qi::calculate_shift(reviewer, 4096);
        check_detail(mu > 88.72 && mu < 709.78 && std::isfinite(std::exp(mu)) &&
                         !std::isfinite(static_cast<float>(std::exp(mu))),
                     "the refused document is the float32 overflow, not the double one",
                     "mu = " + std::to_string(mu) + ", exp(mu) finite in double = " +
                         std::to_string(std::isfinite(std::exp(mu))) + ", its float32 cast finite = " +
                         std::to_string(std::isfinite(static_cast<float>(std::exp(mu)))));
    }
    // num_train_timesteps: the sigmas are multiplied by it in float32, so an absurd declaration reaches
    // inf. Bound by name, the way every VAE integer in this file is.
    {
        nlohmann::json j = base;
        j["num_train_timesteps"] = 2000000;
        expect_refuses(j, "a num_train_timesteps the float32 timesteps cannot hold is refused",
                       {"num_train_timesteps", "1048576"});
    }
    // What the bounds must NOT do is refuse an honest artifact: the shipped document (and every
    // legitimate value at the edges of the admitted range) still binds, or the guard would have traded a
    // hole for a refusal of the only checkpoint the product ships.
    {
        const auto shipped = qi::read_scheduler_config(base);
        if (shipped.has_value()) {
            expect_scheduler_values(*shipped, "the shipped document still binds under the schedule bounds");
        } else {
            check_detail(false, "the shipped document still binds under the schedule bounds",
                         shipped.error());
        }
    }
    for (const double legal : {-80.0, 80.0}) {
        nlohmann::json j = base;
        j["base_shift"] = legal;
        j["max_shift"]  = legal;
        const auto ok = qi::read_scheduler_config(j);
        check_detail(ok.has_value(),
                     "a shift exactly at a bound the schedule can compute still binds",
                     ok.has_value() ? ("base_shift = max_shift = " + std::to_string(legal)) : ok.error());
    }
    {
        nlohmann::json j = base;
        j["num_train_timesteps"] = 1048576; // exactly the bound; the check above refuses one more
        const auto ok = qi::read_scheduler_config(j);
        check_detail(ok.has_value() && ok->num_train_timesteps == 1048576,
                     "num_train_timesteps exactly at the bound still binds",
                     ok.has_value() ? "accepted" : ok.error());
    }
    // The window is checked at BOTH ends of the span the lane can build, because mu is linear in the
    // token count: a document whose mu is legal at 1024 tokens but explodes at the joint ceiling must
    // still be refused, and one that is legal at the ceiling must not be refused for a count it never
    // sees. ops::kImageJointMaxTokens (20480) is that ceiling, so this is the 20480 end of it.
    {
        // m = (16 - 0) / (4096 - 1), so mu = 0 exactly at one token (legal) and 80.0156 at the joint
        // ceiling: the two declared shifts are themselves well inside what the reader admits (the bound
        // is 80.0, the float32 one), and every smaller canvas is fine -- only the largest sequence the
        // product can build crosses past log(FLT_MAX), where the schedule's (float)exp(mu) is inf.
        nlohmann::json j = base;
        j["base_image_seq_len"] = 1;
        j["max_image_seq_len"]  = 4096;
        j["base_shift"]         = 0.0;
        j["max_shift"]          = 16.0;
        expect_refuses(j, "a window legal at a small canvas but not at the joint ceiling is refused",
                       {"base_image_seq_len", "max_image_seq_len", "base_shift", "max_shift", "mu",
                        "20480"});
    }
}

// ---- the schedule's own precondition on the step count ----
// build_schedule's linspace divides by (steps - 1) and its stretch reads shifted[steps - 1], so steps == 1
// emits NaN sigmas and steps == 0 reads before the vector. The served route gates the client's steps twice
// before it gets here (src/serve/openai_images.cpp, and the family's minimum_steps in
// plugins/image/families/qwen_image_2_1.cpp), which is why the hole was invisible: nothing in the tree ever
// handed the host module a short schedule. ImageJob::schedule hands the caller's `steps` straight through,
// so the refusal belongs to the module, and these are its two ends.
void gate_schedule_steps_precondition() {
    const auto constants = qi::read_scheduler_config(supported_config());
    if (!constants.has_value()) {
        check_detail(false, "the steps precondition has constants to build a schedule from",
                     constants.error());
        return;
    }
    for (const std::size_t steps : {std::size_t{0}, std::size_t{1}}) {
        const std::string label = "build_schedule refuses steps == " + std::to_string(steps) +
                                  " (the linspace divides by steps - 1, the stretch reads shifted[steps - 1])";
        bool refused = false;
        std::string  text;
        try {
            const qi::Schedule s = qi::build_schedule(*constants, steps, 0.5);
            text = "accepted, sigmas " + std::to_string(s.sigmas.size());
        } catch (const std::invalid_argument& error) {
            refused = true;
            text    = error.what();
        } catch (const std::exception& error) {
            text = std::string("wrong exception: ") + error.what();
        }
        check_detail(refused, label, text);
    }
    // The admitted side of the line, so the gate is a bound and not a ban: the precondition's floor builds,
    // at the length the contract states, finite end to end.
    const qi::Schedule floor_schedule = qi::build_schedule(*constants, 2, 0.5);
    bool finite = floor_schedule.sigmas.size() == 3 && floor_schedule.timesteps.size() == 2 &&
                  floor_schedule.sigmas.back() == 0.0F;
    for (const float sigma : floor_schedule.sigmas) { finite = finite && std::isfinite(sigma); }
    for (const float step : floor_schedule.timesteps) { finite = finite && std::isfinite(step); }
    check_detail(finite, "steps == 2, the precondition's floor, builds a finite 3-sigma schedule",
                 "sigmas " + std::to_string(floor_schedule.sigmas.size()) + ", timesteps " +
                     std::to_string(floor_schedule.timesteps.size()));
}

// ---- the live artifact through the production reader (fails closed when the artifact is absent) ----

void gate_real_artifact() {
    // No quiet skip. The registration helper does grant this host-only entry a SKIP_RETURN_CODE of 77
    // (tests/cmake/InfernixTests.cmake:32-36), but that code counts only when the test EXITS 77, and this
    // gate no longer does that for a missing artifact: ctest suppresses stdout on success, so a run that
    // exited 77 without ever opening the shipped .infernix container reported a clean pass with every
    // artifact-backed pin in this section unexecuted. The harness that certifies the
    // image lane names the artifact through the environment and existence-checks it, so an unset or absent
    // INFERNIX_TEST_ARTIFACT here is a misconfigured run rather than a legitimate host-only run, and it
    // FAILS: the precedent is the legacy-artifact refusal below, which already refuses to pass without the
    // artifact its bind_dit pin needs. The fixture-only gates in main() ran before this point, so a host
    // without the container still gets the reader's typing and mode-flag verdicts -- it simply cannot also
    // claim the shipped artifact was verified.
    const char* env = std::getenv("INFERNIX_TEST_ARTIFACT");
    if (env == nullptr || env[0] == '\0') {
        check_detail(false, "the artifact-backed gates have an artifact to open",
                     "INFERNIX_TEST_ARTIFACT is not set, so the live container's scheduler and dit "
                     "component pins did not run -- this suite does not pass while skipping its real work");
        return;
    }
    std::ifstream probe(env, std::ios::binary);
    if (!probe) {
        check_detail(false, "the artifact-backed gates can open the artifact they were named",
                     std::string("INFERNIX_TEST_ARTIFACT names ") + env +
                         ", which is not a readable file, so the live scheduler and dit component pins did "
                         "not run");
        return;
    }
    probe.close();

    // Host-only metadata read: the reader opens the container's header and files lazily; nothing here
    // touches a device or starts a server.
    const std::filesystem::path path(env);
    infernix::artifact::Reader reader(path);
    const infernix::artifact::Directory& directory = reader.directory();

    const bool has_scheduler = directory.components.find("scheduler") != directory.components.end();
    if (has_scheduler) {
        const auto constants = qi::read_scheduler_config(directory.component("scheduler").config);
        if (constants.has_value()) {
            expect_scheduler_values(*constants, "the live artifact declares the shipped scheduler constants");
        } else {
            check_detail(false, "the live artifact's scheduler component is accepted", constants.error());
        }
    } else {
        // An artifact packed before the converter carried the scheduler must NOT bind: refusing it is
        // the whole point of the change, so that no job is drawn with a compiled schedule.
        std::printf("ok: the live artifact carries no scheduler component -- the strict reader must refuse it\n");
    }

    // The DiT rope axes are the checkpoint's own transformer/config.json keys, so the live artifact is
    // the only place they can be qualified: the shipped architecture must read as 16/56/56 over a
    // 128-wide head, which is what the certified rotary tables and ops::rope_c64's 64-pair contract
    // require.
    const bool has_dit = directory.components.find("dit") != directory.components.end();
    if (has_dit) {
        expect_rope_axes(directory.component("dit").config,
                         "the live artifact declares the shipped rope axes", 16, 56, 56);
    } else {
        check(false, "the live artifact declares a dit component");
    }

    // Task 7, carrying Task 9's open item: the no-scheduler refusal is pinned at the PRODUCTION entry,
    // not only at the reader. The artifact shipped before the converter began packing the scheduler
    // component IS such an artifact, and it is named by an explicit operator path through the
    // environment -- never a glob, never "latest". bind_dit must refuse it before any weight is read:
    // a job drawn on a compiled schedule is exactly what the change exists to make impossible, and the
    // serving route uses this very entry (src/serve/image_generation_service.cpp:433), so the guarantee
    // belongs pinned on the bind path.
    const char* legacy_env = std::getenv("INFERNIX_TEST_ARTIFACT_LEGACY");
    if (legacy_env == nullptr || legacy_env[0] == '\0') {
        // No quiet skip. This point is only reached because the harness named the LIVE artifact, and
        // the same harness is required to name the pre-scheduler artifact the production refusal is
        // pinned against -- so a run that has one and not the other is a misconfigured harness, not a
        // legitimate host-only run. Printing "ok:" and returning here used to leave Task 7's bind_dit
        // pin unexecuted while the suite still exited 0, which is exactly the green-without-evidence
        // the harness must refuse.
        check_detail(false, "bind_dit legacy refusal has an artifact to refuse",
                     "INFERNIX_TEST_ARTIFACT is set but INFERNIX_TEST_ARTIFACT_LEGACY is not, so the "
                     "no-scheduler refusal at the production entry is unpinned");
        return;
    }
    std::ifstream legacy_probe(legacy_env, std::ios::binary);
    if (!legacy_probe) {
        std::printf("FAIL: bind_dit legacy refusal -- %s absent\n", legacy_env);
        ++g_failures;
        return;
    }
    legacy_probe.close();
    bool refused = false;
    std::string message;
    try {
        const infernix::artifact::Reader legacy_reader{std::filesystem::path(legacy_env)};
        infernix::artifact::Binder binder{legacy_reader};
        (void)qi::bind_dit(binder);
    } catch (const std::exception& error) {
        refused = true;
        message  = error.what();
    }
    check_detail(refused && message.find("scheduler") != std::string::npos,
                 "bind_dit refuses the legacy artifact that carries no scheduler component",
                 refused ? ("message: " + message)
                         : "bind_dit ACCEPTED an artifact without a scheduler component");
}

} // namespace

int main() {
    gate_shipped_metadata();
    gate_strict_typing();
    gate_mode_flags();
    gate_schedule_is_computable();
    gate_schedule_steps_precondition();
    gate_rope_axes();
    gate_real_artifact();
    if (g_failures != 0) {
        std::printf("IMAGE_ARTIFACT_CONSTANTS_TEST: FAIL (%d check(s))\n", g_failures);
        return 1;
    }
    std::printf("IMAGE_ARTIFACT_CONSTANTS_TEST: PASS\n");
    return 0;
}

#include "core/temporary_switches.h"

#include <array>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace infernix::temporary_switches {
namespace {

// Flag: a 0/1 switch, which describe() validates; Value: parsed by its reader.
enum class Kind : std::uint8_t { Flag, Value };

struct Registration {
    std::string_view name;
    Scope scope;
    Kind kind;
};

// Every switch, grouped by the change that added it; the reader named beside each parses it.
constexpr Registration kSwitches[] = {
    // Groupwise Q4/Q5/Q6 sliced-K kernels (ops/linear/common/sliced_k_route.cpp): a forced <rows>x<stages>
    // shape of the one-wave pipelined kernel. Same bits.
    {"INFERNIX_TMP_GW_SHAPE", Scope::Qwen3_5, Kind::Value},
    // Qwen3.5 MTP drafting (models/qwen3_5/program/planning/startup.cpp, mtp_draft_switches): calibrated
    // extents and a per-round draft log path. Draft-only.
    {"INFERNIX_TMP_QWEN35_MTP_CALIBRATED", Scope::Qwen3_5, Kind::Flag},
    {"INFERNIX_TMP_QWEN35_MTP_DRAFT_LOG", Scope::Qwen3_5, Kind::Value},
    // TEMPORARY: =<file> appends every instantiated CUDA graph's top-level edges and their dependency types
    // (core/decode_graph.cpp, dump_graph_edges; the PDL edge census, candidates §57). Diagnostic only.
    {"INFERNIX_TMP_GRAPH_EDGES", Scope::Every, Kind::Value},
    // The scheduler's decode share (runtime/engine/engine_core.h, decode_share_from_environment): a
    // prefill unit's share of decode batches and the remaining tokens below which it stops. Same bits.
    {"INFERNIX_TMP_DECODE_SHARE", Scope::Every, Kind::Value},
    {"INFERNIX_TMP_DECODE_SHARE_MIN_TOKENS", Scope::Every, Kind::Value},
    // Diagnostic: the CPU team's rates on 32 records in three memories, logged at startup
    // (runtime/expert_offload/expert_offload.cpp, cpu_probe_detail; candidates §11.2 OR-08).
    {"INFERNIX_TMP_CPU_PROBE_DETAIL", Scope::All, Kind::Flag},
    // The expert offload stack's placement switches (offload()).
    {"INFERNIX_TMP_LINK_SHARE", Scope::All, Kind::Value},
    {"INFERNIX_TMP_CPU_PLACEMENT", Scope::All, Kind::Value},
    {"INFERNIX_TMP_STAGING_SLOTS", Scope::All, Kind::Value},

    // Debug diagnostic: the prefill projection inputs' FP16 headroom scan, written to this path
    // (models/qwen4/execution/activation_scan.cpp).
    {"INFERNIX_TMP_ACTIVATION_SCAN", Scope::Qwen4, Kind::Value},
    // Offloaded experts: =<n> (1-64) runs a routing-sequence predictor beside the expert cache whose next
    // n experts per layer and lane each eviction spares while another resident is left
    // (runtime/expert_offload/route_predictor.h; candidates §13 PUB-22; A/B only after its replay
    // gains 3 points). Same bits (placement only).
    {"INFERNIX_TMP_ROUTE_PROTECT", Scope::All, Kind::Value},
    // =<rounds>: the replay bench (candidates §8.5 CF-03). The expert residency freezes after that many
    // rounds (its loads landed, then no admission, eviction, landing or prompt seed); Flash-Next's MTP
    // width cost keeps its prior, so greedy rounds repeat across runs; its release log reports the
    // decode rounds' device time and the CPU waits inside it (core/round_clock.h). Same bits.
    {"INFERNIX_TMP_REPLAY_BENCH", Scope::All, Kind::Value},
    // Flash-Next elastic KV: the idle shrink also runs while requests decode (after kKvIdleShrink without
    // an admission or release), releasing idle conversations' host-backed device blocks so the free top
    // returns to the expert frames (models/qwen4/program/program_impl.h apply_vram_target;
    // candidates §8.3 CF-06). Same bits.
    {"INFERNIX_TMP_KV_SHRINK_BUSY", Scope::Qwen4, Kind::Flag},
    // Offloaded experts, the multiplicity miss planner (PR #97; ops/expert_miss_plan.h, the Program's
    // mult_miss_plan): it splits generation rounds' misses (decode and verification, up to the CPU
    // channel's max_columns) by its cost cut instead of the divisor/share plan, and raises those rounds'
    // CPU job cap to their column budget. Same bits (thin experts give the same bits on either device).
    // Unset: on for NVFP4 W4A4 banks (where it was measured), off elsewhere; =off: the divisor/share
    // plan everywhere; any other value: the planner on every bank.
    {"INFERNIX_TMP_MULT_MISS_PLAN", Scope::Qwen4, Kind::Value},
    // The planner's link factor (runtime/expert_offload/mult_miss_controller.h mult_link_factor):
    // =<factor> 0.1..20 fixes it in place of the one the measured link rate gives (tuning on other links).
    {"INFERNIX_TMP_MULT_LINK_FACTOR", Scope::Qwen4, Kind::Value},
    // TEMPORARY (2026-12-04): =N (2..16), dflash2-rows' rounds take up to N columns instead of 8 (program_impl.h,
    // rows_max_columns): rounds past the narrow decode routes, measured and profiled. Draft-only.
    {"INFERNIX_TMP_ROWS_MAX_COLUMNS", Scope::Qwen4, Kind::Value},
    // TEMPORARY (2026-12-08, candidates DP-02): =1, Flash-Next's W4A4 banks (NVIDIA's NVFP4 recipes) run decode and
    // verification on 16-bit activations, prompts on 4-bit (models/qwen4/config.cpp, MoeConfig::a16_decode); the
    // A/B arm until 16-bit decode is measured at least as fast. Changes the output.
    {"INFERNIX_TMP_A16_DECODE", Scope::Qwen4, Kind::Flag},
    // Qwen3.5 automatic KV capacity: =<percent> 1..20; idle-wide-prefill may take up to that share of the
    // automatic capacity's pages for its wider prefill buffers and workspace (runtime/engine/model_instance.cpp).
    // Unset: it takes pages only while every lane's full context still fits, so a pool below
    // max-concurrency x max-context prefills chunk-wide (review 2026-11-14, M4). Same bits on every route that
    // does not select idle-wide-prefill.
    {"INFERNIX_TMP_IDLE_WIDE_KV_PERCENT", Scope::Qwen3_5, Kind::Value},
    // Offloaded-expert caches: =<fraction> (0, 1]; a prompt whose reused prefix covers at least that much
    // of it neither scores its prefill routes nor seeds its experts (Flash-Next: models/qwen4/program/
    // program_impl.h apply_prompt_routes; the 122B: models/qwen3_5/program/offload.cpp end_pass; candidates
    // CF-01). Parsed by continuing_prompt(). Same bits (placement only).
    {"INFERNIX_TMP_CONTINUING_PROMPT", Scope::All, Kind::Value},
    // Diagnostic (2026-10-29): =<MB/s>; the artifact read queues (core/direct_read_queue.cpp) hold each finished read
    // until a device of that rate would have delivered it, to measure the SSD tier on a slower drive. Same bits.
    {"INFERNIX_TMP_SSD_MBPS", Scope::All, Kind::Value},

    // The registrations below are the port's own debt, paid here: every one of these names is READ in this
    // tree (the reader is named beside it) and was left out of the registry when the port was cut, so the
    // first read of it reaches index_of()'s std::logic_error -- a throw escaping a noexcept reader is
    // std::terminate. Each row is the donor's registration (b42fd2a07) with its measurement comment, restored;
    // no new call site is wired by this change, and the arms' reachability is the shipped tree's.
    // Flash-Next: each block's attention-half inject folded into the MLP half's fused mixer reads
    // (ops::hyper_connection_inject_mix; models/qwen4_exp/execution/forward.cpp; candidates sec. 7.3 D6).
    // Same bits.
    {"INFERNIX_TMP_HC_INJECT_FOLD", Scope::Qwen4, Kind::Flag},
    // =<file>: the offloaded-expert models' startup link and CPU expert team rates (Flash-Next's, and the
    // Qwen3.5-122B-A10B's through runtime/expert_offload) are checked against the last good ones saved in
    // that file; a reading below 0.85 of the saved rate is measured again, and the saved rate kept when
    // that is low too (core/machine_calibration.h; candidates sec. 7.3 D11). Same bits. Read in
    // core/machine_calibration.cpp; the donor's four call sites are not ported, so the reader runs only
    // when its own entry is called.
    {"INFERNIX_TMP_MACHINE_CALIBRATION", Scope::All, Kind::Value},
    // Flash-Next QSA layers: the output gate applied in the attention's split merge instead of a separate
    // sigmoid_mul launch (ops/qsa/qsa.cu merge_kernel; candidates sec. 7.3 D7). Same bits.
    {"INFERNIX_TMP_QSA_GATE_MERGE", Scope::Qwen4, Kind::Flag},
    // Flash-Next eager prefill chunks: the shared expert on its side stream beside the routed experts,
    // as in decode (models/qwen4_exp/execution/forward.cpp; candidates W18). Same bits.
    {"INFERNIX_TMP_SHARED_SIDE_PREFILL", Scope::Qwen4, Kind::Flag},
    // Flash-Next QSA layers: the [13952,2560] group projection (Q8 Dense8, MXFP8 FP4-Local) writes its query,
    // gate, key, value and index parts directly, without the [13952,T] result and its split_rows copy
    // (ops::linear_qsa_group; models/qwen4_exp/execution/forward.cpp; candidates sec. 7 D7). Same bits.
    {"INFERNIX_TMP_QSA_GROUP_DIRECT", Scope::Qwen4, Kind::Flag},
    // f16-accumulate-prefill on Q8 (Dense8): past 8,192 tokens only the problems measured faster take the route
    // (ops/linear/q8/q8_f16acc.cu q8_f16acc_admits). That reader is noexcept, which is why this row is the
    // urgent one: an unregistered name makes it throw out of a noexcept function, and the server aborts with
    // no diagnostic. The route is unreachable today (FastPath::F16AccumulatePrefill is qualified for the Fp8Row
    // and Mxfp8 dense kernels only, models/qwen4/program/fast_paths.cpp, whose own comment keeps the
    // 1.6-1.9 % adverse measurement that removed Q8 from it), so the trap is armed and not fired; it fires
    // the first time the route is qualified, A/B'd, or reached by tools/ablate.
    {"INFERNIX_TMP_Q8_F16ACC_ADMIT", Scope::Qwen4, Kind::Flag},
};
constexpr std::size_t kCount = std::size(kSwitches);

const char* environment(const char* name) {
#ifdef _MSC_VER
#    pragma warning(push)
#    pragma warning(disable : 4996) // std::getenv: read once, before any thread could change it
#endif
    return std::getenv(name);
#ifdef _MSC_VER
#    pragma warning(pop)
#endif
}

// Every registered switch's raw value, read together once.
const std::array<std::optional<std::string>, kCount>& snapshot() {
    static const auto values = [] {
        std::array<std::optional<std::string>, kCount> out;
        for (std::size_t i = 0; i < kCount; ++i) {
            if (const char* v = environment(std::string(kSwitches[i].name).c_str()); v != nullptr && *v != '\0') {
                out[i] = std::string(v);
            }
        }
        return out;
    }();
    return values;
}

std::size_t index_of(std::string_view name) {
    for (std::size_t i = 0; i < kCount; ++i) {
        if (kSwitches[i].name == name) { return i; }
    }
    throw std::logic_error("temporary switch " + std::string(name) + " is not registered (core/temporary_switches.cpp)");
}

[[noreturn]] void malformed(std::string_view name, const std::string& text, const char* expected) {
    throw std::invalid_argument(std::string(name) + "=" + text + ": expected " + expected);
}

bool parse_long(const std::string& text, long lo, long hi, long& out) {
    if (text.empty()) { return false; }
    char* end = nullptr;
    errno     = 0;
    out       = std::strtol(text.c_str(), &end, 10);
    return errno == 0 && end != nullptr && *end == '\0' && out >= lo && out <= hi;
}

bool parse_double(const std::string& text, double& out) {
    if (text.empty()) { return false; }
    char* end = nullptr;
    errno     = 0;
    out       = std::strtod(text.c_str(), &end);
    return errno == 0 && end != nullptr && *end == '\0' && std::isfinite(out);
}

// "a,b" -> a and b (no comma: b empty).
std::pair<std::string, std::string> split_comma(const std::string& text) {
    const auto comma = text.find(',');
    if (comma == std::string::npos) { return {text, {}}; }
    return {text.substr(0, comma), text.substr(comma + 1)};
}

GwShape read_gw_shape() {
    const auto v = value("INFERNIX_TMP_GW_SHAPE");
    if (!v) { return {}; }
    const auto bad = [&] { malformed("INFERNIX_TMP_GW_SHAPE", *v, "<rows>x<stages>, rows 16, 32 or 64 and stages 1-4 (for example 32x3)"); };
    const std::size_t x = v->find('x');
    long rows = 0, stages = 0;
    if (x == std::string::npos || !parse_long(v->substr(0, x), 16, 64, rows) || !parse_long(v->substr(x + 1), 1, 4, stages) ||
        (rows != 16 && rows != 32 && rows != 64)) {
        bad();
    }
    return {static_cast<int>(rows), static_cast<int>(stages)};
}

double read_continuing_prompt() {
    const auto v = value("INFERNIX_TMP_CONTINUING_PROMPT");
    if (!v) { return 0.0; }
    double fraction = 0.0;
    if (!parse_double(*v, fraction) || !(fraction > 0.0 && fraction <= 1.0)) {
        malformed("INFERNIX_TMP_CONTINUING_PROMPT", *v, "a fraction in (0, 1]");
    }
    return fraction;
}

OffloadSwitches read_offload() {
    OffloadSwitches s;
    const auto reject = [&](const char* name, const std::string& v) { s.errors.push_back(std::string(name) + "=" + v); };
    if (const auto v = value("INFERNIX_TMP_LINK_SHARE")) {
        double share = 0.0;
        if (*v == "auto") {
            s.link_share = OffloadSwitches::LinkShare::kAuto;
        } else if (*v == "divisor") {
            s.link_share = OffloadSwitches::LinkShare::kForcedDivisor;
        } else if (parse_double(*v, share) && share > 0.0 && share <= 1.0) {
            s.link_share       = OffloadSwitches::LinkShare::kFixed;
            s.link_share_fixed = share;
        } else {
            reject("INFERNIX_TMP_LINK_SHARE", *v);
        }
    }
    if (const auto v = value("INFERNIX_TMP_CPU_PLACEMENT")) {
        const auto [mode, count] = split_comma(*v);
        long workers             = 0;
        const bool counted       = count.empty() || parse_long(count, 1, 40, workers);
        if (counted && (mode == "default" || mode == "physical" || mode == "physical-set")) {
            s.placement = mode == "physical"       ? OffloadSwitches::Placement::kPhysical
                          : mode == "physical-set" ? OffloadSwitches::Placement::kPhysicalSet
                                                   : OffloadSwitches::Placement::kDefault;
            s.workers   = static_cast<std::uint32_t>(workers);
        } else {
            reject("INFERNIX_TMP_CPU_PLACEMENT", *v);
        }
    }
    if (const auto v = value("INFERNIX_TMP_STAGING_SLOTS")) {
        long slots = 0;
        if (parse_long(*v, 8, 512, slots)) {
            s.staging_slots = static_cast<std::int32_t>(slots);
        } else {
            reject("INFERNIX_TMP_STAGING_SLOTS", *v);
        }
    }
    return s;
}

} // namespace

std::optional<std::string> value(std::string_view name) { return snapshot()[index_of(name)]; }

bool flag(std::string_view name) {
    const auto v = value(name);
    if (!v || *v == "0") { return false; }
    if (*v == "1") { return true; }
    malformed(name, *v, "0 or 1");
}

std::int64_t integer(std::string_view name, std::int64_t fallback, std::int64_t lo, std::int64_t hi) {
    const auto v = value(name);
    if (!v) { return fallback; }
    char* end = nullptr;
    errno     = 0;
    const long long out = std::strtoll(v->c_str(), &end, 10);
    if (errno != 0 || end == nullptr || *end != '\0' || out < lo || out > hi) {
        malformed(name, *v, ("an integer in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]").c_str());
    }
    return out;
}

double number(std::string_view name, double fallback, double lo, double hi) {
    const auto v = value(name);
    if (!v) { return fallback; }
    double out = 0.0;
    if (!parse_double(*v, out) || !(out >= lo && out <= hi)) {
        malformed(name, *v, ("a number in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]").c_str());
    }
    return out;
}

double continuing_prompt() {
    static const double fraction = read_continuing_prompt();
    return fraction;
}

GwShape gw_shape() {
    static const GwShape shape = read_gw_shape();
    return shape;
}

const OffloadSwitches& offload() {
    static const OffloadSwitches switches = read_offload();
    return switches;
}

std::string describe(Scope scope) {
    const auto& values = snapshot();
    // A malformed arm fails here, at startup, rather than at its first use.
    if ((static_cast<unsigned>(scope) & static_cast<unsigned>(Scope::Qwen3_5)) != 0) {
        (void)gw_shape();
    }
    // The offloaded-expert switches act on the Qwen families alone: Inkling 2 neither parses nor reports them.
    const bool offload_families = (static_cast<unsigned>(scope) & static_cast<unsigned>(Scope::All)) != 0;
    if (offload_families) { (void)continuing_prompt(); }
    std::string out;
    for (std::size_t i = 0; i < kCount; ++i) {
        if ((static_cast<unsigned>(kSwitches[i].scope) & static_cast<unsigned>(scope)) == 0) { continue; }
        if (kSwitches[i].kind == Kind::Flag) { (void)flag(kSwitches[i].name); }
        if (!out.empty()) { out += " | "; }
        out += std::string(kSwitches[i].name) + "=" + (values[i] ? *values[i] : std::string("unset"));
    }
    if (const OffloadSwitches& offloaded = offload(); offload_families && !offloaded.errors.empty()) {
        out += "; ignored (invalid):";
        for (const auto& error : offloaded.errors) { out += " " + error; }
    }
    return out;
}

} // namespace infernix::temporary_switches

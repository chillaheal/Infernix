// INFERNIX_TMP_CONTINUING_PROMPT (core/temporary_switches.h): describe(), which every Qwen-family Engine start calls,
// parses it, so a malformed value fails the start instead of the first offloaded prompt pass, and a fraction in (0, 1]
// is read as given (unset: 0); Inkling 2's list leaves it out. The CTest entries set the variable; the argument is
// "malformed" or the fraction expected.

// The second gate below is the one this suite was extended for. A reader of an UNREGISTERED name throws
// std::logic_error out of index_of(), and one of them -- q8_f16acc.cu's q8_f16acc_admits -- is noexcept, so
// the throw is a std::terminate of the whole server with no diagnostic. The upstream port shipped the read
// and dropped the registration, and nothing in the tree noticed: the registry and its readers are in
// different libraries, and the route is unreachable today, so the failure was armed and unfired. A sweep of
// the tree's reads against describe()'s registry is the gate that refuses that shape for every switch, on
// the host, with no route needed.
#ifdef INFERNIX_SOURCE_DIR
#    include <filesystem>
#    include <fstream>
#    include <set>
#    include <sstream>
#    include <vector>
#endif

#include "core/temporary_switches.h"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#ifdef INFERNIX_SOURCE_DIR
namespace {

// Every INFERNIX_TMP_* name that is READ as a string literal anywhere under src/ -- the four readers, in
// any spelling: qualified (temporary_switches::value("..."), the readers in every model and op file) and
// unqualified (value("..."), the parsing functions inside the registry itself).
bool is_reader_call(const std::string& text, std::size_t open) {
    static const std::vector<std::string> readers = {"value", "flag", "integer", "number"};
    for (const std::string& reader : readers) {
        if (open < reader.size()) { continue; }
        if (text.compare(open - reader.size(), reader.size(), reader) != 0) { continue; }
        // The reader's own name, not the tail of some other identifier: the character before it has to
        // be a colon (the qualified call) or a non-word character (the unqualified call in the registry).
        if (reader.size() < open) {
            const char before = text[open - reader.size() - 1];
            const bool qualified = before == ':' && open - reader.size() >= 2 &&
                                   text[open - reader.size() - 2] == ':';
            const bool bare = !(before == '_' || (before >= 'a' && before <= 'z') ||
                                (before >= 'A' && before <= 'Z') || (before >= '0' && before <= '9'));
            if (!qualified && !bare) { continue; }
        }
        return true;
    }
    return false;
}

std::set<std::string> names_read_in_tree() {
    const std::filesystem::path root{std::string(INFERNIX_SOURCE_DIR) + "/src"};
    std::set<std::string> found;
    std::error_code ec;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(root, ec)) {
        if (!entry.is_regular_file()) { continue; }
        const std::string file = entry.path().filename().string();
        const auto ends_with     = [&file](const char* suffix) {
            const std::size_t n = std::string(suffix).size();
            return file.size() >= n && file.compare(file.size() - n, n, suffix) == 0;
        };
        if (!ends_with(".cpp") && !ends_with(".h") && !ends_with(".cu") && !ends_with(".cuh")) { continue; }
        std::ifstream in(entry.path(), std::ios::binary);
        if (!in) { continue; }
        std::ostringstream buf;
        buf << in.rdbuf();
        const std::string text = buf.str();
        for (std::size_t at = 0; (at = text.find("INFERNIX_TMP_", at)) != std::string::npos;) {
            std::size_t end = at;
            while (end < text.size() &&
                   ((text[end] >= 'A' && text[end] <= 'Z') || (text[end] >= '0' && text[end] <= '9') ||
                    text[end] == '_')) {
                ++end;
            }
            const std::string token = text.substr(at, end - at);
            const std::size_t start = at;
            at                      = end;
            // A READ, and only a read: the token has to sit inside a quoted string that is the opening
            // argument of one of the four readers, with whitespace allowed between the parenthesis and
            // the quote. A comment, a malformed() argument, a registration row and a describe() label are
            // text about switches, not calls to read them.
            if (end >= text.size() || text[end] != '"') { continue; }        // ends at the closing quote
            if (start == 0 || text[start - 1] != '"') { continue; }          // starts after an opening one
            std::size_t probe = start - 1;
            while (probe > 0 && (text[probe - 1] == ' ' || text[probe - 1] == '\n' ||
                                 text[probe - 1] == '\t' || text[probe - 1] == '\r')) {
                --probe;
            }
            if (probe == 0 || text[probe - 1] != '(') { continue; }
            if (!is_reader_call(text, probe - 1)) { continue; }
            found.insert(token);
        }
    }
    return found;
}

} // namespace
#endif

int main(int argc, char** argv) {
    namespace switches = infernix::temporary_switches;
    if (argc < 2 || argc > 3) {
        std::cerr << "usage: infernix_temporary_switches_test malformed|<expected fraction> [decode_share]\n";
        return 2;
    }
    const std::string expected = argv[1];
    // Inkling 2's startup line lists the switches that act on it (the decode graphs' edge census and the
    // scheduler's decode share, both read by the Engine core every Program runs), not the offloaded-expert
    // ones, and an offload switch's value, malformed or not, does not fail its start.
    try {
        const std::string inkling = switches::describe(switches::Scope::Inkling2);
        if (inkling.find("INFERNIX_TMP_GRAPH_EDGES=") == std::string::npos ||
            inkling.find("INFERNIX_TMP_DECODE_SHARE=") == std::string::npos ||
            inkling.find("INFERNIX_TMP_DECODE_SHARE_MIN_TOKENS=") == std::string::npos ||
            inkling.find("INFERNIX_TMP_CONTINUING_PROMPT") != std::string::npos ||
            inkling.find("INFERNIX_TMP_LINK_SHARE") != std::string::npos ||
            inkling.find("INFERNIX_TMP_GW_SHAPE") != std::string::npos) {
            std::cerr << "Inkling 2's switches listed wrongly: " << inkling << '\n';
            return 1;
        }
    } catch (const std::invalid_argument& error) {
        std::cerr << "describe(Inkling2) refused an offload switch's value: " << error.what() << '\n';
        return 1;
    }
    try {
        (void)switches::describe(switches::Scope::All);
    } catch (const std::invalid_argument& error) {
        if (expected == "malformed") { return 0; }
        std::cerr << "describe() refused a valid INFERNIX_TMP_CONTINUING_PROMPT: " << error.what() << '\n';
        return 1;
    }
    if (expected == "malformed") {
        std::cerr << "describe() accepted a malformed INFERNIX_TMP_CONTINUING_PROMPT\n";
        return 1;
    }
    if (switches::continuing_prompt() != std::stod(expected)) {
        std::cerr << "INFERNIX_TMP_CONTINUING_PROMPT read as " << switches::continuing_prompt() << ", expected "
                  << expected << '\n';
        return 1;
    }
    // The decode share's switches, read by decode_share_from_environment() at Engine construction:
    // registered, so the readers resolve (an unregistered name throws std::logic_error), the arm's
    // value reaches them, and every Qwen-family start's line lists them (unset: the scheduler's
    // share 0, the behaviour without the switch).
    const bool armed = argc == 3 && expected == "0" && argv[2] == std::string("decode_share");
    if (switches::number("INFERNIX_TMP_DECODE_SHARE", 0.0, 0.0, 1.0) != (armed ? 0.5 : 0.0) ||
        switches::integer("INFERNIX_TMP_DECODE_SHARE_MIN_TOKENS", 0, 0,
                          std::numeric_limits<std::uint32_t>::max()) != (armed ? 32768 : 0)) {
        std::cerr << "the decode share switches read wrongly\n";
        return 1;
    }
    const std::string suffix = armed ? "=0.5" : "=unset";
    const std::string token  = armed ? "=32768" : "=unset";
    if (const std::string line = switches::describe(switches::Scope::All);
        line.find("INFERNIX_TMP_DECODE_SHARE" + suffix) == std::string::npos ||
        line.find("INFERNIX_TMP_DECODE_SHARE_MIN_TOKENS" + token) == std::string::npos) {
        std::cerr << "the startup line lists the decode share switches wrongly: " << line << '\n';
        return 1;
    }
    // Every reader's name resolves, including the six the port shipped a read for without a registration.
    // value() on an unregistered name throws std::logic_error, and one of these readers --
    // q8_f16acc.cu's q8_f16acc_admits -- is noexcept, so the throw is a std::terminate of the whole
    // server. The Q8 route is unreachable today (F16AccumulatePrefill is qualified for the Fp8Row and
    // Mxfp8 dense kernels), so no run of the engine proves the arm: the registration, and this check, are
    // the evidence.
    for (const char* name : {"INFERNIX_TMP_Q8_F16ACC_ADMIT", "INFERNIX_TMP_MACHINE_CALIBRATION",
                             "INFERNIX_TMP_HC_INJECT_FOLD", "INFERNIX_TMP_QSA_GATE_MERGE",
                             "INFERNIX_TMP_QSA_GROUP_DIRECT", "INFERNIX_TMP_SHARED_SIDE_PREFILL"}) {
        try {
            (void)switches::value(name);
        } catch (const std::logic_error& error) {
            std::cerr << "a switch the tree reads is not registered: " << error.what() << '\n';
            return 1;
        }
    }
#ifdef INFERNIX_SOURCE_DIR
    // The sweep, so the class cannot come back with the next port: every name src/ reads has to be in the
    // registry, and describe(Scope::Every) is the registry's own published list (Every overlaps every
    // scope, so its line carries each row). The count is printed: a sweep that found nothing would pass
    // every check above for the wrong reason, and this line is where that shows.
    {
        const std::set<std::string> reads = names_read_in_tree();
        const std::string                 all = switches::describe(switches::Scope::Every);
        for (const auto& name : reads) {
            if (all.find(name + "=") == std::string::npos) {
                std::cerr << "src/ reads " << name
                          << ", which core/temporary_switches.cpp does not register: the first read of it "
                             "throws std::logic_error out of index_of()\n";
                return 1;
            }
        }
        std::cout << "switch reads swept in src/: " << reads.size() << ", all registered\n";
        if (reads.size() < 10) {
            std::cerr << "the switch sweep found " << reads.size()
                      << " reads, below the count this tree has: the sweep is not sweeping\n";
            return 1;
        }
    }
#endif
    std::cout << "PASS temporary switches\n";
    return 0;
}

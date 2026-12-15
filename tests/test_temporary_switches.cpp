// INFERNIX_TMP_CONTINUING_PROMPT (core/temporary_switches.h): describe(), which every Qwen-family Engine start calls,
// parses it, so a malformed value fails the start instead of the first offloaded prompt pass, and a fraction in (0, 1]
// is read as given (unset: 0); Inkling 2's list leaves it out. The CTest entries set the variable; the argument is
// "malformed" or the fraction expected.

#include "core/temporary_switches.h"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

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
    std::cout << "PASS temporary switches\n";
    return 0;
}

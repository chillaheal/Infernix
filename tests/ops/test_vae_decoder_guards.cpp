// The VAE decoder wrappers' validation guards, host-only. Every case below is a REFUSAL, and each
// wrapper validates before it launches, so no CUDA device is needed and this suite must never skip --
// the same standing as tests/ops/test_image_joint_limits.cpp, which refuses on these grounds.
//
// What is pinned is the ORDER of the guards, not only that a refusal exists. The case this suite was
// written for: ops::avg_down took its modulus by out.ne[0] BEFORE the shape3(out, ...) that validates
// that same field, so an out with ne[0] == 0 -- the shape include/infernix/ops/vae_decoder.h documents as
// invalid -- was a division by zero: a SIGFPE inside a validating wrapper, before any shape check ran, in
// a shape no caller of the decode graph can legalise. A test that "asserts the throw" cannot observe that
// failure mode: the process dies, so the check's own existence is the gate. Its sibling dupup3d ordered
// the pair the other way (out validated, x's channel count as the divisor), and Tensor's own
// is_contiguous() refuses any dimension <= 0, which is what keeps both divisors nonzero -- the clause
// says so where the division happens.
//
// Each case compares the WHOLE refusal text. An entry that stopped on a different check answers with
// other words, and an entry that reached its launch answers by crashing this suite; both are failures.
//
// VAE_DECODER_GUARDS_TEST: PASS

#include "core/tensor.h"
#include "infernix/ops/vae_decoder.h"

#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what, const std::string& detail = {}) {
    std::cout << (ok ? "ok: " : "FAIL: ") << what;
    if (!detail.empty()) { std::cout << " -- " << detail; }
    std::cout << '\n' << std::flush;
    if (!ok) { ++failures; }
}

// One refusal, text compared whole.
template <typename Fn>
void refuses(const std::string& name, const Fn& fn, const std::string& text) {
    try {
        fn();
        check(false, name, "the call was ACCEPTED: it reached the launch");
    } catch (const std::invalid_argument& error) {
        const std::string got = error.what();
        check(got == text, name, "refused with \"" + got + "\", want \"" + text + "\"");
    } catch (const std::exception& error) {
        check(false, name, std::string("threw something other than invalid_argument: ") + error.what());
    }
}

// Host storage, sized for the shape the operand DECLARES. The bytes are never read: these wrappers
// validate the shape and the divisibility rule before the launch, and every case here is refused at one
// of those. Tensor's constructor rejects a zero dimension, which is why a zero is written onto ne by the
// caller afterwards -- the shape under test, not a shape the type can be handed.
struct Plane {
    std::vector<std::uint16_t> bytes;
    infernix::Tensor           tensor;
    Plane(std::int32_t c, std::int32_t h, std::int32_t w)
        : bytes(static_cast<std::size_t>(c) * static_cast<std::size_t>(h) *
                static_cast<std::size_t>(w)),
          tensor(bytes.data(), infernix::DType::BF16, {c, h, w, 1}) {}
    // The zero the case asks for. is_contiguous() rejects ne[i] <= 0, which is half of what the suite
    // pins: the wrapper must refuse on the SHAPE, and it must do it before dividing by that field.
    void zero_channel() { tensor.ne[0] = 0; }
};

constexpr std::int32_t kCin = 4, kH = 8, kW = 8;

} // namespace

int main() {
    // ---- avg_down: the case the review found, and the guards it shares with its siblings ----
    {
        Plane x(kCin, kH, kW);
        Plane out(2, kH / 2, kW / 2);
        out.zero_channel();
        infernix::Tensor out_v = out.tensor;
        refuses("avg_down refuses an out with no channels (the divisor of its own divisibility rule)",
                [&] { infernix::ops::avg_down(x.tensor, 1, out_v, nullptr); }, "avg_down: invalid out");
    }
    {
        Plane x(kCin, kH, kW);
        Plane out(2, kH / 2, kW / 2);
        infernix::Tensor out_v = out.tensor;
        refuses("avg_down refuses a factor outside 1 and 2",
                [&] { infernix::ops::avg_down(x.tensor, 3, out_v, nullptr); },
                "avg_down: factor_t must be 1 or 2");
    }
    {
        Plane x(kCin, kH + 1, kW);  // odd H
        Plane out(2, kH / 2, kW / 2);
        infernix::Tensor out_v = out.tensor;
        refuses("avg_down refuses an odd side",
                [&] { infernix::ops::avg_down(x.tensor, 1, out_v, nullptr); },
                "avg_down: invalid x (H,W must be even)");
    }
    {
        // The divisibility rule IS reached, with a divisor the wrapper has already validated: Cin*1*4 =
        // 16 over Cout = 5. A guard that refused every out on its shape, or an early return, would answer
        // here with "invalid out" and this check says so.
        Plane x(kCin, kH, kW);
        Plane out(5, kH / 2, kW / 2);
        infernix::Tensor out_v = out.tensor;
        refuses("avg_down refuses an indivisible channel pair (the modulus runs, on a nonzero divisor)",
                [&] { infernix::ops::avg_down(x.tensor, 1, out_v, nullptr); },
                "avg_down: Cin*factor not divisible by Cout");
    }
    {
        Plane x(kCin, kH, kW);
        Plane out(2, kH / 2 + 1, kW / 2);  // out's side is not H/2
        infernix::Tensor out_v = out.tensor;
        refuses("avg_down refuses an out of the wrong extent",
                [&] { infernix::ops::avg_down(x.tensor, 1, out_v, nullptr); }, "avg_down: invalid out");
    }

    // ---- dupup3d: the same pair on the other operand (its divisor is x's channel count) ----
    {
        Plane x(kCin, kH, kW);
        x.zero_channel();
        Plane out(kCin * 4, kH * 2, kW * 2);
        infernix::Tensor out_v = out.tensor;
        refuses("dupup3d refuses an x with no channels (the divisor of its own divisibility rule)",
                [&] { infernix::ops::dupup3d(x.tensor, 1, out_v, nullptr); }, "dupup3d: invalid x");
    }
    {
        // The modulus is reached with a validated nonzero divisor: Cin = 3 does not divide
        // Cout*factor*4 = 16. A guard that refused every out on its shape -- or an early return before
        // the rule -- answers here with "invalid out", which this check says.
        Plane x(3, kH, kW);            // Cin = 3: Cout*1*4 = 16 is not divisible by 3
        Plane out(4, kH * 2, kW * 2);
        infernix::Tensor out_v = out.tensor;
        refuses("dupup3d refuses an indivisible channel pair (the modulus runs, on a nonzero divisor)",
                [&] { infernix::ops::dupup3d(x.tensor, 1, out_v, nullptr); },
                "dupup3d: Cout*factor not divisible by Cin");
    }
    {
        Plane x(kCin, kH, kW);
        Plane out(kCin * 4, kH, kW * 2);  // the H axis is not doubled
        infernix::Tensor out_v = out.tensor;
        refuses("dupup3d refuses an out that is not the doubled side",
                [&] { infernix::ops::dupup3d(x.tensor, 1, out_v, nullptr); }, "dupup3d: invalid out");
    }

    std::cout << (failures == 0 ? "VAE_DECODER_GUARDS_TEST: PASS" : "VAE_DECODER_GUARDS_TEST: FAIL")
              << '\n';
    return failures == 0 ? 0 : 1;
}

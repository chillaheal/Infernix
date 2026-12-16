#include "models/qwen_image/scheduler.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace infernix::models::qwen_image {

double calculate_shift(const SchedulerConstants& c, std::size_t image_seq_len) noexcept {
    // The token counts are the artifact's JSON integers; they are widened here rather than stored as
    // doubles, so an artifact that declares 8192.0 never reaches this arithmetic (see the reader).
    const double max_seq = static_cast<double>(c.max_image_seq_len);
    const double base_seq = static_cast<double>(c.base_image_seq_len);
    const double m = (c.max_shift - c.base_shift) / (max_seq - base_seq);
    const double b = c.base_shift - m * base_seq;
    return static_cast<double>(image_seq_len) * m + b;
}

Schedule build_schedule(const SchedulerConstants& c, std::size_t steps, double mu) {
    // PRECONDITION: steps >= 2. Both ends of that floor are arithmetic, not taste -- the input sigmas
    // below are linspace(1.0, 1/steps, steps) computed over (steps - 1), and the stretch reads
    // shifted[steps - 1] -- so steps == 1 divides 0 by 0 and emits NaN sigmas, and steps == 0 reads one
    // element before the vector. The served route is gated twice before it gets here
    // (src/serve/openai_images.cpp's step-count check and the family's own minimum_steps in
    // plugins/image/families/qwen_image_2_1.cpp, whose comment states this same floor), and every other
    // caller of this host module is refused by name here rather than drawing a NaN schedule.
    if (steps < 2) {
        throw std::invalid_argument("image schedule: steps must be at least 2, got " +
                                    std::to_string(steps) + ": the input sigmas are linspace(1.0, 1/steps,"
                                    " steps) over (steps - 1) and the stretch reads shifted[steps - 1]");
    }
    // Input sigmas = linspace(1.0, 1/steps, steps); the value is computed in double and cast to the
    // float32 pipeline boundary (set_timesteps runs in float32).
    std::vector<float> sig_in(steps);
    for (std::size_t i = 0; i < steps; ++i) {
        const double t = 1.0 + (1.0 / static_cast<double>(steps) - 1.0) *
                              static_cast<double>(i) / static_cast<double>(steps - 1);
        sig_in[i] = static_cast<float>(t);
    }

    // Dynamic exponential time shift, elementwise in float32: sigma -> exp(mu) / (exp(mu) + (1/sigma - 1)).
    const float emu = static_cast<float>(std::exp(mu));
    std::vector<float> shifted(steps);
    for (std::size_t i = 0; i < steps; ++i) {
        const float t = sig_in[i];
        const float inv = 1.0F / t - 1.0F;
        shifted[i] = emu / (emu + inv);
    }

    // Stretch to the terminal (shift_terminal): rescale (1 - sigma) so the last entry reaches the
    // terminal, then append the terminal 0.0 sigma (invert_sigmas is off).
    const float one_minus_last = 1.0F - shifted[steps - 1];
    const float scale = one_minus_last / (1.0F - static_cast<float>(c.shift_terminal));
    std::vector<float> sigmas(steps + 1, 0.0F);
    for (std::size_t i = 0; i < steps; ++i) sigmas[i] = 1.0F - ((1.0F - shifted[i]) / scale);
    sigmas[steps] = 0.0F;

    std::vector<float> timesteps(steps);
    // static_cast<float> of the artifact's integer 1000 is the same float32 the previous double 1000.0
    // produced, so the certified timesteps do not move.
    for (std::size_t i = 0; i < steps; ++i) {
        timesteps[i] = sigmas[i] * static_cast<float>(c.num_train_timesteps);
    }

    return Schedule{std::move(sigmas), std::move(timesteps)};
}

} // namespace infernix::models::qwen_image

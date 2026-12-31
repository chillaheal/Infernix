#pragma once

// The picture-producing path ONE job runs through, shared by the serving route (src/serve) and the picture
// families (plugins/image), which both compile this header. These are the bytes the --reproducible contract
// is about: the progress units a watchdog measures, the reference block that enters the joint sequence, and
// the mapping from the decoder's four channels to the RGBA8 picture. Two copies of them is how a route
// starts answering a picture that is a fraction off the other one, so there is one copy, here, and each
// caller is a thin call over it. Header-only (everything inline), and C++20-visible: it names no
// std::expected, so the serving library compiles it at its own standard.
//
// What is HERE is the family-neutral half: the arithmetic, the order and the byte mapping, over the
// image layer's own types. What names a model family's type is not -- deriving the pipeline's progress
// view from a job record, and encoding one plane with the family's own VAE -- lives with that family
// (plugins/image/families/qwen_image_job_helpers.h), because the include area may not include models
// (docs/maintainer/engine-architecture.md, "Source layering") and the serving route, which compiles this
// header, reaches a model through the public Engine and never through a header. The family's half calls
// the functions below, so the halves stay one path.

#include "infernix/image/job_types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::image {

// The pipeline's units (steps + VAE) mapped onto the job's 0-100. The job's last unit is the picture on
// disk, which the caller claims after the job returns. The family's adapter names the units and the route's
// job store receives the percent, so the ONE mapping is here: a route that mapped the units its own way
// answers with a percent the watchdog's stall window was not opened on.
[[nodiscard]] inline int image_job_percent(std::size_t units_done, std::size_t units_total) {
    return static_cast<int>(units_done * 100 / units_total);
}

// One completed unit claimed on the image layer's own progress record (infernix/image/job_progress.h): the
// percent above, stamped with the record's own clock. The route's job store and the family's seam each own
// their record of a running job (serve/image_job_progress.h and infernix/image/job_types.h), both expose
// advance and arm, and the point where the stall window opens is the record's. A null progress (a caller
// without a stored job) is the plain route, and serve/http_transport.h's ticker measures nothing before
// arm() -- serve/image_job_progress.h says why.
inline bool advance_image_job_progress(ImageJobProgress& state, std::size_t units_done,
                                       std::size_t units_total) {
    return state.advance(image_job_percent(units_done, units_total));
}

// One host-prepared reference plane per call, encoded with the SAME VAE the job decodes with, appended to
// the constant reference block of the joint sequence: `ref_latents` grows by the plane's tokens and
// `ref_grids` gains its latent grid. The caller drives the loop over its own reference list, in the order
// the client sent them, which is the order the ti2i template numbered them and the order
// build_joint_layout scatters them into the sequence -- three lists that must agree, so they are driven by
// this one loop. `encode` is the family's own (the VAE is the family's): it turns one PreparedReference
// into the latents and the latent grid that enter the sequence, and every device allocation is inside it
// and freed before it returns, success or throw alike.
template <typename Encode>
inline void append_reference_image_planes(const std::vector<PreparedReference>& references,
                                          Encode&& encode,
                                          std::vector<std::uint16_t>& ref_latents,
                                          std::vector<std::pair<std::uint32_t, std::uint32_t>>& ref_grids) {
    for (const PreparedReference& reference : references) {
        const auto encoded = encode(reference);
        ref_latents.insert(ref_latents.end(), encoded.latents.begin(), encoded.latents.end());
        ref_grids.emplace_back(encoded.height_lat, encoded.width_lat);
    }
}

// One signed-unit sample to an 8-bit byte: clamp, then the midpoint-preserving scale. The route's picture
// and the family's picture are the same bytes because the same line writes them.
[[nodiscard]] inline float to_unit8(float signed_unit) {
    const double v = std::max(-1.0, std::min(1.0, static_cast<double>(signed_unit)));
    return static_cast<float>(std::lround(255.0 * 0.5 * (v + 1.0)));
}

// Four channels in, four channels out: the decoder's channel-major [4, height, width] plane in the VAE's
// own semantic range becomes RGBA8 with the VAE's own fourth channel as the alpha -- never composited,
// which is what lets a transparent picture come back transparent.
[[nodiscard]] inline std::vector<std::uint8_t> rgba_from_generated_channels(
    const std::vector<float>& channels, std::uint32_t width, std::uint32_t height) {
    const std::size_t pixels = static_cast<std::size_t>(width) * height;
    if (channels.size() != 4ULL * pixels) {
        throw std::runtime_error("image job: the decoded plane is not the four channels the VAE emits");
    }
    std::vector<std::uint8_t> rgba(4ULL * pixels);
    for (std::size_t i = 0; i < pixels; ++i) {
        for (std::size_t c = 0; c < 4ULL; ++c) {
            rgba[4ULL * i + c] = static_cast<std::uint8_t>(to_unit8(channels[c * pixels + i]));
        }
    }
    return rgba;
}

} // namespace infernix::image

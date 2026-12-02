#pragma once

// The picture-producing path ONE job runs through, shared by the serving route (src/serve) and the picture
// families (plugins/image), which both compile this header. These are the bytes the --reproducible contract
// is about: the progress units a watchdog measures, the reference block that enters the joint sequence, and
// the mapping from the decoder's four channels to the RGBA8 picture. Two copies of them is how a route
// starts answering a picture that is a fraction off the other one, so there is one copy, here, and each
// caller is a thin call over it. Header-only (everything inline), and C++20-visible: it names no
// std::expected, so the serving library compiles it at its own standard.

#include "infernix/image/job_types.h"
#include "models/qwen_image/image_pipeline.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace infernix::image {

namespace qi = infernix::models::qwen_image;

// The pipeline's units (steps + VAE) mapped onto the job's 0-100, and the opening of its stall window. The
// job's last unit is the picture on disk, which the caller claims after the job returns. A null progress
// (a caller without a stored job) is the plain route, and serve/http_transport.h's ticker measures nothing
// before arm() -- serve/image_job_progress.h says why.
//
// Templated on the progress state, because the route's job store and the family's seam each own their
// record of a running job (serve/image_job_progress.h and infernix/image/job_types.h): both expose advance
// and arm, and the ONE thing that must not have two copies is the units-to-percent mapping and the point
// where the stall window opens.
template <typename Progress>
struct ImageJobProgressAdapterFor final : qi::ImageJobProgressView {
    explicit ImageJobProgressAdapterFor(Progress* state) : state_(state) {}
    [[nodiscard]] bool step(std::size_t units_done, std::size_t units_total) override {
        return state_->advance(static_cast<int>(units_done * 100 / units_total));
    }
    // Opens this job's stall window as the DiT loop begins.
    void arm() override { state_->arm(); }
    Progress* state_;
};

// The family's spelling: the image layer's own progress record.
using ImageJobProgressAdapter = ImageJobProgressAdapterFor<ImageJobProgress>;

// One host-prepared reference plane, encoded with the SAME VAE the job decodes with, appended to the
// constant reference block of the joint sequence: `inputs.ref_latents` grows by its tokens and
// `inputs.ref_grids` gains its latent grid. The caller drives the loop over its own reference list, in the
// order the client sent them, which is the order the ti2i template numbered them and the order
// build_joint_layout scatters them into the sequence -- three lists that must agree, so they are driven by
// that one loop and this one encoder. Every device allocation is inside encode_reference_image and freed
// before it returns, success or throw alike.
inline void append_reference_block(artifact::Reader& reader, const qi::VaeWeights& vae,
                                   const std::vector<float>& pixels,
                                   std::uint32_t height_px, std::uint32_t width_px,
                                   const std::vector<float>& latents_mean,
                                   const std::vector<float>& latents_std,
                                   qi::ImageJobInputs& inputs, cudaStream_t stream) {
    qi::ReferenceEncodeInputs encode_in;
    encode_in.pixels       = pixels;
    encode_in.latents_mean = latents_mean;
    encode_in.latents_std  = latents_std;
    encode_in.height_px    = height_px;
    encode_in.width_px     = width_px;
    const qi::EncodedReference encoded =
        qi::encode_reference_image(reader, vae, encode_in, stream);
    inputs.ref_latents.insert(inputs.ref_latents.end(), encoded.latents.begin(),
                              encoded.latents.end());
    inputs.ref_grids.emplace_back(encoded.height_lat, encoded.width_lat);
}

// The same, for a family job's reference list: one call per plane, in request order.
inline void append_reference_blocks(artifact::Reader& reader, const qi::VaeWeights& vae,
                                    const std::vector<PreparedReference>& references,
                                    const std::vector<float>& latents_mean,
                                    const std::vector<float>& latents_std,
                                    qi::ImageJobInputs& inputs, cudaStream_t stream) {
    for (const PreparedReference& reference : references) {
        append_reference_block(reader, vae, reference.vae.pixels, reference.vae.height_px,
                               reference.vae.width_px, latents_mean, latents_std, inputs, stream);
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

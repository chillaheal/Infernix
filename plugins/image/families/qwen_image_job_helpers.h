#pragma once

// The Qwen-Image family's half of the picture-producing path: the derivation of the pipeline's progress
// view and the VAE encode of a reference plane. Both name types of the model layer (the pipeline's
// ImageJobProgressView, its ReferenceEncodeInputs/EncodedReference and its encoder), so they belong to
// the family and not to the include area, which the serving route compiles and which may not reach
// models at all. What is shared with the route stays shared: the units-to-percent mapping, the loop over
// the reference list and the RGBA mapping are the ONE copies in infernix/image/job_helpers.h, and this
// header calls them. The serving route includes neither this header nor a models header.

#include "infernix/image/job_helpers.h"
#include "infernix/image/job_types.h"
#include "models/qwen_image/image_pipeline.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace infernix::image {

namespace qi = infernix::models::qwen_image;

// The family's spelling of the pipeline's progress view over the image layer's own progress record: the
// units the pipeline reports (steps + VAE) become this job's 0-100 through the shared mapping, and the
// opening of the stall window is the record's own. A null progress (a caller without a stored job) is the
// plain route, and serve/http_transport.h's ticker measures nothing before arm() --
// serve/image_job_progress.h says why.
template <typename Progress>
struct ImageJobProgressAdapterFor final : qi::ImageJobProgressView {
    explicit ImageJobProgressAdapterFor(Progress* state) : state_(state) {}
    [[nodiscard]] bool step(std::size_t units_done, std::size_t units_total) override {
        return advance_image_job_progress(*state_, units_done, units_total);
    }
    // Opens this job's stall window as the DiT loop begins.
    void arm() override { state_->arm(); }
    Progress* state_;
};

// The family's job store speaks this one.
using ImageJobProgressAdapter = ImageJobProgressAdapterFor<ImageJobProgress>;

// One host-prepared reference plane through the family's own VAE: the plane's pixels, the artifact's
// latent mean/std and the job's stream in, the DiT-ready reference block out. The device allocations are
// inside qi::encode_reference_image and freed before it returns, success or throw alike.
[[nodiscard]] inline qi::EncodedReference encode_reference_image_plane(
    artifact::Reader& reader, const qi::VaeWeights& vae, const ReferencePixels& plane,
    const std::vector<float>& latents_mean, const std::vector<float>& latents_std,
    cudaStream_t stream) {
    qi::ReferenceEncodeInputs encode_in;
    encode_in.pixels       = plane.pixels;
    encode_in.latents_mean = latents_mean;
    encode_in.latents_std  = latents_std;
    encode_in.height_px    = plane.height_px;
    encode_in.width_px     = plane.width_px;
    return qi::encode_reference_image(reader, vae, encode_in, stream);
}

// The family's route over the shared reference loop: the encode above per plane, appended to the job's
// own ref_latents/ref_grids, in the order the client sent them.
inline void append_reference_blocks(artifact::Reader& reader, const qi::VaeWeights& vae,
                                    const std::vector<PreparedReference>& references,
                                    const std::vector<float>& latents_mean,
                                    const std::vector<float>& latents_std,
                                    qi::ImageJobInputs& inputs, cudaStream_t stream) {
    append_reference_image_planes(
        references,
        [&](const PreparedReference& reference) {
            return encode_reference_image_plane(reader, vae, reference.vae, latents_mean,
                                                latents_std, stream);
        },
        inputs.ref_latents, inputs.ref_grids);
}

// The same, for the single plane a caller already holds.
inline void append_reference_block(artifact::Reader& reader, const qi::VaeWeights& vae,
                                   const std::vector<float>& pixels,
                                   std::uint32_t height_px, std::uint32_t width_px,
                                   const std::vector<float>& latents_mean,
                                   const std::vector<float>& latents_std,
                                   qi::ImageJobInputs& inputs, cudaStream_t stream) {
    ReferencePixels plane;
    plane.pixels     = pixels;
    plane.height_px  = height_px;
    plane.width_px   = width_px;
    const qi::EncodedReference encoded =
        encode_reference_image_plane(reader, vae, plane, latents_mean, latents_std, stream);
    inputs.ref_latents.insert(inputs.ref_latents.end(), encoded.latents.begin(),
                              encoded.latents.end());
    inputs.ref_grids.emplace_back(encoded.height_lat, encoded.width_lat);
}

} // namespace infernix::image

#pragma once

// #75 reference/edit-image host preparation: the OpenAI `image` payload becomes the exact
// pixel plane the reference pipeline hands the VAE encoder. Owns base64, media decode and the
// geometry/resize/normalize math -- all pure host work that must finish BEFORE the interlude
// takes VRAM. The device encode itself is the family's, inside the yield.

#include "infernix/image/family.h"   // FamilyConstants: the grid the plane is snapped on, the lane it is priced for
#include "infernix/image/job_types.h" // the plane records, which are the family's value types

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::serve {

// The planes are the picture family's OWN value types, not a serving-side copy of them: what this lane
// produces from one decode and one resize is exactly what the family is asked to prepare a job from, and
// spelling the same three fields a second time is how a lane and a family drift apart -- the family would
// encode one record while the route priced another. The shapes are in infernix/image/job_types.h:
//   ReferencePixels       the VAE encoder's input plane: channel-major [4, height_px, width_px] float in
//                         [-1,1] with the source alpha carried RAW as the fourth channel (never
//                         composited); height/width are the reference geometry, multiples of 32.
//   ReferenceVisionPlane  the vision encoder's copy of the SAME resized picture: row-major RGB8 with the
//                         alpha composited over white (PIL paste semantics) -- the checkpoint was trained
//                         on this flattened copy for the Qwen3-VL tower only; the VAE plane keeps the raw
//                         alpha and is never composited.
//   PreparedReference     both copies from one decode + one resize, in the order the client sent them.
//                         `vae` is byte-identical to what prepare_reference_image returns.
//                         source_width_px/source_height_px are the DECODED size, before the geometry snap:
//                         the canvas of an edit follows the reference's aspect, and it must follow the
//                         picture the client sent rather than the plane the VAE was fed (see
//                         openai_images.h resolve_canvas_geometry).
using infernix::image::PreparedReference;
using infernix::image::ReferencePixels;
using infernix::image::ReferenceVisionPlane;

using ReferencePlanes = infernix::image::PreparedReference;

// Strict base64 (the OpenAI `image` payload's data URI and every reference plane input). Exposed
// because the M1 tokenization gate grades it against an oracle vector whose length is not a multiple
// of 3 -- the case that a fixed 16/8/0 byte shift silently decodes as a zero last byte. Throws
// std::invalid_argument on a bad length, character, or misplaced/short padding.
[[nodiscard]] std::vector<std::uint8_t> base64_decode(std::string_view text);

// Flatten an RGBA8 run over white with PIL's paste(mask=alpha) rounding. Exposed for the
// tokenization gate's oracle vector; production uses prepare_reference_planes.
[[nodiscard]] std::vector<std::uint8_t> composite_rgba_over_white(const std::uint8_t* rgba,
                                                                   std::size_t pixels);

// Vision-tower grid over one snapped plane: patch 16 x spatial_merge 2 = 32 px per vision token.
// Each vision token expands to 4 latent slots in the joint sequence, so for a plane on the
// 32-grid 4 * vision_token_count == the VAE token count (H/16 * W/16). build_token_metadata
// raises if that equality ever fails.
//
// The 32 below is that ARCHITECTURAL product, not a family knob: the picture architecture's vision
// encoder takes 16-pixel patches and its merger folds them 2x2, so a vision token is 32 px on a side
// for every family that speaks this geometry. FamilyConstants carries the patch side
// (vision_patch_px = 16) because the family's ledger bills a patch grid of that side; the merge factor
// has no second supported value in the architecture, so it is not configuration and the divisor here is
// named as the literal it is. A family with a different merge factor is a different vision geometry, and
// it lands here -- with the joint-layout equality above as the gate that says so.
[[nodiscard]] constexpr std::uint64_t vision_token_count(std::uint32_t height_px,
                                                         std::uint32_t width_px) noexcept {
    return static_cast<std::uint64_t>(height_px / 32) * (width_px / 32);
}

// The pipeline's condition-image resize, byte-exact to
// PIL.Image.resize((dst_w, dst_h), resample=LANCZOS, reducing_gap=None) on RGBA input: the
// premultiplied-"RGBa" round trip Image.resize performs around an RGBA resize, then the separable
// windowed-sinc resample (horizontal pass first) with Pillow's 22-bit fixed-point coefficients,
// per-window normalization and clip8. `rgba` is row-major RGBA8 of src_w x src_h; `dst` comes back
// row-major RGBA8 of dst_w x dst_h. Exposed because the P1 gate grades it against Pillow's own
// output; production uses prepare_reference_planes. Throws std::invalid_argument on a null plane or a
// non-positive dimension.
void resize_rgba_pil_lanczos(const std::uint8_t* rgba, int src_w, int src_h, int dst_w, int dst_h,
                             std::vector<std::uint8_t>& dst);

// Decode the base64 payload, decode the image (PNG keeps its alpha as the fourth channel; other
// formats get an opaque alpha), snap to the reference geometry -- the pipeline's
// calculate_dimensions(1024^2, aspect ratio), rounded to the family's pixel grid -- and resize it with
// resize_rgba_pil_lanczos above, which is what VaeImageProcessor does (its processor is constructed
// with no resample override, so the "lanczos" default governs BOTH the VAE copy and the vision copy).
// The family's contract is what the plane is sized against: its `spatial_downscale` field gives the grid
// the plane is snapped to (that times the DiT's 2x2 packing, serve::image_latent_grid_px) -- the same snap
// the output canvas goes through, because a reference plane and the picture drawn from it have to land on
// one lattice -- and its vision-lane fields (`vision_patch_px`, `maximum_reference_patches`) give the patch
// grid the encoder is handed and the ceiling the image VRAM ledger charges that lane up to. A plane past
// that ceiling is refused HERE, as the documented 400, rather than by the device step as a 500. The 1024^2
// target area is the pipeline's own condition-image size, not a family limit, and stays here. Throws
// std::invalid_argument for invalid base64, an undecodable/degenerate image, an aspect the snap cannot
// tile, or a plane over the family's priced ceiling, and media::decode::Error for a decoded-size budget
// violation.
[[nodiscard]] ReferencePlanes prepare_reference_planes(
    const std::string& payload, const infernix::image::FamilyConstants& family);

// The same plane for a caller that reads its geometry from a live artifact's declared decoder and names no
// family: the snap grid is given, and the vision-lane ceiling is left to the family's own guard inside the
// yield (it is the caller that priced the lane, and this caller priced none).
[[nodiscard]] ReferencePlanes prepare_reference_planes(const std::string& payload,
                                                       std::uint32_t spatial_downscale);

// The VAE plane alone (the historical entry point; == prepare_reference_planes(payload,
// spatial_downscale).vae).
[[nodiscard]] ReferencePixels prepare_reference_image(const std::string& payload,
                                                      std::uint32_t spatial_downscale);

} // namespace infernix::serve

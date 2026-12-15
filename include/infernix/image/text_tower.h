#pragma once

// The shipped picture family's text-conditioning module: a prompt STRING becomes the DiT's token-major
// BF16 conditioning. Per call: render the processor's own chat_template.jinja for the single user turn,
// encode with the genuine Qwen3-VL tokenizer, and run the production text tower
// (models/qwen_image/text_tower.h) on the yielded interlude VRAM -- the forward executes INSIDE the image
// job, exactly where the device may be touched. First use lazy-binds the artifact's text tower and
// dequantizes the FP8 embedding table ONCE (~1.2 GiB host, cached for the process).
//
// This is the family's machinery, not the route's: the serving layer names no tokenizer, no template and
// no tower, and asks the family's three steps for a job. The family's prepare step renders (host work,
// which is what the price and the joint ceiling are measured on) and its execute step runs the forward
// inside the yield. An unset artifact or processor directory throws on first use, and a family that was
// never given one refuses at `init_family`, before the lane starts.
//
// The declarations are public for one reason: the device-qualified gates of tests/models/qwen_image grade
// THE PRODUCTION renderer, packer and forwarder against the genuine processor's own tensors, which is
// only evidence if it drives the function the route drives.

#include "infernix/image/job_types.h"
#include "models/qwen_image/image_weights.h"
#include "models/qwen_image/text_tower.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::image {

// The renderer's answer: `RenderedPrompt` (the rendered text, its templated ids, the dropped system rows)
// is declared in infernix/image/job_types.h, because the prepared job carries it to the device step.

// The device-free prompt half of the family's route: the tokenizer and chat template only, no device and
// no artifact. `processor_dir` holds tokenizer.json, tokenizer_config.json and chat_template.jinja (the
// HF Qwen3-VL processor directory). Lazy: the files load on the first prompt.
[[nodiscard]] std::function<RenderedPrompt(const std::string& prompt)>
make_tower_prompt_renderer(const std::string& processor_dir);

// The family's conditioning, in the two halves the VRAM handoff needs: the tower's rows and the mask of
// the kept rows that carry the picture.
struct ConditionedPromptEmbeds {
    std::vector<std::uint16_t> prompt_embeds; // [(S - drop_rows) * hidden] BF16 bits, pre-final-norm
    std::vector<std::uint8_t> image_pad_mask; // [S - drop_rows], 1 on the rows that carry the picture
};

// The edit route's RAW template strings, byte-identical to the diffusers pipeline's constants
// (pipeline_qwenimage21.py prompt_template_t2i / prompt_template_ti2i). The pipeline formats these
// strings and hands them straight to the processor; it does NOT run them through
// chat_template.jinja -- the two tokenize differently. render_t2i_template must stay
// byte-identical to what the production chat-template renderer produces today (the certified t2i route);
// the ti2i form carries one "<image{i}><|vision_start|><|image_pad|><|vision_end|>" block per condition
// image, the literal <imageN> being plain text. Only <|image_pad|> is expanded by the processor
// (host-side reproduction gated by test_image_edit_template).
[[nodiscard]] std::string render_t2i_template(std::string_view prompt);
[[nodiscard]] std::string render_ti2i_template(std::string_view prompt, std::size_t image_count);

// ---- the edit route's host conditioning (the M4/M5 seam) ----------------------------------------
//
// A reference never reaches the DiT as pixels: the processor turns its white-composited plane into
// the vision tower's patch rows, and the tokenizer turns the template's single <|image_pad|> into
// one id per vision token. Both are pure host work that has to finish BEFORE the interlude asks for
// VRAM.

// What the processor's patchify does to one plane -- the shipped Qwen3VL image processor inherits
// Qwen2VLImageProcessor.patchify, verified in that file's source: rows arrive in
// (block_h, block_w, merge_h, merge_w) order over the (h/patch, w/patch) grid, and each row is
// channel-major over [channel, temporal, patch, patch] with the single frame DUPLICATED along the
// temporal axis; every value is float32 (v / 255 - mean[c]) / std[c] rounded to BF16 -- a DIVISION by
// 255 as the processor does, never a multiply by the reciprocal, which is one float32 ULP off and
// flips the BF16 rounding of ~1 value in 256. Production
// takes the constants from the artifact's own VisionDims; the explicit form lets the host gate run
// on the processor's numbers without opening the artifact.
struct VisionPatchGeometry {
    std::uint32_t patch    = 0; // vision_config.patch_size
    std::uint32_t temporal = 0; // vision_config.temporal_patch_size
    std::uint32_t merge    = 0; // vision_config.spatial_merge_size
    float mean[3]    = {0.5F, 0.5F, 0.5F}; // preprocessor_config.json image_mean
    float std_dev[3] = {0.5F, 0.5F, 0.5F}; // preprocessor_config.json image_std
};

[[nodiscard]] std::vector<std::uint16_t> pack_vision_patches(const ReferenceVisionPlane& plane,
                                                              const VisionPatchGeometry& geometry);
[[nodiscard]] std::vector<std::uint16_t> pack_vision_patches(const ReferenceVisionPlane& plane,
                                                              const models::qwen_image::VisionDims& dims);

// The processor's in-place expansion of the template's one <|image_pad|> per reference: pad #i
// becomes tokens_per_image[i] copies, in template order. Throws when the ids do not carry exactly
// one pad per reference (the x4 invariant itself is checked where the planes are built).
[[nodiscard]] std::vector<int> expand_image_pads(const std::vector<int>& ids,
                                                 const std::vector<std::uint64_t>& tokens_per_image);

// The edit route's prompt half: the RAW ti2i template for tokens_per_image.size() references,
// encoded with the genuine tokenizer and every pad expanded. drop_rows is the t2i route's: the pads
// sit after the dropped system line, so the prefix length does not move.
[[nodiscard]] std::function<RenderedPrompt(const std::string& prompt,
                                           const std::vector<std::uint64_t>& tokens_per_image)>
make_tower_reference_prompt_renderer(const std::string& processor_dir);

// The edit route's device halves, counterpart to make_tower_prompt_embeds_provider. Both lazy-bind
// and share one tower, embedding table and vision bind with the t2i provider for the same artifact
// path; both must run inside the interlude.
[[nodiscard]] std::function<models::qwen_image::ConditionedVision(const ReferenceVisionPlane& plane)>
make_tower_vision_rows_provider(const std::string& image_artifact_path);
[[nodiscard]] std::function<ConditionedPromptEmbeds(const RenderedPrompt& rendered,
                                                    const models::qwen_image::ConditionedVision& vision)>
make_tower_conditioned_embeds_provider(const std::string& image_artifact_path);

// The text-to-image route's device half: an ALREADY RENDERED prompt (prepare rendered it on the host,
// before the yield) becomes the DiT's conditioning rows. The forward is the half that needs the VRAM the
// interlude hands over.
[[nodiscard]] std::function<std::vector<std::uint16_t>(const RenderedPrompt& rendered)>
make_tower_prompt_embeds_provider(const std::string& image_artifact_path);

} // namespace infernix::image

#pragma once
// A picture family is a compile-time decision, selected by name from a fixed set. There is
// no registry and no discovery: serve_options parses the operator's --image-family into one
// enum value, one switch in this header hands out the matching family, and an artifact the
// family cannot bind is refused at bind time by the existing recipe check.
#include "infernix/image/job_types.h"
#include "infernix/ops/image_joint_limits.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace infernix::image {

enum class ImageFamilyKind { QwenImage2_1 };

// The numbers that are a family's fact, not the protocol's: what a request may ask for and
// what the family's sidecar is called. /v1/capabilities advertises exactly these, so they
// are the external contract and change only together with the schema tests and docs.
struct FamilyConstants {
    std::uint32_t default_width = 0;
    std::uint32_t default_height = 0;
    std::uint32_t default_steps = 0;
    std::uint32_t minimum_dimension = 0;
    std::uint32_t maximum_dimension = 0;
    std::uint32_t minimum_steps = 0;
    std::uint32_t maximum_steps = 0;
    double minimum_cfg_scale = 0.0;
    double maximum_cfg_scale = 0.0;
    std::size_t maximum_references = 0;
    double canvas_target_area = 0.0;
    std::uint32_t latent_channels = 0;
    std::uint32_t spatial_downscale = 0;
    std::uint32_t joint_max_tokens = 0;      // ops::kImageJointMaxTokens for this family
    std::string_view prompt_enhancer_model;   // empty => prompt_enhance is refused
};

[[nodiscard]] std::optional<ImageFamilyKind> parse_image_family(std::string_view name) noexcept;
[[nodiscard]] std::string_view image_family_names_for_help() noexcept;

// one switch, no registry
inline std::optional<ImageFamilyKind> parse_image_family(std::string_view name) noexcept {
    if (name == "qwen-image-2-1") { return ImageFamilyKind::QwenImage2_1; }
    return std::nullopt;   // the caller turns this into a startup error naming the allowed set
}

inline std::string_view image_family_names_for_help() noexcept { return "qwen-image-2-1"; }

// The selected family's advertised contract, for the kind the operator's name resolved to. It lives in
// the plain-data half, above the steps gate, for the same reason the constants themselves do: it is a
// struct of numbers with no std::expected in it, and the C++20 serving layer is what publishes and
// enforces these limits -- src/serve/image_startup.cpp resolves the family once at startup and hands
// this contract to the request parsers, the capability document, the injected chat tool and the
// generation service, so no request limit is a protocol literal on the surface they validate and publish
// -- the numbers they enforce and the numbers a client reads are the same fields of the same object. The
// chat tool's schema PROSE is a separate surface and is not that yet: src/serve/chat_image_tool.cpp
// states its ranges as literal text ("a multiple of 32 in [32,2048]", "(W/16)x(H/16)", "2 to 100",
// "1 to 20") and derives only the joint ceiling and the reference cap from this contract; deriving the
// rest of it is the chat tool's own task, not settled by this file's claim. Defined in the
// family's own file over the one switch below: a contract is only ever reachable through a family the
// operator named, and a family that was not named is never reached.
[[nodiscard]] const FamilyConstants& family_constants_for(ImageFamilyKind kind) noexcept;

} // namespace infernix::image

// The family's three steps return std::expected, which the project compiles per target at C++23 (the
// serving library is C++20, whose standard library does not provide it). The enum, the constants and
// the name selection above are plain data and the option parser's whole need, so they stay visible to
// every translation unit; the steps appear exactly where std::expected exists, which is where they are
// called -- the plugin and, from Task 3, the service. They are never called from a C++20 target.
#if !defined(__CUDACC__)
#    if defined(_MSVC_LANG)
#        if defined(_HAS_CXX23) && _HAS_CXX23
#            define INFERNIX_IMAGE_FAMILY_STEPS 1
#        endif
#    elif __cplusplus >= 202302L
#        define INFERNIX_IMAGE_FAMILY_STEPS 1
#    endif
#endif

#ifdef INFERNIX_IMAGE_FAMILY_STEPS
#    include <expected>
#    include <exception>
#    include <memory>
#    include <string>

namespace infernix::image {

struct ImageFamily {
    std::string_view name;
    FamilyConstants constants;
    // Host only: render the prompt, build the conditioning, decide the canvas. No device.
    std::expected<PreparedJob, std::string> (*prepare)(const PreparedJobRequest&) noexcept = nullptr;
    // The VRAM the prepared job needs, from the artifact-owned topology. Never a guessed factor.
    [[nodiscard]] std::uint64_t (*need)(const PreparedJob&) noexcept = nullptr;
    // The device work. No HTTP, no json, no job store.
    [[nodiscard]] std::expected<FinishedPicture, std::string>
        (*execute)(const PreparedJob&, void* image_stream,
                   const std::shared_ptr<ImageJobProgress>&) noexcept = nullptr;
};

// The shipped family's named factory. One concrete function per family, named by the switch below:
// a new family is a file in plugins/image/families and one case here, never an entry in a table.
[[nodiscard]] const ImageFamily& qwen_image_2_1_family();

// The family's host half over facts the caller read from one artifact: the named refusals (the canvas
// outside the dimension range, the step count, the guidance, the reference count, true CFG without a
// negative prompt, a lane whose joint sequence passes the family's ceiling), the snapped canvas, the token
// terms the price reads, the verbatim forwarding of the arrays the serving layer handed in, and the peak
// the admission books. Public because it is the whole of prepare that runs without a card: the suite
// qualifies it against a record it writes, and the prepare step below is this function over the artifact's
// own reading of the same record.
[[nodiscard]] std::expected<PreparedJob, std::string>
prepare_qwen_image_2_1_from_facts(const PreparedJobRequest& request,
                                  const FamilyArtifactFacts& facts) noexcept;

[[nodiscard]] const ImageFamily& image_family_for(ImageFamilyKind kind) noexcept;

inline const ImageFamily& image_family_for(ImageFamilyKind kind) noexcept {
    switch (kind) {
    case ImageFamilyKind::QwenImage2_1: return qwen_image_2_1_family();
    }
    std::terminate();      // every enumerator is handled above; a new one must be added here
}

} // namespace infernix::image

#endif // INFERNIX_IMAGE_FAMILY_STEPS

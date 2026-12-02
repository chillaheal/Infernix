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
    // The picture lane's own geometry, in the contract rather than in a model header the protocol would
    // have to include: a reference plane is snapped on the family's grid and is then handed to the family's
    // vision encoder as a (side / vision_patch_px) grid of patches, and the VRAM the lane is charged for
    // that encoder is priced up to a CEILING -- the widest plane the family's encoder will accept. The
    // serving layer decodes and snaps a reference (media is the lane's, and the plugin may not touch it), so
    // it has to know that ceiling to refuse a plane no admission decision took -- and the only honest source
    // for it is the family that bills the lane. The two numbers are the family's ledger's own, filled from
    // the same derivation in the family's file, so the plane the route admits and the plane the ledger
    // charges are read from one definition.
    //
    // vision_patch_px is the ARCHITECTURE's fixed vision patch side (16 px), not a per-family tuning:
    // the picture architecture's encoder takes 16-pixel patches and its merger folds them 2x2, so one
    // vision token is 16 * 2 = 32 px on a side for every family that speaks this geometry. The contract
    // carries the patch side because the family's ledger bills a patch grid of that side; the merge
    // factor is fixed at 2 by the architecture and has no second supported value, so it is deliberately
    // NOT a field here -- adding one would widen the shared contract for a value nothing varies, and a
    // family that needed a different merge factor is a different vision geometry, whose joint layout
    // (ops build_token_metadata: 4 pad rows per vision token, the VAE token equality) refuses it. The
    // route's own /32 divisor (serve::vision_token_count) is that same product.
    std::uint32_t vision_patch_px = 0;
    std::uint32_t maximum_reference_patches = 0;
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
// chat tool's schema is the fourth of those surfaces and is no exception to it: the tool's prose -- the
// grid a side is a multiple of, the dimension range, the default canvas, the pixels per latent row, the
// step range and its default, the guidance range and its off value, beside the joint-sequence ceiling and
// the reference cap -- is substituted out of THIS struct, field by field, in
// plugins/image/serve/chat_image_tool.cpp, so the schema the model reads can never advertise a limit the
// parser refuses outside of, and no family number in it is a literal the artifact could outgrow. The one
// figure the schema writes out is the largest edit measured to draw on this machine -- a measurement of a
// finished run, not a limit anything enforces, and no field states it. Defined in the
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

namespace spdlog {
class logger;
}

namespace infernix::image {

// Why a job could not be prepared, in the caller's vocabulary. The family owns the FACT -- which arm of
// the request, which ceiling, which artifact reading decided it -- and the serving layer owns the status
// code, the wire `code` and the field the refusal blames, because those are the protocol's contract.
// The serving layer therefore never reads a family's prose to decide them: a message match would make
// the documented HTTP surface depend on how a family happened to word an answer, which is the failure
// the lane's own typed seams (ImageInterludeInFlight, ImageInterludeBusy) were introduced to remove.
enum class PrepareRefusal : std::uint8_t {
    // The arm the lane's OWN parser accepted and the family then refused. Both read the same
    // FamilyConstants, so a disagreement is the server's bug and not the client's to retry: the shipped
    // answer is the 500 image_request_unservable (src/serve/image_generation_service.cpp maps it), never a
    // 400 -- a client that got a 400 here would be told to fix a request the parser had already passed.
    Request,
    PromptTooLong, // a lane's joint sequence is over the family's ceiling: the client's 400, with its numbers
    Unpriceable,   // the artifact's own answer cannot price this job: our 500, naming the field
    Artifact,      // the artifact cannot be read or bound: the documented 503, whose words never carry it
};
struct PreparedJobFailure {
    PrepareRefusal kind = PrepareRefusal::Artifact;
    // The family's own words, with the numbers it refused against. The caller publishes them for a
    // client-facing refusal and logs them for an Artifact one, whose answer is the service's own.
    std::string message;
};

// Why the device work did not finish. The three are three different answers to the model that asked for
// the picture: "the draw failed" (retrying is right), "a kernel refused the geometry it was handed"
// (retrying reproduces it, and the host admission is the bug), "a weight could not be bound" (the
// artifact lane, not the request). The production executor produced that taxonomy by the C++ type it
// threw; the seam keeps it as data, so the serving layer maps it without catching a model layer's type.
enum class ExecuteFailure : std::uint8_t {
    Draw,            // the ordinary failure of a draw: 500 image_generation_failed
    KernelRefused,   // an Op rejected its input shape/range: 500 image_request_unservable
    ArtifactBind,    // a weight was not bound or streamable: 500 image_artifact_failed
};
struct FinishedJobFailure {
    ExecuteFailure kind = ExecuteFailure::Draw;
    std::string message; // travels to the client and the stored record, as the thrown what() did
};

struct ImageFamily {
    std::string_view name;
    FamilyConstants constants;
    // Host only: render the prompt, build the conditioning, decide the canvas, price the sequences.
    // No device, and no artifact write.
    std::expected<PreparedJob, PreparedJobFailure> (*prepare)(const PreparedJobRequest&) noexcept = nullptr;
    // The VRAM the prepared job needs, from the artifact-owned topology. Never a guessed factor.
    // Zero prices nothing: the caller refuses a job it cannot admit, and never serves one.
    [[nodiscard]] std::uint64_t (*need)(const PreparedJob&) noexcept = nullptr;
    // The device work. No HTTP, no json, no job store.
    [[nodiscard]] std::expected<FinishedPicture, FinishedJobFailure>
        (*execute)(const PreparedJob&, void* image_stream,
                   const std::shared_ptr<ImageJobProgress>&) noexcept = nullptr;
};

// What the operator's --image-artifact / --image-text-processor pair hands the family it was named
// for: the two paths the family binds and renders with. A family is never built over a guess, and a
// family that cannot name both is not built at all.
struct FamilyInitOptions {
    std::string artifact_path;   // the .infernix image artifact the family binds and streams from
    std::string processor_path;  // the Qwen3-VL processor directory the family renders prompts with
    // The application logger the device job reports its stage telemetry to. The lane owns the terminal
    // panel, so the family hands its lines to the logger it was given and never writes raw stderr.
    std::shared_ptr<spdlog::logger> logger;
};

// Build the family the operator named, over the two paths it was given. This is the lane's ONE family
// construction: it reads the artifact's declarations and the processor's files NOW, so an artifact that
// cannot be bound, a component that is missing, and a processor directory without a tokenizer are all
// STARTUP failures -- the same shape a bad --image-artifact activation plan already has -- and never a
// 503 that a running server discovers on the first request. The family it returns is the one the switch
// in this header hands out, over the configuration this call recorded for it.
[[nodiscard]] std::expected<ImageFamily, std::string>
init_family(ImageFamilyKind kind, const FamilyInitOptions& options);

// The shipped family's named factory. One concrete function per family, named by the switch below:
// a new family is a file in plugins/image/families and one case here, never an entry in a table.
[[nodiscard]] const ImageFamily& qwen_image_2_1_family();

// The family's host half over facts the caller read from one artifact: the named refusals (the canvas
// outside the dimension range, the step count, the guidance, the reference count, true CFG without a
// negative prompt, a lane whose joint sequence passes the family's ceiling, an artifact whose declared
// shapes cannot price a job), the snapped canvas, the token terms the price reads, the verbatim
// forwarding of the arrays the serving layer handed in, and the peak the admission books. Public because
// it is the whole of prepare that runs without a card: the suite qualifies it against a record it writes
// (the rows a prompt renders are part of that record, in PreparedJobRequest::prompt_rows), and the
// prepare step below is this function over the artifact's own reading of the same record and the
// family's own rendering of the same prompt.
[[nodiscard]] std::expected<PreparedJob, PreparedJobFailure>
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

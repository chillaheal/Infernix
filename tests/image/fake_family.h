#pragma once
// The picture family the image service's host suite drives.
//
// The service is built over ONE family (ImageGenerationService::Dependencies::family), so the suite that
// qualifies the service's policy -- the yield, the leasing walk, the job store's transitions, the enhancer
// gate, the documented HTTP surface -- drives a family that answers from fields the case sets and records
// what it was asked to do. The non-family cases (job safety, 429s, restoration faults, canvas stepping,
// progress) are unchanged by this: they set the seams the way they set the providers they replaced, and
// read the same answers.
//
// What is NOT faked, on purpose: the price. prepare delegates to the shipped family's own host half
// (prepare_qwen_image_2_1_from_facts) over hand-written facts, and need runs the model layer's ledger over
// the record that produced. A suite-price of its own would certify a route the shipped family does not
// serve -- the exact drift the VRAM-threshold cases exist to catch, and the reason the decoder topology
// comes from the committed checkpoint fixture.
//
// The seams are std::functions in one process-wide State (the family is a static picture over plain
// function pointers, so its steps reach the case's fields the way the production family reaches the
// configuration init_family recorded). reset() restores the fixed defaults; every case calls it first.
#include "artifact/schema.h"                 // artifact::ArtifactError, whose type names one execute failure
#include "infernix/image/family.h"
#include "infernix/image/job_types.h"
#include "models/qwen_image/image_device_need.h"

#include <cstdint>
#include <expected>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace fake_family {

namespace qi = infernix::models::qwen_image;
using infernix::image::ExecuteFailure;
using infernix::image::FinishedJobFailure;
using infernix::image::FinishedPicture;
using infernix::image::ImageJobProgress;
using infernix::image::PrepareRefusal;
using infernix::image::PreparedJob;
using infernix::image::PreparedJobFailure;
using infernix::image::PreparedJobRequest;
using infernix::image::PreparedReference;
using infernix::image::RenderedPrompt;

// The seams, in the shapes the suite's helpers already had.
struct Seams {
    // The t2i render (the prompt the family's tokenizer would produce) and the ti2i one, pads included.
    std::function<RenderedPrompt(const std::string&)> renderer;
    std::function<RenderedPrompt(const std::string&, const std::vector<std::uint64_t>&)>
        reference_renderer;
    // The tower forward's answer: the conditioning rows the device step would run.
    std::function<std::vector<std::uint16_t>(const RenderedPrompt&)> embeds;
    // The artifact's four host-side answers, exactly as the providers handed them.
    std::function<infernix::image::DiTDims()> dims;
    std::function<infernix::image::VisionLaneDims()> vision;
    std::function<infernix::image::VaeTopology()> vae_topology;
    std::function<infernix::image::ResidentLedger()> resident_ledger;
    // The device work. Throwing stands for a failed draw, and the C++ type names which of the three
    // answers it is, the way the production executor's throws did: std::invalid_argument is an Op
    // rejecting the geometry it was handed, artifact::ArtifactError an unbindable weight, anything else
    // an ordinary draw failure.
    std::function<FinishedPicture(const PreparedJob&)> executor;

    // The three steps. Null stands for the family that cannot do that step at all, which is the state
    // is_configured() reports (a serve that can never complete a job must not advertise one).
    std::function<std::expected<PreparedJob, PreparedJobFailure>(const PreparedJobRequest&)> prepare;
    std::function<std::uint64_t(const PreparedJob&)> need;
    std::function<std::expected<FinishedPicture, FinishedJobFailure>(
        const PreparedJob&, void*, const std::shared_ptr<ImageJobProgress>&)> execute;

    // A refusal the case wants verbatim, in the family's own vocabulary. It short-circuits the step it
    // names, so a case that means "the artifact answer was unreadable" says PrepareRefusal::Artifact and
    // the words, and the service's mapping -- not the words -- is what the assertions read.
    std::optional<PreparedJobFailure> refuse_prepare;
    std::optional<FinishedJobFailure> refuse_execute;
    // need()'s seam is noexcept: 0 is its "cannot be priced", and this is how a case answers with it.
    bool price_nothing = false;
};

struct Record {
    int prepared = 0;
    int needed   = 0;
    int executed = 0;
    std::vector<PreparedJobRequest> requests;       // one per prepare(), in call order
    std::vector<PreparedJob> jobs;                  // the ones that succeeded
    std::vector<PreparedJob> executed_jobs;         // the record the device step ran on
    std::vector<std::shared_ptr<ImageJobProgress>> progress;
    std::vector<void*> streams;
    std::vector<std::uint64_t> priced;              // what need() answered, per call
    std::string last_refusal;
};

// The render and the tower forward of ONE prompt, done ONCE per job. The canvas is not an input to
// either: the walk re-prepares the job at a dozen canvases and the prompt rows are the same rows at every
// one of them, so the family's render cache (in production, the tower registry keyed by the processor
// directory) answers from the first. The key is the request's seed beside the text, because the seed IS
// the job's identity: the service decides it at submit, every rung of that job's walk carries it, and a
// case that asks twice asks twice -- with the tower run twice.
struct Rendered {
    std::uint64_t seed = 0;
    std::string   text;
    RenderedPrompt render;
    std::vector<std::uint16_t> rows;
};

struct State {
    Seams seams;
    Record record;
    std::vector<Rendered> renders;   // the job's renders, keyed by (seed, text)
};

inline State& state() {
    static State instance;
    return instance;
}

// The ledger request for a prepared job: the same terms the family's own need step builds, so the number
// this suite admits on is the number the shipped family computes.
[[nodiscard]] inline qi::ImageDeviceNeedRequest need_request(const PreparedJob& job) {
    return qi::ImageDeviceNeedRequest{
        .geometry          = qi::ImageGeometry::derive(job.height_px, job.width_px),
        .dims              = job.dit,
        .text_tokens       = job.text_tokens,
        .negative_tokens   = job.negative_tokens,
        .ref_tokens        = job.ref_tokens,
        .blocks_resident   = qi::kImageResidentBlocks,
        .vision_tokens     = job.vision_tokens,
        .vision            = job.vision,
        .reference_lanes   = job.reference_lanes,
        .reference_patches = job.reference_patches,
        .vae               = job.vae,
        .resident          = job.resident,
    };
}

// The vision rows of one reference plane, from the ViT lane's own patch and merge -- the count the
// rendered prompt's pads carry, and the count the joint sequence is sized on.
[[nodiscard]] inline std::uint64_t vision_tokens_of(const PreparedReference& reference,
                                                    const std::uint32_t patch,
                                                    const std::uint32_t merge) {
    return static_cast<std::uint64_t>(reference.vision.height_px / patch / merge) *
           (reference.vision.width_px / patch / merge);
}

// The family's host half: the render, the rows, the facts, and the shipped prepare over them.
[[nodiscard]] inline std::expected<PreparedJob, PreparedJobFailure>
default_prepare(const PreparedJobRequest& request) {
    Seams& seams = state().seams;
    if (seams.refuse_prepare.has_value()) {
        state().record.last_refusal = seams.refuse_prepare->message;
        return std::unexpected(*seams.refuse_prepare);
    }
    const infernix::image::DiTDims         dit    = seams.dims();
    const infernix::image::VaeTopology     vae    = seams.vae_topology();
    const infernix::image::ResidentLedger  ledger = seams.resident_ledger();

    // The two seams an edit needs and a text-to-image request never touches: no vision lane and no
    // processor directory is the family's own unreadable-artifact answer, which is the documented 503 the
    // service gives for it. The suite's text-to-image cases leave them empty, the way they left the two
    // providers empty, so an empty one is only a refusal when the request carries a reference.
    const bool wants_references = !request.referenced_planes().empty();
    if (wants_references && (!seams.vision || !seams.reference_renderer)) {
        const std::string words = !seams.vision
            ? "the image artifact carries no readable vision component, so a request with a reference "
              "cannot be sized"
            : "no image text processor is configured, so the reference prompt cannot be rendered";
        state().record.last_refusal = words;
        return std::unexpected(PreparedJobFailure{PrepareRefusal::Artifact, words});
    }
    // The lane the price bills. For an edit it is the bound ViT's shape; for a text-to-image job the
    // admission priced it as an EMPTY lane (HEAD passed `vision = {}` whenever there were no planes), so
    // the lane's own buffers are billed for nothing -- a lane that runs no tower holds no live set.
    // Passing the real shape for a text-to-image job bills a lane that never runs: the sum grows by the
    // lane's whole live set and the walk's knife-edge cases start walking.
    infernix::image::VisionLaneDims vision;
    const std::uint32_t patch = seams.vision ? seams.vision().patch : 1U;
    const std::uint32_t merge = seams.vision ? seams.vision().merge : 1U;
    std::vector<std::uint64_t> tokens_per_image;
    tokens_per_image.reserve(request.referenced_planes().size());
    for (const PreparedReference& reference : request.referenced_planes()) {
        tokens_per_image.push_back(vision_tokens_of(reference, patch == 0U ? 1U : patch,
                                                    merge == 0U ? 1U : merge));
    }
    if (!tokens_per_image.empty()) { vision = seams.vision(); }

    // The render and the tower forward of ONE prompt, done ONCE per job (see Rendered above).
    const auto render_and_forward = [&](const std::string& text) {
        for (const Rendered& cached : state().renders) {
            if (cached.seed == request.seed && cached.text == text) { return cached; }
        }
        Rendered fresh{.seed = request.seed, .text = text};
        fresh.render = tokens_per_image.empty()
                           ? seams.renderer(text)
                           : seams.reference_renderer(text, tokens_per_image);
        // The family's forward, on the SAME render the price is counted from: the ids that were counted
        // become the conditioning rows the device step runs, and a case that is about WHICH prompts
        // reached the tower -- and which never did, at true_cfg_scale 1 -- reads the calls this seam
        // receives.
        if (seams.embeds) { fresh.rows = seams.embeds(fresh.render); }
        state().renders.push_back(fresh);
        return state().renders.back();
    };
    const Rendered prompt_lane    = render_and_forward(request.prompt);
    Rendered negative_lane;
    if (request.cfg_scale > 1.0) { negative_lane = render_and_forward(request.negative_prompt); }

    PreparedJobRequest priced   = request;
    priced.prompt_rows          = static_cast<std::uint32_t>(prompt_lane.render.tokens());
    priced.negative_prompt_rows = static_cast<std::uint32_t>(negative_lane.render.tokens());
    priced.prompt_embeds        = prompt_lane.rows;
    if (request.cfg_scale > 1.0) { priced.negative_prompt_embeds = negative_lane.rows; }

    infernix::image::FamilyArtifactFacts facts;
    facts.dit      = dit;
    facts.vision   = vision;
    facts.vae      = vae;
    facts.resident = ledger;

    auto job = prepare_qwen_image_2_1_from_facts(priced, facts);
    if (!job.has_value()) {
        state().record.last_refusal = job.error().message;
        return job;
    }
    // The renders travel with the job, as the shipped prepare step leaves them.
    job->prompt          = prompt_lane.render;
    job->negative_prompt = negative_lane.render;
    job->request         = priced;
    return job;
}

// The family's price, one for one: need_qwen_image_2_1 above is `image_device_need(need_request(job))
// .total()` and nothing else. The ledger's separate check_image_device_need_request is deliberately NOT
// called here -- the serve never called it either, and a text-to-image job legitimately carries a bound
// vision lane with no reference plane, which that check exists to refuse in a CALLER that is about to hand
// the lane a plane. A case that means "this cannot be priced" says so with price_nothing.
[[nodiscard]] inline std::uint64_t default_need(const PreparedJob& job) {
    if (state().seams.price_nothing) { return 0ULL; }
    return qi::image_device_need(need_request(job)).total();
}

[[nodiscard]] inline std::expected<FinishedPicture, FinishedJobFailure>
default_execute(const PreparedJob& job, void* image_stream,
                const std::shared_ptr<ImageJobProgress>& progress) {
    return state().seams.executor(job);
}

// The three steps the static family is built over: the trampolines that reach the case's fields, record
// what was asked, and turn a seam's throw into the typed failure the seam promises.
inline std::expected<PreparedJob, PreparedJobFailure>
prepare_step(const PreparedJobRequest& request) noexcept {
    State& s = state();
    ++s.record.prepared;
    s.record.requests.push_back(request);
    if (!s.seams.prepare) {
        return std::unexpected(PreparedJobFailure{
            PrepareRefusal::Artifact, "fake family: no prepare step"});
    }
    try {
        auto job = s.seams.prepare(request);
        if (job.has_value()) { s.record.jobs.push_back(*job); }
        return job;
    } catch (const std::exception& error) {
        s.record.last_refusal = error.what();
        return std::unexpected(
            PreparedJobFailure{PrepareRefusal::Artifact,
                               std::string("fake family prepare: ") + error.what()});
    } catch (...) {
        return std::unexpected(PreparedJobFailure{PrepareRefusal::Artifact,
                                                  "fake family prepare: unknown failure"});
    }
}

inline std::uint64_t need_step(const PreparedJob& job) noexcept {
    State& s = state();
    ++s.record.needed;
    if (!s.seams.need) { return 0ULL; }
    try {
        const std::uint64_t bytes = s.seams.need(job);
        s.record.priced.push_back(bytes);
        return bytes;
    } catch (const std::exception& error) {
        s.record.last_refusal = error.what();
        return 0ULL;   // the seam's own answer to "I cannot price this": the caller refuses, never serves
    } catch (...) {
        return 0ULL;
    }
}

inline std::expected<FinishedPicture, FinishedJobFailure>
execute_step(const PreparedJob& job, void* image_stream,
             const std::shared_ptr<ImageJobProgress>& progress) noexcept {
    State& s = state();
    ++s.record.executed;
    s.record.executed_jobs.push_back(job);
    s.record.progress.push_back(progress);
    s.record.streams.push_back(image_stream);
    if (s.seams.refuse_execute.has_value()) {
        s.record.last_refusal = s.seams.refuse_execute->message;
        return std::unexpected(*s.seams.refuse_execute);
    }
    if (!s.seams.execute) {
        return std::unexpected(FinishedJobFailure{ExecuteFailure::Draw, "fake family: no execute step"});
    }
    try {
        return s.seams.execute(job, image_stream, progress);
    } catch (const std::invalid_argument& error) {
        // An Op rejecting the shape or range it was handed: the host admission's miss, not the client's.
        return std::unexpected(FinishedJobFailure{ExecuteFailure::KernelRefused, error.what()});
    } catch (const infernix::artifact::ArtifactError& error) {
        // A weight that could not be bound or streamed: the artifact lane, not the request.
        return std::unexpected(FinishedJobFailure{ExecuteFailure::ArtifactBind, error.what()});
    } catch (const std::exception& error) {
        return std::unexpected(FinishedJobFailure{ExecuteFailure::Draw, error.what()});
    } catch (...) {
        return std::unexpected(
            FinishedJobFailure{ExecuteFailure::Draw, "fake family execute: unknown failure"});
    }
}

// The suite's fixed defaults, defined by the suite (the hand-written shipped numbers, the fixed render,
// the fixed picture). Every case starts from these, and replaces only the seam its claim is about.
void set_defaults();

inline infernix::image::ImageFamily& family();

// The case's starting point: the fixed seams, an empty record, no refusals -- and the family's three steps
// back, because a case that nulled them (the unconfigured lane) must not leave the next case with them.
inline void reset() {
    state() = State{};
    set_defaults();
    infernix::image::ImageFamily& f = family();
    f.prepare = &prepare_step;
    f.need    = &need_step;
    f.execute = &execute_step;
}

// The family the service is built over. A static, so the reference the service stores stays valid for the
// whole process; the numbers it advertises are the shipped family's, because every boundary in the suite
// (the CFG floor, the grid, the joint ceiling, the reference cap, the enhancer name) is computed from
// them -- a limit the service read from a literal of its own would no longer meet the case that probes it.
//
// NOT const, and that is the point: is_configured() reads this object's THREE STEP POINTERS, so a case that
// means "a family that cannot do this step" -- a lane whose artifact has no readable decoder geometry, no
// resident inventory -- says so by writing a null into family().prepare / .need / .execute. reset() puts the
// trampolines back. The seams below are what those trampolines call; nulling a seam is not the same claim,
// and the suite's unconfigured cases must not confuse the two.
inline infernix::image::ImageFamily& family() {
    static infernix::image::ImageFamily instance{
        /*name=*/"fake-family",
        /*constants=*/infernix::image::qwen_image_2_1_family().constants,
        /*prepare=*/&prepare_step,
        /*need=*/&need_step,
        /*execute=*/&execute_step,
    };
    return instance;
}

} // namespace fake_family

// ImageGenerationService host contract: the synchronous generate() maps every interlude/job
// outcome onto the documented ApiException surface and one legal ImageJobStore terminal state.
// IMAGE_GENERATION_SERVICE_TEST: PASS
#include "serve/image_generation_service.h"

#include "artifact/schema.h"
#include "image/fake_family.h"
#include "image/serve/image_module.h"
#include "infernix/image/family.h"
#include "media/encode/png_encode.h"
#include "models/qwen_image/vae_topology_fixture.h"
#include "serve/http_transport.h"
#include "serve/image_chat_hook.h"
#include "serve/request_log.h"
#include "serve/serve_options.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace infernix::serve;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::cout << (ok ? "ok: " : "FAIL: ") << what << '\n' << std::flush;
    if (!ok) { ++failures; }
}

// The family the service is built with. The service admits a job on this contract's joint ceiling, prices
// a canvas step off its grid, snaps a reference on its downscale and refuses guidance above its CFG floor
// (src/serve/openai_images.h owns no request limits), so every service in this file is constructed over
// the shipped family and every boundary in it is computed from these numbers -- a limit the service read
// from a literal of its own would no longer meet the case that probes it.
const infernix::image::FamilyConstants& qwen_constants() {
    return infernix::image::qwen_image_2_1_family().constants;
}

class FakeRunner final : public ImageInterludeRunner {
public:
    enum class Mode { Run, InFlight, Busy, DrainFail, RestorationFault };

    explicit FakeRunner(Mode mode = Mode::Run) noexcept : mode_(mode) {}

    [[nodiscard]] bool supports_interlude() const noexcept override { return supports; }
    [[nodiscard]] bool is_available() const noexcept override { return available; }

    // The admission question, answered from fields the test sets. A refusal must be visible here
    // BEFORE run() is ever entered: that is the whole point of probing -- a job that cannot fit never
    // closes the LLM's submit door.
    [[nodiscard]] Fit probe(std::uint64_t target_bytes, std::uint64_t margin_bytes) override {
        ++probes;
        probed_target = target_bytes;
        probed_margin = margin_bytes;
        return probe_for ? probe_for(target_bytes) : probe_answer;
    }

    std::uint64_t
    run(std::uint64_t target_bytes, std::uint64_t margin_bytes,
        const std::function<bool(const infernix::ImageInterludeContext&)>& job,
        std::uint64_t host_pin_bytes = 0) override {
        ++runs;
        probed_target = target_bytes; // the shortfall check below reads what the run was asked for
        run_margin    = margin_bytes;
        run_host_pin_bytes = host_pin_bytes;
        if (mode_ == Mode::InFlight) {
            // The seam's contract: the runner translates the Program's single-flight refusal into a
            // type, so the HTTP mapping cannot depend on the words the Program chose.
            throw ImageInterludeInFlight{};
        }
        if (mode_ == Mode::Busy) {
            // The seam again: the Program's soft-fail (the LLM never reached a safe point and the quiesce
            // unwound) must reach the HTTP layer as a TYPE, so a busy card answers 429 and never 500.
            throw ImageInterludeBusy{};
        }
        if (mode_ == Mode::DrainFail) {
            throw std::runtime_error("image interlude: the LLM frontier did not drain in time");
        }
        // A case that needs the yield to fall short for ONE of the two asks -- the rewriter's reserve --
        // and to hold for the other, the picture's own need, says so by target instead of by guesswork.
        const std::uint64_t delivered = freed_for ? freed_for(target_bytes) : freed;
        job(infernix::ImageInterludeContext{.freed_bytes = delivered, .device_free_bytes = device_free,
                                            .image_stream = nullptr,
                                            .host_pin_granted_bytes = host_pin_granted});
        if (mode_ == Mode::RestorationFault) {
            available = false;
            throw std::runtime_error("image interlude: pool restoration was not confirmed");
        }
        return delivered;
    }

    bool supports = true;
    bool available = true;
    // Generous by default so the guard every existing case walks through stays satisfied: the
    // admission compares these against its own computed need plus the margin.
    static constexpr std::uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    static constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
    std::uint64_t freed      = 24ULL * kGiB;
    // The OTHER half of what the interlude reports, and the half that made the live engine refuse a
    // drawable picture: the free bytes on the card at the instant its own pools moved. The probe's
    // device_free_bytes is a reading of a DIFFERENT instant -- possibly of a card another draw had
    // yielded -- so a case that means to be contended sets this one and leaves the probe's generous.
    std::uint64_t device_free = 0;
    // What the interlude's host pin lease hands the job, in the context it runs the job on. Generous by
    // default: a case that walks the gate with a priced loan is not about the grant, and the strict lane
    // reads THIS number (not the probe's) as the authority on what the tier actually lent.
    std::uint64_t host_pin_granted = ~0ULL;
    // When set, answers what the yield actually unmapped per requested target (see run()).
    std::function<std::uint64_t(std::uint64_t)> freed_for = {};
    // The same per-target seam on the OTHER side: a case that needs the admission to refuse the
    // rewriter's reserve and still admit the picture's own, smaller need. Unset, probe_answer is the
    // answer to every ask, which is right for every case but the one that is about the rewriter alone.
    std::function<Fit(std::uint64_t)> probe_for = {};
    Fit probe_answer{.fits = true, .freed_bytes_expected = 24ULL * kGiB, .device_free_bytes = 4ULL * kGiB};
    int probes       = 0;
    int runs         = 0;
    std::uint64_t probed_target = 0;
    std::uint64_t probed_margin = 0;
    std::uint64_t run_margin    = 0;
    // The page-locked host RAM the service asked the interlude to borrow for this job's weight cache. A
    // run that asked for none is a job that will read its DiT blocks from pageable RAM: the loan exists to
    // be requested, so the number the family priced and the number that reaches the seam are checked here.
    std::uint64_t run_host_pin_bytes = 0;

private:
    Mode mode_;
};

// Rendering is the host half of the tower seam: a fixed four-token prompt, with the drop-row count
// non-zero so a mistake (counting the dropped rows as conditioning) changes the need and shows up.
// A rewriter that answers without a sidecar listening on a port, so the service's DECISION about the
// enhancer -- run, skip, or refuse -- is checkable on the host. It counts what it was asked for, because
// the claim under test is usually that it was asked for nothing.
class FakeEnhancer final : public PromptEnhancer {
public:
    // The handle the service hands the enhancer is the family's: the model the 503 names when no sidecar
    // is running is the one this family's contract declares, not a protocol string.
    FakeEnhancer()
        : PromptEnhancer("http://127.0.0.1:9", std::chrono::milliseconds{50},
                         qwen_constants().prompt_enhancer_model) {}

    [[nodiscard]] bool healthy() const override { return healthy_result; }
    void load() const override {
        ++loads;
        // The way the sidecar actually died on this machine: /health answered, the load did not come
        // back, because the ~19 GB it stages cannot be had beside the resident LLM. This is the exact
        // ApiException the worker's POST failure produces in prompt_enhancer.cpp:217.
        if (load_throws) {
            throw ApiException{ApiError{503, "server_error",
                                        "the prompt enhancer at 127.0.0.1:9 is not answering at "
                                        "127.0.0.1:9 (Failed to read connection)", "prompt_enhance",
                                        "image_prompt_enhancer_unavailable"}};
        }
    }
    void unload() const override { ++unloads; }
    [[nodiscard]] EnhancerAnswer rewrite(const std::string& prompt,
                                         const std::vector<std::string>&,
                                         std::uint64_t, std::size_t) const override {
        ++rewrites;
        return EnhancerAnswer{.rewritten_prompt = "REWRITTEN: " + prompt};
    }

    bool healthy_result = true;
    bool load_throws    = false;
    mutable int loads   = 0;
    mutable int unloads = 0;
    mutable int rewrites = 0;
};

// The seams of the family this suite drives, in the shapes the helpers below fill. They are the
// fake_family::Seams fields' own types, spelled once here so a case writes its own answer as a lambda and
// assigns it, exactly as it assigned a provider before.
using infernix::image::PreparedJob;
using infernix::image::PreparedJobRequest;
using infernix::image::PreparedReference;
using infernix::image::RenderedPrompt;

using RendererSeam          = std::function<RenderedPrompt(const std::string&)>;
using ReferenceRendererSeam = std::function<RenderedPrompt(const std::string&,
                                                           const std::vector<std::uint64_t>&)>;
using EmbedsSeam            = std::function<std::vector<std::uint16_t>(const RenderedPrompt&)>;
using DimsSeam              = std::function<infernix::models::qwen_image::DiTDims()>;
using VisionSeam            = std::function<infernix::models::qwen_image::VisionLaneDims()>;
using TopologySeam          = std::function<infernix::models::qwen_image::VaeTopology()>;
using LedgerSeam            = std::function<infernix::models::qwen_image::ResidentLedger()>;
using ExecutorSeam          = std::function<FinishedPicture(const PreparedJob&)>;

// The whole of the family's device step, for the few cases that are about the PROGRESS HANDLE the service
// hands it: the yield's stream and the job's progress are the execute step's own arguments, so a case that
// reads or drives them replaces this seam and not the executor above.
using infernix::image::ExecuteFailure;
using infernix::image::FinishedJobFailure;
using infernix::image::PrepareRefusal;
using ExecuteSeam           = std::function<std::expected<FinishedPicture, FinishedJobFailure>(
    const PreparedJob&, void*, const std::shared_ptr<ImageJobProgress>&)>;

RendererSeam fixed_renderer() {
    return [](const std::string& prompt) {
        RenderedPrompt rendered;
        rendered.rendered   = prompt;
        rendered.ids        = std::vector<int>(8, 1);
        rendered.drop_rows  = 4;
        return rendered;
    };
}

EmbedsSeam fixed_provider() {
    return [](const RenderedPrompt&) { return std::vector<std::uint16_t>(4U, 0U); };
}

// The dimensions the need is built from: the shipped Qwen-Image recipe's numbers, without an artifact.
DimsSeam fixed_dims() {
    return [] {
        infernix::models::qwen_image::DiTDims dims;
        dims.layers       = 32;
        dims.heads        = 32;
        dims.head_dim     = 128;
        dims.hidden       = 4096;
        dims.intermediate = 12288;
        dims.image_in     = 64;
        dims.image_out    = 64;
        return dims;
    };
}

// The ViT lane's shape for the ledger's vision term -- the shipped vision_config, without an artifact.
VisionSeam fixed_vision() {
    return [] {
        infernix::models::qwen_image::VisionLaneDims v;
        v.hidden       = 1152;
        v.intermediate = 4304;
        v.head_dim     = 72;
        v.patch        = 16;
        v.temporal     = 2;
        v.merge        = 2;
        v.out_hidden   = 4096;
        return v;
    };
}

// The decoder geometry every service in this file is admitted on. The two providers above are hand-written
// shipped numbers, because this file's subject is what the serving layer DOES with a need -- but the
// decode's channels are the artifact's declaration and nothing else, so they are not written a second time
// here: they come from the committed copy of the checkpoint's own vae/config.json through the PRODUCTION
// reader, with the resident calibration stamped the way bind_image_vae stamps it
// (tests/models/qwen_image/vae_topology_fixture.h), which is the same object the family hands the ledger
// after reading the artifact's declaration. The VRAM-threshold cases below read the computed need directly, so
// a fake with its own channel numbers would quietly certify a route that is not the shipped one. Where the
// artifact's declaration is gated against the topology at all: tests/models/qwen_image/
// test_image_vae_topology.cpp.
//
// Every construction in this file passes it: the request's topology member is a reference with no default
// (the ledger cannot be asked to price a decode nobody read), and a service left without a provider refuses
// a job as unconfigured -- which is itself a case below, the one at the unconfigured service.
TopologySeam fixed_vae_topology() {
    return [] {
        static const infernix::models::qwen_image::VaeTopology topology =
            infernix::tests::qwen_image::qwen_image_2_1_topology();
        return topology;
    };
}

// The resident half of the same artifact's answer: the bytes the lane keeps on the device for the whole
// job, per bound object. It replaces the 3 GiB constant this admission used to price weights against, so
// it is read through the PRODUCTION derivations and not written a second time here: the block slot from
// qi::image_block_bytes(dims), the decoder from the committed topology's stamped calibration, the encoder
// operand table the binder binds from, the tower figure the artifact-backed suite makes the container
// answer for -- all of them through tests/models/qwen_image/vae_topology_fixture.h, which is what the
// family answers its ledger's resident half with, from the same geometry.
//
// Every construction in this file passes it, for the same reason the topology above is universal: the
// ledger prices a job from it and nothing compiled stands in for it. The two ways it can be missing are
// both pinned at the top of main() below -- no provider refuses the job as unconfigured (503), an answer
// with every field zero refuses it AT the admission with 500 image_need_unpriceable -- and the throwing
// shape, which is what production builds, is one of the seams of the case after those.
LedgerSeam fixed_resident_ledger() {
    return [] {
        static const infernix::models::qwen_image::ResidentLedger ledger = [] {
            const infernix::models::qwen_image::DiTDims dims = fixed_dims()();
            return infernix::tests::qwen_image::shipped_resident_ledger(
                dims, infernix::tests::qwen_image::qwen_image_2_1_topology());
        }();
        return ledger;
    };
}

// The edit route's host half: the ti2i render, counted the way the genuine renderer counts -- the
// text rows plus one run of tokens_per_image[0] <|image_pad|> rows. The admission sizes the joint
// sequence on THESE ids (the ledger subtracts the pad rows itself, image_device_need.h:231-246), so a
// fake that ignored the pads would hide a route that under-reserves the yield.
ReferenceRendererSeam fixed_reference_renderer() {
    return [](const std::string& prompt, const std::vector<std::uint64_t>& tokens_per_image) {
        RenderedPrompt rendered;
        rendered.rendered      = prompt;
        const std::size_t pads = tokens_per_image.empty() ? 0ULL : tokens_per_image[0];
        rendered.ids.assign(8ULL + pads, 7);
        rendered.drop_rows = 2U;
        return rendered;
    };
}

// The picture a fake device job finishes with: RGBA8 pixels and their size, one solid shade. The
// encode, the base64 and the file are the SERVICE's work after the interlude, so a fake stops here
// and what belongs on disk is this encoder's output for these pixels.
[[nodiscard]] FinishedPicture fake_picture(std::uint8_t shade) {
    FinishedPicture picture;
    picture.width  = 2U;
    picture.height = 2U;
    picture.rgba.assign(4U * 2U * 2U, shade);
    for (std::size_t i = 0; i < 4U; ++i) picture.rgba[4U * i + 3] = 255U;
    return picture;
}

[[nodiscard]] std::vector<std::uint8_t> expected_png(const FinishedPicture& picture) {
    return infernix::media::encode::encode_png_rgba8(picture.width, picture.height, picture.rgba);
}

// The device half, as the family's execute step speaks it: the job it was prepared for in, a finished
// picture out. The stream and the progress handle are the EXECUTE step's arguments, and the trampoline in
// fake_family records those two per call, so a case that wants them sets seams.execute, not seams.executor.
ExecutorSeam fixed_executor() {
    return [](const PreparedJob&) { return fake_picture(0x01U); };
}

// A draw that dies: the ordinary device failure, which the trampoline reports as ExecuteFailure::Draw and
// the service answers 500 image_generation_failed.
ExecutorSeam throwing_executor() {
    return [](const PreparedJob&) -> FinishedPicture {
        throw std::runtime_error("image job exploded");
    };
}

OpenAIImagesRequest sample_request() {
    OpenAIImagesRequest request;
    request.prompt = "a lighthouse at dusk";
    request.height = 64;
    request.width  = 64;
    request.steps  = 2;
    return request;
}

struct Attempt {
    bool threw   = false;
    int status   = 0;
    std::string code;
    std::string param;   // which field the refusal blames
    std::string message; // what it tells the caller to do about it
    RequestJson response;
};

Attempt attempt(const std::function<RequestJson()>& call) {
    Attempt outcome;
    try {
        outcome.response = call();
    } catch (const ApiException& exception) {
        outcome.threw  = true;
        outcome.status = exception.error().status;
        outcome.code   = exception.error().code;
        outcome.param    = exception.error().param;
        outcome.message  = exception.error().message;
    }
    return outcome;
}

std::shared_ptr<const StoredImageJob> only_record(ImageJobStore& store) {
    if (store.size() != 1U) { return nullptr; }
    for (const auto& id : {"img-1000-1"}) {
        if (auto record = store.get(id)) { return record; }
    }
    return nullptr;
}

// The one pairing this suite was written to avoid: the Dependencies of a service over the fake family, with
// the case's own runner, store and enhancer handle. Every construction in this file is this call -- the
// twelve providers the service used to take were spelled out one at a time in each case, and the family they
// added up to is the single object the service now receives. The service itself is neither copyable nor
// movable (a mutex, and the store it reads through a reference), so the pairing is built in the case's own
// declaration and the Dependencies reach the constructor as prvalues.
[[nodiscard]] ImageGenerationService::Dependencies
make_deps(std::unique_ptr<ImageInterludeRunner>&& runner, ImageJobStore& store,
          std::shared_ptr<PromptEnhancer> enhancer, bool strict_host_pin = false) {
    return ImageGenerationService::Dependencies{std::move(runner), store, fake_family::family(),
                                               std::move(enhancer), nullptr, strict_host_pin};
}

void expect_precheck(const char* label, int status, const std::string& code,
                     ImageGenerationService& service) {
    const auto outcome = attempt([&] { return service.generate(sample_request(), 1000); });
    check(outcome.threw && outcome.status == status && outcome.code == code,
          std::string(label) + " -> " + std::to_string(status) + " " + code);
}

} // namespace

namespace fake_family {

// The seams every case starts from: reset() installs these, and a case replaces the one its claim is about.
// They are the hand-written shipped numbers the twelve providers used to carry (the DiT, the ViT lane, the
// renders), the committed checkpoint's decoder geometry through the production reader, and the resident
// inventory derived from both -- and a device step that answers with a picture.
void set_defaults() {
    Seams& seams = state().seams;
    seams.renderer           = fixed_renderer();
    seams.reference_renderer = fixed_reference_renderer();
    seams.embeds             = fixed_provider();
    seams.dims               = fixed_dims();
    seams.vision             = fixed_vision();
    seams.vae_topology       = fixed_vae_topology();
    seams.resident_ledger    = fixed_resident_ledger();
    seams.executor           = fixed_executor();
    seams.prepare            = &default_prepare;
    seams.need               = &default_need;
    seams.execute            = &default_execute;
}

} // namespace fake_family

int main() {
    // base64 known vectors (RFC 4648 padding cases).
    const auto encode = [](std::vector<std::uint8_t> bytes) {
        return base64_encode_bytes(std::span<const std::uint8_t>(bytes));
    };
    check(encode({'M', 'a', 'n'}) == "TWFu", "base64 Man");
    check(encode({'M'}) == "TQ==", "base64 M");
    check(encode({'M', 'a'}) == "TWE=", "base64 Ma");
    check(encode({}) == "", "base64 empty");

    // Not configured: no runner, and a family that can do none of its three steps -> no stored job at all.
    // The steps are what is_configured() reads: a lane whose family cannot prepare a job, price one or draw
    // one can never complete a request, and /v1/models and /v1/capabilities gate on that answer, so a serve
    // in this state must answer 503 and store nothing.
    {
        ImageJobStore store(8, 1 << 20);
        fake_family::reset();
        fake_family::family().prepare = nullptr;
        fake_family::family().need    = nullptr;
        fake_family::family().execute = nullptr;
        ImageGenerationService service(make_deps(nullptr, store, {}));
        check(!service.is_configured(), "empty service is not configured");
        expect_precheck("not configured", 503, "image_generation_not_configured", service);
        check(store.size() == 0U, "not-configured stores nothing");
    }

    // Everything configured EXCEPT the decoder geometry: the same service that serves the case below, with
    // no topology provider. The ledger cannot price a decode nobody read and nothing compiled stands in for
    // the artifact's declaration, so the job is refused as unconfigured -- before the busy signal starts and
    // with nothing stored. That is the fail-closed half of the topology seam, and it is why every other
    // service in this file is built with fixed_vae_topology(). It is not CONFIGURED either: /v1/models and
    // /v1/capabilities gate on is_configured() (http_server.cpp:643), and a serve that can never complete
    // an image job must not advertise one.
    {
        ImageJobStore store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        fake_family::state().seams.vae_topology = nullptr;
        // The decoder geometry is the term both of those steps read -- prepare sizes the decode from it and
        // need reserves its bytes -- so a family that cannot read it does neither, which is exactly the
        // state the two providers being null used to put the service in.
        fake_family::family().prepare = nullptr;
        fake_family::family().need    = nullptr;
        ImageGenerationService without_decoder(make_deps(std::make_unique<FakeRunner>(), store, {}));
        check(!without_decoder.is_configured(),
              "a service with no decoder topology is not configured, so capabilities stay off");
        expect_precheck("no decoder topology", 503, "image_generation_not_configured", without_decoder);
        check(store.size() == 0U, "a job refused for its missing decoder topology stores nothing");
    }

    // The same two halves for the resident inventory the admission now prices a job's weights from, on the
    // precedent of the topology directly above and for the same reason: the ledger reserves the bytes the
    // artifact's operands occupy, and nothing compiled-in stands in for the binding's answer. A service
    // with no provider is not configured and refuses every job as unconfigured BEFORE the busy signal, so
    // /v1/models and /v1/capabilities gate it off too. The case below (an answer that is all zero) is the
    // half that is NOT a client's fault: an inventory nobody took reserves nothing for the weights that
    // then fill the card, so it is refused AT the admission with the 500 named for the field.
    {
        ImageJobStore store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        fake_family::state().seams.resident_ledger = nullptr;
        // The inventory is the term the price reads -- it reserves the bytes the binding leaves on the card
        // -- and the prepare is what carries those facts to it, so with no answer from the binding the
        // family can do neither step, which is the state the null provider used to put the service in.
        fake_family::family().prepare = nullptr;
        fake_family::family().need    = nullptr;
        ImageGenerationService service(make_deps(std::make_unique<FakeRunner>(), store, {}));
        check(!service.is_configured(),
              "a service with no resident inventory is not configured, so capabilities stay off");
        expect_precheck("no resident inventory", 503, "image_generation_not_configured", service);
        check(store.size() == 0U, "a job refused for its missing resident inventory stores nothing");
    }

    {
        ImageJobStore store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        fake_family::state().seams.resident_ledger = [] { return infernix::models::qwen_image::ResidentLedger{}; };
        ImageGenerationService service(make_deps(std::make_unique<FakeRunner>(), store, {}));
        check(service.is_configured(),
              "a service whose resident provider answers zero is configured: is_configured() is a query");
        expect_precheck("an all-zero resident inventory", 500, "image_need_unpriceable", service);
        check(store.size() == 0U, "a job refused for an empty resident inventory stores nothing");
    }

    // The same refusal for a family answer that is PRESENT AND THROWS, which is the shape production
    // actually builds: the family's own artifact readers re-open the shipped .infernix container on first
    // use and throw the artifact layer's own error when the component they read is missing or unreadable.
    // A seam that is merely empty is a shape init_family never leaves behind, so the case above alone left
    // the real route untested -- and outside the guard the throw escaped generate() entirely, where
    // handle_images catches ApiException only and httplib's exception handler answered 500 internal_error
    // carrying the artifact's text. So all four artifact-delegating seams of the family's prepare step are
    // pinned here: the refusal is the documented 503 image_generation_not_configured, the message is the
    // service's own, and nothing of what the artifact said reaches the client.
    {
        namespace qi = infernix::models::qwen_image;
        // The artifact layer's words, chosen so a leak is unmistakable if one ever appears in the message.
        const std::string artifact_prose = "artifact has no \"vae\" component: byte range 0 unreadable";
        enum class Seam { Decoder, DiT, Vision, ResidentLedger };
        struct ThrowingSeam {
            Seam      which;
            const char* label;
            bool      with_reference; // the vision lane is only read for an edit
        };
        const ThrowingSeam seams[] = {
            {Seam::Decoder, "the VAE decoder geometry", false},
            {Seam::DiT, "the DiT dimensions", false},
            {Seam::Vision, "the vision lane dimensions", true},
            {Seam::ResidentLedger, "the resident inventory", false},
        };
        const std::string reference = base64_encode_bytes(
            infernix::media::encode::encode_png_rgba8(
                64, 48, std::vector<std::uint8_t>(64U * 48U * 4, 90U)));
        for (const auto& seam : seams) {
            ImageJobStore store(8, 1 << 20);
            TopologySeam topology = fixed_vae_topology();
            DimsSeam     dims     = fixed_dims();
            VisionSeam   vision   = fixed_vision();
            LedgerSeam   ledger   = fixed_resident_ledger();
            switch (seam.which) {
                case Seam::Decoder:
                    topology = [&artifact_prose] -> qi::VaeTopology {
                        throw std::runtime_error(artifact_prose);
                    };
                    break;
                case Seam::DiT:
                    dims = [&artifact_prose] -> qi::DiTDims {
                        throw std::runtime_error(artifact_prose);
                    };
                    break;
                case Seam::Vision:
                    vision = [&artifact_prose] -> qi::VisionLaneDims {
                        throw std::runtime_error(artifact_prose);
                    };
                    break;
                case Seam::ResidentLedger:
                    ledger = [&artifact_prose] -> qi::ResidentLedger {
                        throw std::runtime_error(artifact_prose);
                    };
                    break;
            }
            fake_family::reset();
            fake_family::state().seams.dims = std::move(dims);
            fake_family::state().seams.vision = std::move(vision);
            fake_family::state().seams.vae_topology = std::move(topology);
            fake_family::state().seams.resident_ledger = std::move(ledger);
            ImageGenerationService service(make_deps(std::make_unique<FakeRunner>(), store, nullptr));
            // A provider that throws is still a provider: is_configured() is a QUERY, so it must not call
            // one -- and this line is the guard against that, since is_configured() is noexcept and a call
            // into these providers would take the whole suite down instead of failing a check.
            check(service.is_configured(), std::string("a service whose ") + seam.label +
                                               + " provider throws is still configured for everything else");
            OpenAIImagesRequest request = sample_request();
            if (seam.with_reference) { request.images = {reference}; }
            const auto outcome = attempt([&] { return service.generate(request, 1000); });
            check(outcome.threw && outcome.status == 503 &&
                      outcome.code == "image_generation_not_configured",
                  std::string("a throwing ") + seam.label + " provider -> 503 "
                      "image_generation_not_configured");
            check(!outcome.message.empty() &&
                      outcome.message.find(artifact_prose) == std::string::npos,
                  std::string("the refusal is the service's own words, never the artifact's: ") +
                      seam.label);
            check(store.size() == 0U, std::string("a job refused by its ") + seam.label +
                                          + " provider stores nothing");
        }
    }

    {
        ImageJobStore store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::make_unique<FakeRunner>(), store, {}));
        check(service.is_configured(), "full service is configured");
        const auto response = service.generate(sample_request(), 1000);
        check(response["created"] == 1000, "success stamps created");
        const std::string delivered = response["data"][0]["b64_json"].get<std::string>();
        check(response["data"].size() == 1U &&
                  delivered == base64_encode_bytes(expected_png(fake_picture(0x01U))),
              "success returns the base64 of the PNG the service encoded after the interlude");
        const auto record = only_record(store);
        check(record != nullptr && record->state == ImageJobState::Succeeded &&
                  record->id == "img-1000-1" && record->response.contains("data"),
              "success stores one Succeeded job with its response");
        check(service.next_job_id(1001) == "img-1001-2", "job ids increment per process");
        // The seed is decided at submit time and recorded, so the job record says which pixels it
        // drew: an explicit seed verbatim, an omitted one the engine drew (and only the engine knows).
        check(record != nullptr && record->request.contains("seed") &&
                  record->request.at("seed").is_number_unsigned(),
              "a request with no seed still records the seed the engine drew");
    }
    {
        // The seed is decided at submit time, so the record says which pixels this job drew: an
        // explicit seed verbatim, an omitted one the engine draw that nobody can recover after.
        ImageJobStore store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::make_unique<FakeRunner>(), store, {}));
        OpenAIImagesRequest pinned = sample_request();
        pinned.seed = 123456789ULL;
        check(!attempt([&] { return service.generate(pinned, 1000); }).threw,
              "a request with a pinned seed is served");
        const auto record = only_record(store);
        check(record && record->request.at("seed") == 123456789ULL,
              "an explicit seed reaches the record unchanged");
    }


    {
        auto runner = std::make_unique<FakeRunner>();
        runner->supports = false;
        ImageJobStore store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::move(runner), store, {}));
        expect_precheck("interlude unsupported", 503, "image_interlude_unsupported", service);
        check(store.size() == 0U, "unsupported stores nothing");
    }

    {
        auto runner = std::make_unique<FakeRunner>();
        runner->available = false;
        ImageJobStore store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::move(runner), store, {}));
        expect_precheck("engine unavailable", 503, "engine_unavailable", service);
        check(store.size() == 0U, "unavailable stores nothing");
    }

    // The job itself fails while the interlude restores cleanly.
    {
        ImageJobStore store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.executor = throwing_executor();
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::make_unique<FakeRunner>(), store, {}));
        const auto outcome = attempt([&] { return service.generate(sample_request(), 1000); });
        check(outcome.threw && outcome.status == 500 && outcome.code == "image_generation_failed",
              "job failure -> 500 image_generation_failed");
        const auto record = only_record(store);
        check(record != nullptr && record->state == ImageJobState::Failed &&
                  record->error["message"].get<std::string>().find("exploded") !=
                      std::string::npos,
              "job failure stores Failed with the job error");
    }

    // The taxonomy of a job that died AFTER it started. The chat tool forwards this code and message to
    // the model as the tool's error result, so "the draw failed" and "a kernel refused this geometry"
    // must not share a code: retrying the second reproduces it.
        {
        // Each family throws its own type, exactly as the device code does: an Op rejects a shape with
        // std::invalid_argument (image_device_util.h makes every CUDA failure a runtime_error).
        ExecutorSeam rejected_by_an_op = [] (const PreparedJob& job) -> FinishedPicture {

            throw std::invalid_argument("attn_dit_joint: S must be 1..20480");
        
        };
        ExecutorSeam artifact_unbound = [] (const PreparedJob& job) -> FinishedPicture {

            throw infernix::artifact::ArtifactError("text/embed_tokens is not bound");
        
        };
        ImageJobStore store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.executor = rejected_by_an_op;
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService refused_by_an_op(make_deps(std::make_unique<FakeRunner>(), store, {}));
        const auto op_outcome =
            attempt([&] { return refused_by_an_op.generate(sample_request(), 1000); });
        check(op_outcome.threw && op_outcome.status == 500 &&
                  op_outcome.code == "image_request_unservable",
              "an Op refusing the job geometry -> 500 image_request_unservable, not a draw failure");

        ImageJobStore artifact_store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.executor = artifact_unbound;
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService artifact_failed(make_deps(std::make_unique<FakeRunner>(), artifact_store, {}));
        const auto artifact_outcome =
            attempt([&] { return artifact_failed.generate(sample_request(), 1000); });
        check(artifact_outcome.threw && artifact_outcome.status == 500 &&
                  artifact_outcome.code == "image_artifact_failed",
              "an artifact bind failure -> 500 image_artifact_failed");
    }

    // A second concurrent request is told the interlude is already in flight (429).
    {
        ImageJobStore store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::make_unique<FakeRunner>(FakeRunner::Mode::InFlight), store, {}));
        const auto outcome = attempt([&] { return service.generate(sample_request(), 1000); });
        check(outcome.threw && outcome.status == 429 && outcome.code == "image_interlude_in_flight",
              "in flight -> 429 image_interlude_in_flight");
        const auto record = only_record(store);
        check(record != nullptr && record->state == ImageJobState::Failed,
              "in-flight request stores Failed");
    }

    // Drain-deadline miss: the job never ran, the LLM kept serving.
    {
        ImageJobStore store(8, 1 << 20);
    // The admission refuses before the interlude: a probe that answers "no" must never reach run(), so
    // the LLM's submit door stays open for everyone else.
    {
        ImageJobStore store(8, 8ULL << 20);
        auto          runner = std::make_unique<FakeRunner>();
        FakeRunner*   eyes   = runner.get();
        eyes->probe_answer   = FakeRunner::Fit{.fits = false, .freed_bytes_expected = 1ULL << 30};
        fake_family::reset();
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::move(runner), store, {}));
        const auto refusal = attempt([&] { return service.generate(sample_request(), 1700); });
        check(refusal.threw && refusal.status == 503 &&
                  refusal.code == "image_vram_insufficient",
              "a yield that cannot cover the need refuses the request");
        check(eyes->probes == 1 && eyes->runs == 0, "the refusal happens before anything is yielded");
    }

    // The blind no, measured on the deployed engine on 2026-11-05: 18 refusals of 768x768 in one instance,
    // every one 1-32 ms, every one while the chat held the residency lease, and the same canvas drawn in
    // 44 s once the chat was quiet. The probe had compared a KV-only promise against the gate because the
    // plan keeps the frame pool whole while a lease is out -- and the quiesce that takes the ring back was
    // never reached, because the refusal is what prevented it.
    {
        ImageJobStore store(8, 8ULL << 20);
        auto          runner = std::make_unique<FakeRunner>();
        FakeRunner*   eyes   = runner.get();
        eyes->probe_answer   = FakeRunner::Fit{.fits = false,
                                               .expert_pool_frozen_by_lease = true,
                                               .freed_bytes_expected = 1ULL << 30};
        fake_family::reset();
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::move(runner), store, {}));
        const auto outcome = attempt([&] { return service.generate(sample_request(), 1750); });
        check(!outcome.threw, "a no from a frame pool the chat is holding admits the job");
        check(eyes->probes == 1 && eyes->runs == 1,
              "a blind no is not traded for canvas: one probe, then the interlude decides");
    }

    // The same blind no still ends in the honest refusal when the yield cannot pay even the floor: letting
    // the job in moved the decision, not the risk -- and the stop is still before the first allocation.
    {
        ImageJobStore store(8, 8ULL << 20);
        auto          runner = std::make_unique<FakeRunner>();
        FakeRunner*   eyes   = runner.get();
        eyes->probe_answer   = FakeRunner::Fit{.fits = false,
                                               .expert_pool_frozen_by_lease = true,
                                               .freed_bytes_expected = 1ULL << 30};
        eyes->freed          = 1ULL << 20;
        bool executor_ran    = false;
        ExecutorSeam watch = [&executor_ran] (const PreparedJob& job) {

                executor_ran = true;
                return fake_picture(0x01U);
            
        };
        fake_family::reset();
        fake_family::state().seams.executor = watch;
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::move(runner), store, {}));
        const auto refusal = attempt([&] { return service.generate(sample_request(), 1760); });
        // The keep-path denial the brief requires: a lease that kept the expert pool, admitted on the blind
        // no, is refused on the bytes its own yield DELIVERED (the fake hands 1 MiB, the never-overfree
        // yield of a frozen pool) with the documented 503 image_vram_insufficient -- on the request
        // path, in the service, never by the facade's probe_fit / yield_for_image themselves.
        check(refusal.threw && refusal.status == 503 && refusal.code == "image_vram_insufficient",
              "a blind no whose yield cannot pay the floor is refused with a documented 503");
        check(eyes->runs == 1 && !executor_ran, "on the delivered bytes, before the first allocation");
        check(refusal.message.find("1 MiB already free") != std::string::npos ||
                  refusal.message.find("MiB already free") != std::string::npos,
              "the refusal names the bytes the yield delivered");
    }

    // A card that could not be handed over is contention, not a malfunction: the same request retried is
    // the fix, and a 500 tells the model to change something that was never the problem.
    {
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::make_unique<FakeRunner>(FakeRunner::Mode::Busy), store, {}));
        const auto outcome = attempt([&] { return service.generate(sample_request(), 1770); });
        check(outcome.threw && outcome.status == 429 && outcome.code == "image_interlude_busy",
              "no yieldable frontier -> 429 image_interlude_busy, never 500");
    }

    // What the 503 may tell the client to do, decided by the arithmetic and not by a habit: a canvas whose
    // need genuinely falls may be traded, and one whose need does not must not be walked into the same
    // refusal a step at a time.
    {
        ImageJobStore store(8, 8ULL << 20);
        auto          runner = std::make_unique<FakeRunner>();
        FakeRunner*   eyes   = runner.get();
        eyes->probe_answer   = FakeRunner::Fit{.fits = false, .freed_bytes_expected = 1ULL << 30};
        fake_family::reset();
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::move(runner), store, {}));
        OpenAIImagesRequest big    = sample_request();
        big.width    = 1024;
        big.height   = 1024;
        const auto refusal = attempt([&] { return service.generate(big, 1780); });
        check(refusal.threw && refusal.code == "image_vram_insufficient",
              "a big canvas that never fits is refused");
        check(refusal.message.find("a smaller canvas lowers this need") != std::string::npos,
              "when the need does fall with the canvas, the refusal says so");
        check(eyes->probes > 1, "and the walk really walked its canvas down");
    }
    {
        ImageJobStore store(8, 8ULL << 20);
        auto          runner = std::make_unique<FakeRunner>();
        FakeRunner*   eyes   = runner.get();
        eyes->probe_answer   = FakeRunner::Fit{.fits = false, .freed_bytes_expected = 1ULL << 30};
        fake_family::reset();
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::move(runner), store, {}));
        OpenAIImagesRequest tiny  = sample_request();
        tiny.width   = 256;
        tiny.height  = 256;
        const auto refusal = attempt([&] { return service.generate(tiny, 1790); });
        check(refusal.threw && refusal.code == "image_vram_insufficient",
              "a floor canvas that does not fit is refused");
        check(refusal.message.find("will not help") != std::string::npos,
              "and the refusal stops advising a shrink that cannot lower the need");
        check(eyes->probes == 1, "with nothing to trade, the walk asks the probe once");
    }

    // What the yield actually unmapped is what the job trusts: a grant short of the computed need
    // stops the job before its first allocation, with the model healthy and the code intact.
    {
        ImageJobStore store(8, 8ULL << 20);
        auto          runner = std::make_unique<FakeRunner>();
        FakeRunner*   eyes   = runner.get();
        eyes->freed          = 1ULL << 30;
        eyes->probe_answer   = FakeRunner::Fit{.fits = true, .freed_bytes_expected = 24ULL << 30,
                                               .device_free_bytes = 0};
        bool executor_ran    = false;
        ExecutorSeam watch = [&executor_ran] (const PreparedJob& job) {

                executor_ran = true;
                return fake_picture(0x01U);
            
        };
        fake_family::reset();
        fake_family::state().seams.executor = watch;
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::move(runner), store, {}));
        const auto refusal = attempt([&] { return service.generate(sample_request(), 1800); });
        check(refusal.threw && refusal.code == "image_vram_insufficient",
              "a short grant is reported as the same refusal, not as a failed draw");
        check(eyes->runs == 1 && !executor_ran, "the job stops before its first allocation");
        check(eyes->run_margin == 512ULL * 1024ULL * 1024ULL, "the yield is asked for a real margin");
    }

    {
        // The loan the family priced has to REACH the seam, not stop in the record. A run that asks for
        // none keeps the job's DiT block cache in pageable RAM, which on the deployed card is the
        // difference between a 40 s and a 200 s denoise loop: the block uploads cannot overlap the block's
        // own compute when their source is pageable, so every weight byte travels the card twice.
        auto        runner = std::make_unique<FakeRunner>();
        FakeRunner* seen   = runner.get();
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        fake_family::state().seams.prepare = [](const PreparedJobRequest& ask) {
            std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> job =
                fake_family::default_prepare(ask);
            if (job) { job->host_pin_bytes = 3ULL << 20; }
            return job;
        };
        ImageGenerationService service(make_deps(std::move(runner), store, {}));
        service.generate(sample_request(), 1810);
        check(seen->runs == 1, "the interlude ran for the host pin case");
        check(seen->run_host_pin_bytes == 3ULL << 20,
              "the host pin bytes the family priced are the bytes the interlude is asked to borrow");
    }
    {
        // Strict mode, off (the default): a job whose cache would land pageable is STILL served. The loan
        // is an optimisation the interlude requests and measures; refusing a picture the card can paint is
        // a product decision the operator opts into, never a side effect of a busy chat.
        auto        runner = std::make_unique<FakeRunner>();
        FakeRunner* seen   = runner.get();
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        seen->probe_answer = ImageInterludeRunner::Fit{.fits = true,
                                                       .freed_bytes_expected = 24ULL << 30,
                                                       .device_free_bytes    = 4ULL << 30,
                                                       .host_pin_room_bytes  = 0};
        fake_family::state().seams.prepare = [](const PreparedJobRequest& ask) {
            std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> job =
                fake_family::default_prepare(ask);
            if (job) { job->host_pin_bytes = 3ULL << 20; }
            return job;
        };
        ImageGenerationService service(make_deps(std::move(runner), store, {}, /*strict_host_pin=*/false));
        service.generate(sample_request(), 1811);
        check(seen->runs == 1, "with the gate off, a job that would read pageable RAM is served");
    }
    {
        // Strict mode, on: the same job is refused BEFORE the submit door closes, on the probe's own number.
        // A refusal that quiesced the chat first would pay the drain for a job it never served.
        auto        runner = std::make_unique<FakeRunner>();
        FakeRunner* seen   = runner.get();
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        seen->probe_answer = ImageInterludeRunner::Fit{.fits = true,
                                                       .freed_bytes_expected = 24ULL << 30,
                                                       .device_free_bytes    = 4ULL << 30,
                                                       .host_pin_room_bytes  = 1ULL << 20};
        fake_family::state().seams.prepare = [](const PreparedJobRequest& ask) {
            std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> job =
                fake_family::default_prepare(ask);
            if (job) { job->host_pin_bytes = 3ULL << 20; }
            return job;
        };
        ImageGenerationService service(make_deps(std::move(runner), store, {}, /*strict_host_pin=*/true));
        const auto refusal = attempt([&] { return service.generate(sample_request(), 1812); });
        check(refusal.threw && refusal.status == 503 && refusal.code == "image_host_pin_insufficient",
              "strict mode refuses a job whose block cache cannot be pinned");
        check(refusal.message.find("3 MiB") != std::string::npos &&
                  refusal.message.find("1 MiB") != std::string::npos,
              "and names the need and the room it compared");
        check(seen->runs == 0, "the refusal happens on the probe, before the LLM is quiesced");
        check(store.size() == 0, "and it is an admission refusal: no job record is born dying");
    }
    {
        // Strict mode, on, with room to spare: the gate is a comparison, not a ban.
        auto        runner = std::make_unique<FakeRunner>();
        FakeRunner* seen   = runner.get();
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        seen->probe_answer = ImageInterludeRunner::Fit{.fits = true,
                                                       .freed_bytes_expected = 24ULL << 30,
                                                       .device_free_bytes    = 4ULL << 30,
                                                       .host_pin_room_bytes  = 8ULL << 20};
        fake_family::state().seams.prepare = [](const PreparedJobRequest& ask) {
            std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> job =
                fake_family::default_prepare(ask);
            if (job) { job->host_pin_bytes = 3ULL << 20; }
            return job;
        };
        ImageGenerationService service(make_deps(std::move(runner), store, {}, /*strict_host_pin=*/true));
        service.generate(sample_request(), 1813);
        check(seen->runs == 1, "strict mode serves the job the card can pay for");
    }
    {
        // Strict mode, on, on a chat-crowded card: nothing is free RIGHT NOW (the tier took the page-lock
        // budget at startup), but the tier can lend 4 GiB above its floor, and the interlude asks it to.
        // The gate prices the loan, so this job -- the healthy 70 s picture on the owner's machine -- is
        // served. A gate on the free number alone refuses it, which is the strict mode the lane cannot ship.
        auto        runner = std::make_unique<FakeRunner>();
        FakeRunner* seen   = runner.get();
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        seen->probe_answer = ImageInterludeRunner::Fit{.fits = true,
                                                       .freed_bytes_expected = 24ULL << 30,
                                                       .device_free_bytes    = 4ULL << 30,
                                                       .host_pin_room_bytes     = 1ULL << 20,
                                                       .host_pin_lendable_bytes = 4ULL << 30};
        fake_family::state().seams.prepare = [](const PreparedJobRequest& ask) {
            std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> job =
                fake_family::default_prepare(ask);
            if (job) { job->host_pin_bytes = 3ULL << 20; }
            return job;
        };
        ImageGenerationService service(make_deps(std::move(runner), store, {}, /*strict_host_pin=*/true));
        const auto served = attempt([&] { return service.generate(sample_request(), 1814); });
        check(!served.threw, "strict mode serves a job the tier can lend its way to");
        check(seen->runs == 1 && store.size() == 1, "and the job runs, so the loan is priced, not just logged");
    }
    {
        // Strict mode, on, with neither free room nor a lendable tier: this is the refusal the mode exists
        // for -- a cache that would read pageable for the whole draw. The message names the sum it compared,
        // so the operator sees room and loan, not one number that looks like a bug.
        auto        runner = std::make_unique<FakeRunner>();
        FakeRunner* seen   = runner.get();
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        seen->probe_answer = ImageInterludeRunner::Fit{.fits = true,
                                                       .freed_bytes_expected = 24ULL << 30,
                                                       .device_free_bytes    = 4ULL << 30,
                                                       .host_pin_room_bytes     = 1ULL << 20,
                                                       .host_pin_lendable_bytes = 1ULL << 20};
        fake_family::state().seams.prepare = [](const PreparedJobRequest& ask) {
            std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> job =
                fake_family::default_prepare(ask);
            if (job) { job->host_pin_bytes = 3ULL << 20; }
            return job;
        };
        ImageGenerationService service(make_deps(std::move(runner), store, {}, /*strict_host_pin=*/true));
        const auto refusal = attempt([&] { return service.generate(sample_request(), 1815); });
        check(refusal.threw && refusal.status == 503 && refusal.code == "image_host_pin_insufficient",
              "strict mode refuses a job the free room and the loan together cannot pay for");
        check(refusal.message.find("3 MiB") != std::string::npos &&
                  refusal.message.find("2 MiB") != std::string::npos,
              "and names the need and the sum of room plus loan it compared");
        check(seen->runs == 0 && store.size() == 0, "the refusal stays an admission refusal");
    }
    {
        // The price is a SUM, not a max: neither number alone covers the cache, together they do. The two
        // rows above pass by accident under a max() gate (4 GiB >= 3 MiB, max(1,1) = 1 < 3); this one cannot.
        auto        runner = std::make_unique<FakeRunner>();
        FakeRunner* seen   = runner.get();
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        seen->probe_answer = ImageInterludeRunner::Fit{.fits = true,
                                                       .freed_bytes_expected = 24ULL << 30,
                                                       .device_free_bytes    = 4ULL << 30,
                                                       .host_pin_room_bytes     = 2ULL << 20,
                                                       .host_pin_lendable_bytes = 2ULL << 20};
        fake_family::state().seams.prepare = [](const PreparedJobRequest& ask) {
            std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> job =
                fake_family::default_prepare(ask);
            if (job) { job->host_pin_bytes = 3ULL << 20; }
            return job;
        };
        ImageGenerationService service(make_deps(std::move(runner), store, {}, /*strict_host_pin=*/true));
        const auto served = attempt([&] { return service.generate(sample_request(), 1816); });
        check(!served.threw && seen->runs == 1, "strict mode ADDS the free room and the loan: neither alone pays the cache");
    }
    {
        // The measured blackout shape (651 MiB free, a 6658 MiB cache) with a tier that holds BOTH a big
        // pageable record set and 8 GiB of pinned chunks above its floor. `shrink` bills its byte budget on
        // the pageable records FIRST, so an ask of the shortfall alone (6007 MiB) is spent entirely on
        // records and buys no page-locked room; the lane asks for the shortfall PLUS the tier's pageable
        // share (device_lease.cpp's lend_host_pin), which pays the records off the top and lands the whole
        // 6007 MiB on pinned chunks. The gate prices the loan the way the lane asks for it, so this draw is
        // served page-locked instead of refused: the 18:58:35 refusals (1536x1536, 189 MiB of records, 189
        // MiB short of the ask) are this shape, and the machine paints them.
        auto        runner = std::make_unique<FakeRunner>();
        FakeRunner* seen   = runner.get();
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        seen->probe_answer = ImageInterludeRunner::Fit{.fits = true,
                                                       .freed_bytes_expected  = 24ULL << 30,
                                                       .device_free_bytes     = 4ULL << 30,
                                                       .host_pin_room_bytes     = 651ULL << 20,
                                                       .host_pin_lendable_bytes = 8ULL << 30,
                                                       .host_pin_unpinned_bytes = 8ULL << 30};
        fake_family::state().seams.prepare = [](const PreparedJobRequest& ask) {
            std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> job =
                fake_family::default_prepare(ask);
            if (job) { job->host_pin_bytes = 6658ULL << 20; }
            return job;
        };
        seen->host_pin_granted = 6658ULL << 20;   // the tier's real answer: the whole cache, page-locked
        ImageGenerationService service(make_deps(std::move(runner), store, {}, /*strict_host_pin=*/true));
        const auto served = attempt([&] { return service.generate(sample_request(), 1817); });
        check(!served.threw && seen->runs == 1,
              "a big pageable set does not refuse the draw once the lane pays for the records on top");
    }
    {
        // The half of that shape the lane cannot pay for: the tier's whole shrinkable is PAGEABLE records, so
        // no ask of any size reaches a pinned chunk and the loan can only ever be the free room. The gate
        // prices what the loan can actually pay -- an estimate on the tier's raw lendable admits exactly the
        // 200 s pageable draw strict mode exists to make visible.
        auto        runner = std::make_unique<FakeRunner>();
        FakeRunner* seen   = runner.get();
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        seen->probe_answer = ImageInterludeRunner::Fit{.fits = true,
                                                       .freed_bytes_expected  = 24ULL << 30,
                                                       .device_free_bytes     = 4ULL << 30,
                                                       .host_pin_room_bytes     = 651ULL << 20,
                                                       .host_pin_lendable_bytes = 0ULL,
                                                       .host_pin_unpinned_bytes = 8ULL << 30};
        fake_family::state().seams.prepare = [](const PreparedJobRequest& ask) {
            std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> job =
                fake_family::default_prepare(ask);
            if (job) { job->host_pin_bytes = 6658ULL << 20; }
            return job;
        };
        ImageGenerationService service(make_deps(std::move(runner), store, {}, /*strict_host_pin=*/true));
        const auto refusal = attempt([&] { return service.generate(sample_request(), 1818); });
        check(refusal.threw && refusal.status == 503 && refusal.code == "image_host_pin_insufficient",
              "a tier with no pinned chunk above its floor cannot lend, and the gate knows it");
        check(refusal.message.find("6658 MiB") != std::string::npos,
              "the refusal names the cache the loan cannot pay for");
        check(refusal.message.find("can page-lock 651 MiB") != std::string::npos,
              "the refusal says the loan reaches no pinned chunk, so only the free room counts");
        check(refusal.message.find("of which 0 MiB reaches the pinned chunks") != std::string::npos,
              "the refusal does not promise chunks the tier cannot retire above its floor");
        check(refusal.message.find("8192 MiB of pageable records are billed by its shrink first") !=
                  std::string::npos,
              "the refusal names the pageable set the lane pays for on top of its shortfall");
        check(seen->runs == 0 && store.size() == 0, "refused on the probe, with nothing stored");
    }
    {
        // A release in flight: the tier is handing page-locked memory back to the driver, so it cannot lend
        // right now (its shrink refuses, and the loan's own poll throws). Strict mode says so AT ADMISSION,
        // on the probe's cached reading -- not after the chat was quiesced for a loan that cannot land.
        auto        runner = std::make_unique<FakeRunner>();
        FakeRunner* seen   = runner.get();
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        seen->probe_answer = ImageInterludeRunner::Fit{.fits = true,
                                                       .freed_bytes_expected    = 24ULL << 30,
                                                       .device_free_bytes       = 4ULL << 30,
                                                       .host_pin_room_bytes       = 651ULL << 20,
                                                       .host_pin_lendable_bytes   = 8ULL << 30,
                                                       .host_pin_release_in_flight = true};
        fake_family::state().seams.prepare = [](const PreparedJobRequest& ask) {
            std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> job =
                fake_family::default_prepare(ask);
            if (job) { job->host_pin_bytes = 6658ULL << 20; }
            return job;
        };
        ImageGenerationService service(make_deps(std::move(runner), store, {}, /*strict_host_pin=*/true));
        const auto refusal = attempt([&] { return service.generate(sample_request(), 1818); });
        check(refusal.threw && refusal.status == 503 && refusal.code == "image_host_pin_insufficient",
              "a job that NEEDS the tier, meeting a release in flight, is refused at admission");
        check(refusal.message.find("release") != std::string::npos,
              "and the refusal says why: the loan is not available while the release runs");
        // While the tier cannot lend, the machine's honest cover is the room it already has: 651 MiB for a
        // 6658 MiB cache. The price the gate did not refuse on must never stand in the message as the
        // coverable total, because that prints "needs 6658 MiB ... can page-lock 6658 MiB" and reads as the
        // machine offering exactly what the job needed.
        check(refusal.message.find("needs 6658 MiB") != std::string::npos,
              "the refusal names the cache the job needs");
        check(refusal.message.find("can page-lock 651 MiB") != std::string::npos,
              "the coverable total it prints is the free room, the only half a blocked tier leaves");
        check(refusal.message.find("can page-lock 6658 MiB") == std::string::npos,
              "a refusal never prints the coverable total equal to the need");
        check(seen->runs == 0 && store.size() == 0, "the chat is never quiesced for it");
    }
    {
        // The other half of that rule, and the one the blackout log depends on: a release during ordinary
        // chat pressure (a RAM shrink's record decommits land on the tier's same release list) must NOT turn
        // strict mode into a 503 machine for a job the machine can serve from its own free room. A gate that
        // tests the flag on its own passes the row above and fails this one.
        auto        runner = std::make_unique<FakeRunner>();
        FakeRunner* seen   = runner.get();
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        seen->probe_answer = ImageInterludeRunner::Fit{.fits = true,
                                                       .freed_bytes_expected    = 24ULL << 30,
                                                       .device_free_bytes       = 4ULL << 30,
                                                       .host_pin_room_bytes       = 8ULL << 30,
                                                       .host_pin_lendable_bytes   = 8ULL << 30,
                                                       .host_pin_release_in_flight = true};
        fake_family::state().seams.prepare = [](const PreparedJobRequest& ask) {
            std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> job =
                fake_family::default_prepare(ask);
            if (job) { job->host_pin_bytes = 6658ULL << 20; }
            return job;
        };
        ImageGenerationService service(make_deps(std::move(runner), store, {}, /*strict_host_pin=*/true));
        const auto served = attempt([&] { return service.generate(sample_request(), 1819); });
        check(!served.threw && seen->runs == 1,
              "a release in flight does not refuse a job the machine's own room pays for: no loan, no refusal");
    }
    {
        // The loan's doors shut (the tier is mid-round, mid-stream, mid-load, or there is no RAM monitor):
        // the tier cannot lend RIGHT NOW, so a job that needs the loan is refused at admission -- and the
        // refusal NAMES the doors. The Program publishes the tier's real shrinkable through such a moment
        // rather than a zero, because the publish is event-gated: a zero would refuse healthy pictures for
        // the rest of a quiet chat, which is the original symptom wearing a new uniform.
        auto        runner = std::make_unique<FakeRunner>();
        FakeRunner* seen   = runner.get();
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        seen->probe_answer = ImageInterludeRunner::Fit{.fits = true,
                                                       .freed_bytes_expected  = 24ULL << 30,
                                                       .device_free_bytes     = 4ULL << 30,
                                                       .host_pin_room_bytes     = 651ULL << 20,
                                                       .host_pin_lendable_bytes = 8ULL << 30,
                                                       .host_pin_doors_shut     = true};
        fake_family::state().seams.prepare = [](const PreparedJobRequest& ask) {
            std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> job =
                fake_family::default_prepare(ask);
            if (job) { job->host_pin_bytes = 6658ULL << 20; }
            return job;
        };
        ImageGenerationService service(make_deps(std::move(runner), store, {}, /*strict_host_pin=*/true));
        const auto refusal = attempt([&] { return service.generate(sample_request(), 1820); });
        check(refusal.threw && refusal.status == 503 && refusal.code == "image_host_pin_insufficient",
              "shut doors refuse a job that needs the loan, with a full 8 GiB lendable on the books");
        check(refusal.message.find("busy") != std::string::npos &&
                  refusal.message.find("8192 MiB") != std::string::npos,
              "and it names the doors and the lendable it did not use, so the log is diagnosable");
        check(seen->runs == 0 && store.size() == 0, "refused on the probe, with nothing stored");
    }
    {
        // The same shut doors, on a job the machine can page-lock from its own free room: no loan needed, so
        // the doors are nobody's business. This is the row a gate that refuses on the flag unconditionally
        // (or that zeroed the estimate during a stream) cannot pass.
        auto        runner = std::make_unique<FakeRunner>();
        FakeRunner* seen   = runner.get();
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        seen->probe_answer = ImageInterludeRunner::Fit{.fits = true,
                                                       .freed_bytes_expected  = 24ULL << 30,
                                                       .device_free_bytes     = 4ULL << 30,
                                                       .host_pin_room_bytes     = 8ULL << 30,
                                                       .host_pin_lendable_bytes = 8ULL << 30,
                                                       .host_pin_doors_shut     = true};
        fake_family::state().seams.prepare = [](const PreparedJobRequest& ask) {
            std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> job =
                fake_family::default_prepare(ask);
            if (job) { job->host_pin_bytes = 6658ULL << 20; }
            return job;
        };
        ImageGenerationService service(make_deps(std::move(runner), store, {}, /*strict_host_pin=*/true));
        const auto served = attempt([&] { return service.generate(sample_request(), 1821); });
        check(!served.threw && seen->runs == 1, "shut doors do not refuse a job the machine's own room pays for");
    }
    {
        // The lease, not the snapshot, is the authority on the loan. The pre-flight gate prices the job on
        // a PUBLISHED estimate (the Program's last shrinkable walk), and the blackout of 2026-12-28 measured
        // what that is worth when the chat reloads its experts in between: the gate agreed to a loan, the
        // tier gave back 0 MiB, and the picture drew with 4065 MiB of its block cache in pageable memory
        // (objects 154/288, INCOMPLETE) while the strict lane's whole promise was that it never does that.
        // So the grant the interlude hands the job is checked, in strict mode, BEFORE the device step.
        // The numbers below are that 14:24:34 pass: need 6658 MiB, grant 2523 MiB.
        auto        runner = std::make_unique<FakeRunner>();
        FakeRunner* seen   = runner.get();
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        seen->probe_answer = ImageInterludeRunner::Fit{.fits = true,
                                                       .freed_bytes_expected    = 24ULL << 30,
                                                       .device_free_bytes       = 4ULL << 30,
                                                       .host_pin_room_bytes     = 8ULL << 30,
                                                       .host_pin_lendable_bytes = 8ULL << 30};
        seen->host_pin_granted = 2523ULL << 20; // the tier's real answer: 2523 MiB for a 6658 MiB cache
        fake_family::state().seams.prepare = [](const PreparedJobRequest& ask) {
            std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> job =
                fake_family::default_prepare(ask);
            if (job) { job->host_pin_bytes = 6658ULL << 20; }
            return job;
        };
        ImageGenerationService service(make_deps(std::move(runner), store, {}, /*strict_host_pin=*/true));
        const auto refusal = attempt([&] { return service.generate(sample_request(), 1822); });
        check(refusal.threw && refusal.status == 503 && refusal.code == "image_host_pin_insufficient",
              "a grant below the priced cache is refused by the strict lane, from inside the interlude");
        check(refusal.message.find("granted 2523 MiB") != std::string::npos &&
                  refusal.message.find("6658 MiB") != std::string::npos,
              "and the refusal names the grant and the price, so the log says what the tier could not pay");
        check(seen->runs == 1 && fake_family::state().record.executed == 0,
              "the interlude ran and the device step never did: no partial job reaches the card");
        // The refusal is a TERMINAL state, not a throw into a record left Running: the store's pruning
        // only handles terminal records, so a record that never reaches one eats a bounded slot forever.
        const auto refused_record = store.get("img-1822-1");
        check(refused_record != nullptr && refused_record->state == ImageJobState::Failed,
              "the grant refusal stores Failed, so the record is prunable and the slot comes back");
    }
    {
        // The same job on a tier that pays: the grant covers the price, so the strict lane draws. This is
        // the row a check that refuses on the grant unconditionally (or reads the probe as the authority)
        // cannot pass -- it is the 14:29:44 pass of the blackout log, where 5286 MiB came back and the
        // block cache finished 288/288 with 0 MiB pageable.
        auto        runner = std::make_unique<FakeRunner>();
        FakeRunner* seen   = runner.get();
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        seen->probe_answer = ImageInterludeRunner::Fit{.fits = true,
                                                       .freed_bytes_expected    = 24ULL << 30,
                                                       .device_free_bytes       = 4ULL << 30,
                                                       .host_pin_room_bytes     = 651ULL << 20,
                                                       .host_pin_lendable_bytes = 8ULL << 30};
        seen->host_pin_granted = 6658ULL << 20;
        fake_family::state().seams.prepare = [](const PreparedJobRequest& ask) {
            std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> job =
                fake_family::default_prepare(ask);
            if (job) { job->host_pin_bytes = 6658ULL << 20; }
            return job;
        };
        ImageGenerationService service(make_deps(std::move(runner), store, {}, /*strict_host_pin=*/true));
        const auto served = attempt([&] { return service.generate(sample_request(), 1823); });
        check(!served.threw && seen->runs == 1 && fake_family::state().record.executed == 1,
              "a grant that covers the cache serves: the strict lane draws a paid loan, it does not refuse loans");
    }
    {
        // Off the strict flag, the shortfall stays what it was: the picture draws the slow route. The gate
        // must not become strict by stealth through the grant check.
        auto        runner = std::make_unique<FakeRunner>();
        FakeRunner* seen   = runner.get();
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        seen->probe_answer = ImageInterludeRunner::Fit{.fits = true,
                                                       .freed_bytes_expected    = 24ULL << 30,
                                                       .device_free_bytes       = 4ULL << 30,
                                                       .host_pin_room_bytes     = 8ULL << 30,
                                                       .host_pin_lendable_bytes = 8ULL << 30};
        seen->host_pin_granted = 2523ULL << 20;
        fake_family::state().seams.prepare = [](const PreparedJobRequest& ask) {
            std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> job =
                fake_family::default_prepare(ask);
            if (job) { job->host_pin_bytes = 6658ULL << 20; }
            return job;
        };
        ImageGenerationService service(make_deps(std::move(runner), store, {}, /*strict_host_pin=*/false));
        const auto served = attempt([&] { return service.generate(sample_request(), 1824); });
        check(!served.threw && seen->runs == 1 && fake_family::state().record.executed == 1,
              "without the strict flag a short grant is the fallback it always was: drawn, not refused");
    }
    {
        // The refusal's own arithmetic, at one byte. The check is byte-exact, so the message must not be
        // allowed to print a price and a grant that look equal: the pre-flight gate ceils the need and
        // floors the coverable for exactly this reason ("a refusal must never print two equal numbers"),
        // and the lease-time refusal follows it -- the price rounds UP, the grant rounds DOWN.
        auto        runner = std::make_unique<FakeRunner>();
        FakeRunner* seen   = runner.get();
        ImageJobStore store(8, 8ULL << 20);
        fake_family::reset();
        seen->probe_answer = ImageInterludeRunner::Fit{.fits = true,
                                                       .freed_bytes_expected    = 24ULL << 30,
                                                       .device_free_bytes       = 4ULL << 30,
                                                       .host_pin_room_bytes     = 8ULL << 30,
                                                       .host_pin_lendable_bytes = 8ULL << 30};
        // Both numbers inside one MiB, with the grant strictly below the price: rounding both UP would
        // print "priced at 6659 MiB ... granted 6659 MiB", which reads as a refusal over nothing.
        seen->host_pin_granted = (6658ULL << 20) + 1;
        fake_family::state().seams.prepare = [](const PreparedJobRequest& ask) {
            std::expected<infernix::image::PreparedJob, infernix::image::PreparedJobFailure> job =
                fake_family::default_prepare(ask);
            if (job) { job->host_pin_bytes = (6658ULL << 20) + (512ULL << 10); }
            return job;
        };
        ImageGenerationService service(make_deps(std::move(runner), store, {}, /*strict_host_pin=*/true));
        const auto refusal = attempt([&] { return service.generate(sample_request(), 1825); });
        check(refusal.threw && refusal.status == 503 && refusal.code == "image_host_pin_insufficient",
              "one byte under the price is a refusal: the check is byte-exact, not MiB-rounded");
        check(refusal.message.find("priced at 6659 MiB") != std::string::npos,
              "the price rounds UP, so the message never names less than what the lane refused");
        check(refusal.message.find("granted 6658 MiB") != std::string::npos,
              "the grant rounds DOWN, so a one-byte shortfall never prints two equal numbers");
    }

        fake_family::reset();
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::make_unique<FakeRunner>(FakeRunner::Mode::DrainFail), store, {}));
        const auto outcome = attempt([&] { return service.generate(sample_request(), 1000); });
        check(outcome.threw && outcome.status == 503 && outcome.code == "image_interlude_failed",
              "drain miss -> 503 image_interlude_failed");
        const auto record = only_record(store);
        check(record != nullptr && record->state == ImageJobState::Failed,
              "drain miss stores Failed");
    }

    // Restoration not confirmed: the engine is Degraded and both failures are kept.
    {
        ImageJobStore store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::make_unique<FakeRunner>(FakeRunner::Mode::RestorationFault), store, {}));
        const auto outcome = attempt([&] { return service.generate(sample_request(), 1000); });
        check(outcome.threw && outcome.status == 503 && outcome.code == "image_engine_degraded",
              "restoration fault -> 503 image_engine_degraded");
        const auto record = only_record(store);
        check(record != nullptr && record->state == ImageJobState::FailedEngineDegraded &&
                  record->error.contains("message") && record->restoration_error.contains("message"),
              "restoration fault stores FailedEngineDegraded with both errors");
    }

    // The busy signal /health carries. A supervisor has to be able to ask whether a picture is being
    // drawn, because a chat probe queued behind one times out and a keepalive that reads that timeout
    // as death kills a job that was succeeding (measured 2026-11-01 22:30). Read from INSIDE the
    // executor -- the only point that is certainly during the draw -- and again after it returns, so a
    // count left behind by a finished job cannot pass.
    {
        ImageJobStore store(8, 1ULL << 20);
        ImageGenerationService* self    = nullptr;
        std::size_t             during  = 0;
        std::int64_t            age_now = -1;
        std::int64_t            age_ahead = -1;
        ExecutorSeam watch = [&] (const PreparedJob& job) {

                const auto now = std::chrono::duration_cast<std::chrono::seconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
                during    = self->in_flight_jobs();
                age_now   = self->oldest_in_flight_age_seconds(static_cast<std::int64_t>(now));
                age_ahead = self->oldest_in_flight_age_seconds(static_cast<std::int64_t>(now) + 3600);
                return fake_picture(0x01U);
            
        };
        fake_family::reset();
        fake_family::state().seams.executor = watch;
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::make_unique<FakeRunner>(), store, {}));
        self = &service;
        check(service.in_flight_jobs() == 0, "no job means nothing is in flight");
        (void)attempt([&] { return service.generate(sample_request(), 1000); });
        check(during == 1, "the executor sees its own job in flight");
        check(age_now >= 0 && age_now <= 2, "a job that just started reads an age of about zero");
        check(age_ahead >= 3598 && age_ahead <= 3602,
              "the age is the real elapsed time, not a constant: asked an hour ahead it says an hour");
        check(service.in_flight_jobs() == 0, "a finished job leaves no count behind");

        // The path that makes RAII the point: generate() leaves through a throw on almost every
        // failure, and a count surviving one of those would tell a supervisor the card is busy forever.
        ImageJobStore failing_store(8, 1ULL << 20);
        fake_family::reset();
        fake_family::state().seams.executor = throwing_executor();
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService failing(make_deps(std::make_unique<FakeRunner>(), failing_store, {}));
        const auto failed = attempt([&] { return failing.generate(sample_request(), 1000); });
        check(failed.threw, "the throwing executor really threw");
        check(failing.in_flight_jobs() == 0, "a job that threw leaves no count behind either");
    }

    // #75 reference image: a valid base64 PNG reaches the executor as the prepared plane with the
    // reference geometry (PIL calculate_dimensions at 1024^2 area, 64x48 -> 1184x896), and the PNG's
    // alpha survives as the real fourth channel. An undecodable payload is a pre-interlude 400.
    {
        std::vector<std::uint8_t> rgba(64U * 48U * 4);
        for (unsigned i = 0; i < 64U * 48U; ++i) {
            rgba[4 * i + 0] = static_cast<std::uint8_t>(i);
            rgba[4 * i + 1] = static_cast<std::uint8_t>(i / 7U);
            rgba[4 * i + 2] = static_cast<std::uint8_t>(i / 13U);
            rgba[4 * i + 3] = static_cast<std::uint8_t>(i % 256U);
        }
        const std::vector<std::uint8_t> png = infernix::media::encode::encode_png_rgba8(64, 48, rgba);
        const std::string       payload     = base64_encode_bytes(png);

        bool        saw_reference  = false;
        std::size_t plane_floats   = 0;
        std::uint32_t plane_w      = 0, plane_h = 0;
        float       alpha_min = 0.F, alpha_max = 0.F;
        // The edit route's handoff: both planes, and the ti2i render whose pad rows ARE the reference.
        bool        saw_edit_planes = false, saw_edit_prompt = false;
        std::size_t edit_rows = 0, vision_rgb_bytes = 0;
        std::uint32_t vision_w = 0, vision_h = 0;
        // The edit route's handoff, as the family's device step receives it: the prepared job carries BOTH
        // planes of the one snapped picture in its request, and the ti2i render whose pad rows ARE the
        // reference in its own record. The conditioning the old executor took as a separate argument is now
        // the family's, so the claim is read off the job: a reference request is a job whose prompt render
        // exists and whose negative render does not (true_cfg_scale is 1 here).
        ExecutorSeam capture = [&](const PreparedJob& job) -> FinishedPicture {
            const std::span<const PreparedReference> ref = job.request.referenced_planes();
            saw_reference = !ref.empty();
            if (!job.request.referenced_planes().empty()) {
                saw_edit_planes = !ref.empty() && !job.prompt.ids.empty() &&
                                  job.negative_prompt.ids.empty();
                if (!ref.empty()) {
                    vision_rgb_bytes = ref[0].vision.rgb.size();
                    vision_w         = ref[0].vision.width_px;
                    vision_h         = ref[0].vision.height_px;
                }
                if (!job.prompt.ids.empty()) { edit_rows = job.prompt.tokens(); }
            }
            if (!ref.empty()) {
                plane_floats = ref[0].vae.pixels.size();
                plane_w      = ref[0].vae.width_px;
                plane_h      = ref[0].vae.height_px;
                const std::size_t pixels = static_cast<std::size_t>(ref[0].vae.width_px) * ref[0].vae.height_px;
                const float* alpha       = ref[0].vae.pixels.data() + 3 * pixels;
                const auto [lo, hi]      = std::minmax_element(alpha, alpha + pixels);
                alpha_min                = *lo;
                alpha_max                = *hi;
            }
            return fake_picture(0x01U);
        };

        ImageJobStore store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.executor = capture;
        ImageGenerationService service(make_deps(std::make_unique<FakeRunner>(), store, {}));
        OpenAIImagesRequest request = sample_request();
        request.images              = {payload};
        service.generate(request, 1000);
        check(saw_reference && plane_w == 1184U && plane_h == 896U &&
                  plane_floats == 4ULL * 1184ULL * 896ULL,
              "valid PNG image -> 1184x896 RGBA plane at the executor");
        check(alpha_min < -0.5F && alpha_max > 0.5F, "reference alpha carried raw, not composited");
        // The edit route's handoff: the executor gets BOTH planes of the one snapped picture, and the
        // prompt it renders the conditioning from is the ti2i render -- its kept rows are the text plus
        // one vision row per pad, 4 * 1036 == the 4144 latent rows the VAE encode will return.
        check(saw_edit_planes && vision_w == 1184U && vision_h == 896U &&
                  vision_rgb_bytes == 3ULL * 1184ULL * 896ULL,
              "a reference hands the executor both planes of the same snapped picture");
        // 8 text rows + the 1036 pad rows, minus the 2 dropped system rows the t2i route drops too
        // (the pads sit after that line, so the prefix length does not move).
        check(edit_rows == 8ULL + 1036ULL - 2ULL,
              "a reference renders the ti2i prompt: 1036 vision pad rows on top of the text rows");

        ImageJobStore bad_store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.executor = capture;
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService bad_service(make_deps(std::make_unique<FakeRunner>(), bad_store, {}));
        OpenAIImagesRequest bad = sample_request();
        bad.images              = {"not base64 at all!!"};
        const auto outcome      = attempt([&] { return bad_service.generate(bad, 1000); });
        // The codec's own words are never echoed to the client, so the CODE is the contract here: a
        // payload that is not base64 PNG/JPEG is image_decode_failed, not the generic image_invalid and
        // not a 500 (nothing about this request is the server's fault).
        check(outcome.threw && outcome.status == 400 && outcome.code == "image_decode_failed",
              "undecodable image -> 400 image_decode_failed");
        check(bad_store.size() == 0U, "invalid image stores no job (fails before the interlude)");
    }

    // The family's prompt enhancer is a SEPARATE shipped model (Qwen/Qwen-Image-2.1-PE-I2I, a
    // fine-tuned Qwen3.5-VL 9B that reads the instruction and the pictures and answers
    // {rewritten_prompt, wh_ratio, ratio_follow}); the tower inside the image artifact is a
    // different checkpoint and cannot stand in for it. None is installed in this build, so asking
    // for one is a refusal that names what is missing -- never a drawing made from words the client
    // believed had been rewritten. Nothing is stored or yielded for a request that cannot run.
    {
        ImageJobStore store(8, 1 << 20);
        auto runner = std::make_unique<FakeRunner>();
        FakeRunner* eyes = runner.get();
        fake_family::reset();
        fake_family::state().seams.executor = [](const PreparedJob&) { return fake_picture(0x01U); };
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::move(runner), store, {}));
        OpenAIImagesRequest request = sample_request();
        request.prompt_enhance = PromptEnhanceMode::On;
        const auto outcome = attempt([&] { return service.generate(request, 1000); });
        check(outcome.threw && outcome.status == 503 &&
                  outcome.code == "image_prompt_enhancer_unavailable",
              "prompt_enhance without a rewriter -> 503 image_prompt_enhancer_unavailable");
        check(outcome.param == "prompt_enhance",
              "the refusal names the field the client asked about");
        check(eyes->probes == 0 && eyes->runs == 0,
              "the refusal never probes the yield and never runs a job");
        check(store.size() == 0U, "the refusal stores nothing");

        // The same request with the judgement delegated. auto told the server to choose, so a build
        // with no rewriter answers it by drawing from the client's own words rather than refusing --
        // the difference between auto and true is exactly this 503, and nothing else about the
        // request changed. Measured against the counters rather than against zero, so it still says
        // what it means after the request above touched them.
        const auto probes_before_auto = eyes->probes;
        const auto runs_before_auto = eyes->runs;
        request.prompt_enhance = PromptEnhanceMode::Auto;
        const auto automatic = attempt([&] { return service.generate(request, 1002); });
        check(!automatic.threw, "prompt_enhance \"auto\" without a rewriter is served, not refused");
        const auto probes_after_auto = eyes->probes;
        const auto runs_after_auto = eyes->runs;

        // And the same request without the switch is served: the refusal is about the switch, not
        // about the route.
        request.prompt_enhance = PromptEnhanceMode::Off;
        const auto served = attempt([&] { return service.generate(request, 1001); });
        check(!served.threw, "the same request without the switch is served");

        // The claim that matters is not "auto spent nothing" -- the picture's own interlude goes
        // through the same two counters, so an absolute zero here would be a claim about the fake.
        // What auto promised is that declining the rewriter costs the request nothing it would not
        // have paid anyway, and that is an equality against the identical request without the switch.
        check(probes_after_auto - probes_before_auto == eyes->probes - probes_after_auto &&
                  runs_after_auto - runs_before_auto == eyes->runs - runs_after_auto,
              "auto with no rewriter costs exactly what the identical plain request costs");
    }

    // The OTHER half of the auto promise, which no case above touches: not "no rewriter installed" but
    // "the card cannot be had for one". The pre-probe declines for auto already; what that probe merely
    // PROMISED is measured a second time inside the interlude, where the yield has actually unmapped
    // something -- and that second check threw for BOTH modes. So the server's own sentence, "the card
    // cannot be had for one, which for auto is a skip and never a 503", was false on the wire: a real
    // auto edit came back 503 image_vram_insufficient. The shortage the fake drives is the one that gate
    // actually measures -- the probe says yes, and inside the interlude the rewriter's gate compares
    // context.device_free_bytes (left at the fake's 0 here) against the reserve plus the margin plus the
    // headroom. The bytes this job's yield unmapped are NOT a term of that gate and never were: the
    // rewriter is a separate process (tools/prompt_enhancer/pe_worker.py) that can allocate only from
    // what the driver itself has free. So the fake is not "the yield fell short for the rewriter" -- it
    // is "the driver had nothing for a foreign process while the in-process picture was still handed its
    // pools". Both sides of that have to stay true in the fake, which is what the two fields below are
    // for; reading this case as a freed-bytes story would teach the next reader to re-add a
    // context.freed_bytes conjunct to the gate, and the case at the bottom of this block is what proves
    // such a conjunct would be wrong.
    {
        const auto short_for_rewriter = [](std::uint64_t target_bytes) {
            // What the yield unmaps, per ask: the rewriter is refused on the driver-free term above, and
            // this split keeps the OTHER half honest -- the picture, which runs in-process and can be
            // handed the engine's own pools, must still be given its 24 GiB or it would be the request
            // that fails rather than the rewrite. The picture's own need is far smaller than the
            // rewriter's whole reserve (12800 MiB, kEnhancerReserveBytes in image_generation_service.cpp, and its measured
            // ledger peak was 10351 MiB on a 2048x2048 draw), so the bound between the two is what
            // separates the asks. It sat at 16 GiB while the reserve was 19042 MiB; the bound follows
            // the reserve, and it has to stay above the picture's need and below the rewriter's.
            return target_bytes >= 11ULL * FakeRunner::kGiB ? 8ULL * FakeRunner::kGiB
                                                            : 24ULL * FakeRunner::kGiB;
        };
        const std::string reference = base64_encode_bytes(
            infernix::media::encode::encode_png_rgba8(
                64, 48, std::vector<std::uint8_t>(64U * 48U * 4, 90U)));

        ImageJobStore store(8, 1 << 20);
        auto        runner  = std::make_unique<FakeRunner>();
        FakeRunner* eyes    = runner.get();
        eyes->freed_for     = short_for_rewriter;
        auto          enhancer = std::make_shared<FakeEnhancer>();
        std::string   drawn_prompt;
        ExecutorSeam watch = [&drawn_prompt] (const PreparedJob& job) {
            const PreparedJobRequest& req = job.request;

            drawn_prompt = req.prompt;
            return fake_picture(0x02U);
        
        };
        fake_family::reset();
        fake_family::state().seams.executor = watch;
        ImageGenerationService service(make_deps(std::move(runner), store, enhancer));
        OpenAIImagesRequest request        = sample_request();
        request.images                     = {reference};
        request.prompt_enhance             = PromptEnhanceMode::Auto;
        const auto auto_outcome = attempt([&] { return service.generate(request, 1100); });
        check(!auto_outcome.threw, "auto is SERVED when the card cannot be had for the rewriter");
        check(enhancer->rewrites == 0 && enhancer->loads == 0 && enhancer->unloads == 0,
              "the declined rewrite never asked the sidecar for weights or for words");
        check(drawn_prompt == request.prompt,
              "a declined rewrite draws the client's own words, not the unfilled answer");
        check(eyes->runs == 2,
              "the request paid one interlude it declined and one for the picture");
        check(store.size() == 1U, "the served auto request is stored like any other");
        const auto stored = store.get("img-1100-1");
        check(stored && stored->request.at("prompt_enhance_outcome") == "skipped_no_device",
              "the record names WHICH auto skip this was, not only that one happened");
        // The two surfaces a client can read without a log. The status object is what GET /v1/images/<id>
        // serves while no picture file exists, which is the only time a client ever sees it -- so the
        // synchronous body is the one that reaches a client that does not poll.
        check(auto_outcome.response.contains("prompt_enhance_outcome") &&
                  auto_outcome.response.at("prompt_enhance_outcome") == "skipped_no_device",
              "the synchronous answer carries the reason, for a client that never polls");
        const auto polled = service.job_status_json("img-1100-1");
        check(!polled.is_null() && polled.contains("prompt_enhance_outcome") &&
                  polled.at("prompt_enhance_outcome") == "skipped_no_device",
              "the status object a polling client reads carries the same reason");

        // The asymmetry the parameter is defined by: the same shortage IS a refusal for a client that
        // named prompt_enhance: true, because handing it the words it believed had been rewritten is
        // the lie this field exists to prevent.
        auto refusing_runner         = std::make_unique<FakeRunner>();
        refusing_runner->freed_for   = short_for_rewriter;
        auto refusing_enhancer       = std::make_shared<FakeEnhancer>();
        fake_family::reset();
        fake_family::state().seams.executor = watch;
        ImageGenerationService refusing(make_deps(std::move(refusing_runner), store, refusing_enhancer));
        OpenAIImagesRequest asked      = request;
        asked.prompt_enhance           = PromptEnhanceMode::On;
        const auto asked_outcome = attempt([&] { return refusing.generate(asked, 1101); });
        check(asked_outcome.threw && asked_outcome.status == 503 &&
                  asked_outcome.code == "image_vram_insufficient",
              "prompt_enhance: true keeps its 503 for the very shortage auto skips");
        check(refusing_enhancer->rewrites == 0, "the refusal never reached the sidecar either");
        check(store.get("img-1101-1") == nullptr,
              "the refused request stored no record for anyone to misread later");

        // The positive control, without which the two above only prove the fake is inert: handed a card,
        // true really pays the rewriter, hands the card back, and is drawn from the REWRITTEN words.
        auto generous_runner   = std::make_unique<FakeRunner>();
        // "Handed a card" has to be said in the one currency the rewriter can spend: it is a SEPARATE
        // process (tools/prompt_enhancer/pe_worker.py) whose weights are its own cudaMalloc, so it can
        // only reach what the driver still has free at the yield. The 24 GiB the fake unmaps into the
        // engine's own KV and residency pools (the default `freed`) is the in-process picture's to spend
        // and none of the sidecar's -- leaving device_free at 0 here would make this control prove
        // nothing but a refused gate.
        generous_runner->device_free   = 24ULL * FakeRunner::kGiB;
        auto generous_enhancer = std::make_shared<FakeEnhancer>();
        std::string rewritten_seen;
        ExecutorSeam note = [&rewritten_seen] (const PreparedJob& job) {
            const PreparedJobRequest& req = job.request;

            rewritten_seen = req.prompt;
            return fake_picture(0x03U);
        
        };
        fake_family::reset();
        fake_family::state().seams.executor = note;
        ImageGenerationService generous(make_deps(std::move(generous_runner), store, generous_enhancer));
        const auto paid_outcome = attempt([&] { return generous.generate(asked, 1102); });
        check(!paid_outcome.threw && generous_enhancer->rewrites == 1 &&
                  generous_enhancer->loads == 1 && generous_enhancer->unloads == 1 &&
                  rewritten_seen == "REWRITTEN: " + asked.prompt,
              "given the card, true pays the rewriter, releases it, and draws the rewritten words");
        const auto paid = store.get("img-1102-1");
        check(paid && paid->request.at("prompt_enhance_outcome") == "applied",
              "the record says the rewrite was applied when it was");

        // THE CEILING THE CARD ACTUALLY HAS, in the one currency the sidecar can spend. Measured
        // 2026-11-29 on the RTX 5090 with the chat model resident: the interlude unmaps 17984 MiB and
        // the driver is left with 18549 MiB (serve's own gate log: ctx_free 18547/18549/18551 at
        // ctx_freed 17984). Every canvas shares this ceiling -- the rewriter's reserve does not shrink
        // with the picture, and the pre-probe reports freed_bytes_expected = 0, so neither the canvas
        // nor a bigger release adds to it. The 24 GiB the control above hands over is the engine's own
        // pools, which a foreign process cannot touch; this is the number a real request meets.
        //
        // This case FAILS on the tree before the int8 sidecar, and that failure is the bug: the reserve
        // was 19042 MiB, so the floor was 19042 + 512 = 19554 MiB against 18549 MiB of free memory, and
        // the rewrite was refused on the card's best day. That is the 503 image_vram_insufficient every
        // prompt_enhance: true request answered with from 256x256 to 1792x1792, and the auto skip beside
        // it. It passes with the reserve at the quantized sidecar's measured footprint (12800 MiB: floor
        // 13312 MiB), which is the whole point of quantizing the language tower.
        constexpr std::uint64_t kYieldedDeviceFree = 18549ULL * FakeRunner::kMiB;
        {
            auto card_runner   = std::make_unique<FakeRunner>();
            card_runner->device_free = kYieldedDeviceFree;
            auto card_enhancer = std::make_shared<FakeEnhancer>();
            fake_family::reset();
            fake_family::state().seams.executor = note;
            ImageGenerationService card(make_deps(std::move(card_runner), store, card_enhancer));
            OpenAIImagesRequest on_card = asked;
            on_card.prompt_enhance      = PromptEnhanceMode::On;
            const auto card_outcome = attempt([&] { return card.generate(on_card, 1106); });
            check(!card_outcome.threw && card_enhancer->loads == 1 && card_enhancer->rewrites == 1 &&
                      card_enhancer->unloads == 1 && rewritten_seen == "REWRITTEN: " + on_card.prompt,
                  "the rewrite is admitted at the free bytes the card really reaches at the yield");
            const auto on_card_record = store.get("img-1106-1");
            check(on_card_record &&
                      on_card_record->request.at("prompt_enhance_outcome") == "applied",
                  "and the record says applied, which is the promise a true request is owed");
            check(card_enhancer->unloads == 1,
                  "the sidecar handed the card back after the rewrite on the card's best day");

            // The floor is a comparison, not a constant that always passes: one MiB under it is the
            // documented refusal again, with the same fail-closed shape (the sidecar is never asked).
            auto tight_runner   = std::make_unique<FakeRunner>();
            // One MiB under the floor the gate forms, read from the ask the service itself makes rather
            // than restated here: the net compares device_free against target + margin (+ the probe's
            // headroom, 0 for this fake), so the callback is handed exactly the terms of that sum at
            // the moment run() asks what the yield delivered. Restating the constant would let this
            // case go quietly green the day the reserve moves again.
            FakeRunner* tight_eyes = tight_runner.get();
            tight_runner->freed_for = [tight_eyes](std::uint64_t target_bytes) {
                tight_eyes->device_free = target_bytes + tight_eyes->run_margin - 1ULL;
                return 24ULL * FakeRunner::kGiB;
            };
            auto tight_enhancer = std::make_shared<FakeEnhancer>();
            fake_family::reset();
            fake_family::state().seams.executor = note;
            ImageGenerationService tight(make_deps(std::move(tight_runner), store, tight_enhancer));
            OpenAIImagesRequest tight_ask = asked;
            tight_ask.prompt_enhance      = PromptEnhanceMode::On;
            const auto tight_outcome = attempt([&] { return tight.generate(tight_ask, 1107); });
            check(tight_outcome.threw && tight_outcome.status == 503 &&
                      tight_outcome.code == "image_vram_insufficient" &&
                      tight_enhancer->loads == 0 && tight_enhancer->rewrites == 0,
                  "one MiB below the floor is still the 503, and the sidecar is never loaded for it");
        }

        // The third way the rewriter can be impossible, and the only one no case covered: the sidecar
        // is healthy on /health and then DIES on the load the interlude asks of it -- what the card has
        // no room for, the host has no room to stage either. It reaches the service as the unavailable
        // 503 from the POST, not as a refused connection, and it used to escape the auto judgement
        // entirely: a real auto edit on this machine came back 503 image_prompt_enhancer_unavailable
        // after 7 s, while the document and the two branches above promise auto is always served.
        auto dead_runner     = std::make_unique<FakeRunner>();
        // The card really is there for the sidecar (see the control above), so this case fails for the
        // reason it means to: the load, not the gate.
        dead_runner->device_free = 24ULL * FakeRunner::kGiB;
        auto dead_enhancer   = std::make_shared<FakeEnhancer>();
        dead_enhancer->load_throws = true;
        std::string own_words;
        ExecutorSeam remember = [&own_words] (const PreparedJob& job) {
            const PreparedJobRequest& req = job.request;

            own_words = req.prompt;
            return fake_picture(0x05U);
        
        };
        fake_family::reset();
        fake_family::state().seams.executor = remember;
        ImageGenerationService dead(make_deps(std::move(dead_runner), store, dead_enhancer));
        const auto dead_outcome = attempt([&] { return dead.generate(request, 1104); });
        check(!dead_outcome.threw, "a sidecar that dies on the load is served, not refused, for auto");
        check(own_words == request.prompt,
              "the picture is drawn from the client's own words, not from the answer that never arrived");
        const auto dead_record = store.get("img-1104-1");
        check(dead_record &&
                  dead_record->request.at("prompt_enhance_outcome") == "skipped_no_rewriter",
              "a sidecar that died mid-load is recorded as no rewriter, the same reason a refused one is");
        check(dead_enhancer->unloads == 1,
              "the weights a dying load had begun to take are handed back on the way out");

        // The refusal still belongs to the client that asked for the rewrite by name: the same dead
        // sidecar must still answer true with the documented 503, or this fix would have quietly
        // turned a promised rewrite into a silent one.
        auto dead_asked_runner  = std::make_unique<FakeRunner>();
        // Same as the case above: the room is there, so the 503 it must answer is the dead sidecar's and
        // never a VRAM refusal that would hide it.
        dead_asked_runner->device_free = 24ULL * FakeRunner::kGiB;
        auto dead_asked         = std::make_shared<FakeEnhancer>();
        dead_asked->load_throws = true;
        fake_family::reset();
        fake_family::state().seams.executor = remember;
        ImageGenerationService dead_true(make_deps(std::move(dead_asked_runner), store, dead_asked));
        OpenAIImagesRequest asked_dead = request;
        asked_dead.prompt_enhance      = PromptEnhanceMode::On;
        const auto dead_asked_outcome  = attempt([&] { return dead_true.generate(asked_dead, 1105); });
        check(dead_asked_outcome.threw && dead_asked_outcome.status == 503 &&
                  dead_asked_outcome.code == "image_prompt_enhancer_unavailable",
              "prompt_enhance: true keeps the 503 for the very same dead sidecar");
        check(store.get("img-1105-1") == nullptr,
              "and the refused request leaves no record a client could mistake for a picture");

        // The same skip one level EARLIER, which measured live said "off" instead. The block above
        // lets the probe promise the card and lets the yield fall short; this one is the pre-probe
        // itself saying no, before any interlude. That branch ran with enhancer_outcome still at Off,
        // so the answer told the client "no rewrite was asked for" when the truth was "the card cannot
        // hold one" -- the reader cannot tell a rewriter worth waiting for from one that never comes.
        {
            // The rewriter asks for its whole 12800 MiB reserve (kEnhancerReserveBytes in image_generation_service.cpp) and
            // the picture for its own, far smaller need (a 2048x2048 draw's ledger peak was
            // 10351 MiB): refuse only the first, so the request that survives is the picture and
            // nothing else can be the reason for a refusal. The bound sits between the two.
            const auto nofit_for_rewriter = [](std::uint64_t target_bytes) {
                if (target_bytes >= 11ULL * FakeRunner::kGiB) { return ImageInterludeRunner::Fit{}; }
                return ImageInterludeRunner::Fit{.fits = true,
                                                 .freed_bytes_expected = 24ULL * FakeRunner::kGiB,
                                                 .device_free_bytes  = 4ULL * FakeRunner::kGiB};
            };
            auto            nofit_runner   = std::make_unique<FakeRunner>();
            FakeRunner*     nofit          = nofit_runner.get();
            nofit->probe_for               = nofit_for_rewriter;
            auto            nofit_enhancer = std::make_shared<FakeEnhancer>();
            std::string     kept_prompt;
            ExecutorSeam keep = [&kept_prompt] (const PreparedJob& job) {
                const PreparedJobRequest& req = job.request;

                kept_prompt = req.prompt;
                return fake_picture(0x04U);
            
            };
            fake_family::reset();
            fake_family::state().seams.executor = keep;
            ImageGenerationService noservice(make_deps(std::move(nofit_runner), store, nofit_enhancer));
            OpenAIImagesRequest ask          = request;
            ask.images                       = {reference};
            ask.prompt_enhance               = PromptEnhanceMode::Auto;
            const auto declined              = attempt([&] { return noservice.generate(ask, 1103); });
            check(!declined.threw,
                  "a pre-probe that cannot hold the rewriter still draws the picture for auto");
            check(nofit->probes == 2 && nofit->runs == 1,
                  "the declined rewrite was probed and never entered an interlude: the picture paid the only one");
            check(nofit_enhancer->loads == 0 && nofit_enhancer->rewrites == 0,
                  "the sidecar was never asked for weights or for words");
            check(kept_prompt == ask.prompt,
                  "the picture is drawn from the client's own words");
            const auto declined_record = store.get("img-1103-1");
            check(declined_record &&
                      declined_record->request.at("prompt_enhance_outcome") == "skipped_no_device",
                  "the pre-probe decline names skipped_no_device, not off");

            auto            nofit_refusing   = std::make_unique<FakeRunner>();
            nofit_refusing->probe_for         = nofit_for_rewriter;
            auto            nofit_refuse_enhancer = std::make_shared<FakeEnhancer>();
            fake_family::reset();
            fake_family::state().seams.executor = keep;
            ImageGenerationService nofit_refusal(make_deps(std::move(nofit_refusing), store, nofit_refuse_enhancer));
            OpenAIImagesRequest believed = ask;
            believed.prompt_enhance      = PromptEnhanceMode::On;
            const auto refused           = attempt([&] { return nofit_refusal.generate(believed, 1104); });
            check(refused.threw && refused.status == 503 &&
                      refused.code == "image_vram_insufficient",
                  "the same pre-probe shortage stays a 503 for a client that believed its words were rewritten");
        }

        // The gate inside the interlude read the WRONG measurement: it summed what the yield delivered
        // with `fit.device_free_bytes`, a reading taken BEFORE this job quiesced the LLM -- possibly off a
        // card another draw had already yielded. So a promise the yield never kept admitted a ~19 GB
        // rewriter, and the load that follows the gate is the sidecar's own cudaMalloc.
        //
        // The rewriter is a SEPARATE PROCESS (tools/prompt_enhancer/pe_worker.py), so it can spend only
        // what the DRIVER reports free at the yield -- the bytes the engine unmapped from its own KV and
        // frame pools land where the engine can hand them to the in-process picture, not to a foreign
        // allocator. Two lies, then, and neither may admit it: a yield that unmapped nothing, and a yield
        // that unmapped 24 GiB into pools the sidecar cannot allocate from. Both had the probe promise
        // 24 GiB on both terms, which is exactly what the live engine did on 2026-11-14.
        {
            const std::uint64_t promised = 24ULL * FakeRunner::kGiB;
            struct DeliveredLie {
                const char*   label;
                std::uint64_t freed;   // what THIS job's yield unmapped, into the engine's own pools
                std::uint64_t device_free; // what the driver itself has for a foreign process
                // Whether these delivered bytes are ENOUGH, and so must be admitted. The first two rows
                // pin what the gate must refuse; the third pins what it must NOT -- nothing was yielded
                // into the engine's pools but the driver itself has the whole reserve free, which is
                // exactly what a ~19 GB foreign sidecar can spend. Without this row a future
                // `context.freed_bytes` conjunct added back to that gate would pass every other case in
                // this suite and make prompt_enhance: true permanently unreachable inside an interlude,
                // because the yield never fills the pools the rewriter cannot reach anyway.
                bool          admitted = false;
            };
            const DeliveredLie lies[] = {
                {"the yield delivered nothing and the card has nothing", 0ULL, 0ULL},
                {"the yield unmapped 24 GiB of the engine's own pools and the driver has nothing",
                 promised, 0ULL},
                {"nothing to give the picture's pools but the driver has the room", 0ULL, promised,
                 /*admitted=*/true},
            };
            for (const auto& lie : lies) {
                ImageJobStore lie_store(8, 1 << 20);
                auto          lie_runner = std::make_unique<FakeRunner>();
                FakeRunner*   lie_eyes   = lie_runner.get();
                // The pre-quiesce probe promises more than enough on BOTH of its terms, so the only thing
                // left to decide the gate is what the yield actually handed this job.
                lie_runner->probe_answer = FakeRunner::Fit{.fits              = true,
                                                           .freed_bytes_expected = promised,
                                                           .device_free_bytes   = promised};
                lie_runner->freed        = lie.freed;
                lie_runner->device_free  = lie.device_free;
                auto          lied       = std::make_shared<FakeEnhancer>();
                std::string   drawn;
                ExecutorSeam note = [&drawn] (const PreparedJob& job) {
                    const PreparedJobRequest& req = job.request;

                    drawn = req.prompt;
                    return fake_picture(0x06U);
                
                };
                fake_family::reset();
                fake_family::state().seams.executor = note;
                ImageGenerationService service(make_deps(std::move(lie_runner), lie_store, lied));
                OpenAIImagesRequest asked  = sample_request();
                asked.prompt_enhance       = PromptEnhanceMode::On; // an explicit ask may be refused
                const auto refusal = attempt([&] { return service.generate(asked, 1106); });
                if (lie.admitted) {
                    // The other direction of the same gate, and the only case in this suite that says
                    // what it must never refuse: the driver alone has the room, so the rewrite runs and
                    // the picture is drawn from the REWRITTEN words. Nothing here asks the yield for
                    // bytes the sidecar could not have used -- freed stayed 0 the whole way.
                    check(!refusal.threw,
                          std::string("the driver's own room is enough to admit the rewrite: ") +
                              lie.label);
                    check(lied->loads == 1 && lied->rewrites == 1 && lied->unloads == 1,
                          std::string("the admitted rewrite loaded, asked and handed the weights back: ") +
                              lie.label);
                    check(drawn == "REWRITTEN: " + asked.prompt,
                          std::string("the picture is drawn from the rewritten words, not the client's "
                                      "own: ") +
                              lie.label);
                    check(refusal.response.contains("prompt_enhance_outcome") &&
                              refusal.response.at("prompt_enhance_outcome") == "applied",
                          std::string("the served answer reports the rewrite as applied: ") + lie.label);
                    const auto admitted_record = lie_store.get("img-1106-1");
                    check(admitted_record && admitted_record->request.at("prompt_enhance_outcome") ==
                                                  "applied",
                          std::string("the record reports the same reason: ") + lie.label);
                    // One interlude for the rewrite, one for the picture, and one probe each: the
                    // rewrite did not decline, so the picture paid its ordinary admission.
                    check(lie_eyes->probes == 2 && lie_eyes->runs == 2,
                          std::string("the admitted rewrite and the picture each paid one interlude: ") +
                              lie.label);
                    continue;
                }
                check(refusal.threw && refusal.status == 503 &&
                          refusal.code == "image_vram_insufficient",
                      std::string("an enhancer admitted on a promise is refused, not run: ") +
                          lie.label);
                // It must be the REWRITER that was refused (its reserve does not fall with the canvas, so
                // the picture's own walk never ran) and it must name the bytes the yield DELIVERED, never
                // the ones the probe promised (the probe said 24 GiB = 24576 MiB free; the card handed
                // this job none of them). Without the wording this check would also be satisfied by the
                // picture's own refusal, which is a different refusal over a different number.
                check(refusal.message.find("0 MiB already free") != std::string::npos &&
                          refusal.message.find("24576 MiB already free") == std::string::npos &&
                          refusal.message.find("this need does not fall with the canvas") !=
                              std::string::npos,
                      std::string("the rewriter's own refusal counts the delivered bytes, not the probe's "
                                  "promise: ") +
                          lie.label);
                // And it must not advertise a yield the rewriter could never have spent: the freed term is
                // 0 in this refusal (image_generation_service.cpp), because the gate and the sidecar both
                // read only the driver-free bytes.
                check(refusal.message.find("the model can yield 0 MiB") != std::string::npos,
                      std::string("the rewriter's refusal offers no unspendable bytes: ") + lie.label);
                check(lied->loads == 0 && lied->rewrites == 0 && lied->unloads == 0,
                      std::string("no weights were moved onto a card that has no room: ") + lie.label);
                check(lie_eyes->probes == 1 && lie_eyes->runs == 1,
                      std::string("the rewrite was declined inside the one interlude it entered, before the "
                                  "picture was ever probed: ") +
                          lie.label);
                check(drawn.empty(),
                      std::string("the client is not handed a picture drawn from its own words: ") +
                          lie.label);
                check(lie_store.size() == 0U,
                      std::string("the refused request stores nothing: ") + lie.label);
            }
        }

        // The four endings that need no shortage at all, each with its OWN reason in the record. They
        // look identical from outside the server -- one picture, drawn from the client's own words --
        // and they are four different things a reader of the log must be able to tell apart: the client
        // did not ask, there was no picture to read, the instruction was already the rewriter's answer,
        // and no sidecar is answering. The last is a deployment gap; the others are ordinary requests.
        struct SkipCase {
            PromptEnhanceMode mode;
            bool              reference;
            bool              marked;
            bool              rewriter_up;
            const char*       outcome;
        };
        const SkipCase skips[] = {
            {PromptEnhanceMode::Off,  true,  false, true,  "off"},
            {PromptEnhanceMode::Auto, false, false, true,  "skipped_no_reference"},
            {PromptEnhanceMode::Auto, true,  true,  true,  "skipped_already_rewritten"},
            {PromptEnhanceMode::Auto, true,  false, false, "skipped_no_rewriter"},
        };
        for (const auto& c : skips) {
            ImageJobStore    skip_store(8, 1 << 20);
            auto             skip_runner   = std::make_unique<FakeRunner>();
            auto             skip_enhancer = std::make_shared<FakeEnhancer>();
            skip_enhancer->healthy_result  = c.rewriter_up;
            std::string      seen;
            ExecutorSeam note2 = [&seen] (const PreparedJob& job) {
                const PreparedJobRequest& req = job.request;

                seen = req.prompt;
                return fake_picture(0x04U);
            
            };
            fake_family::reset();
            fake_family::state().seams.executor = note2;
            ImageGenerationService skip(make_deps(std::move(skip_runner), skip_store, skip_enhancer));
            OpenAIImagesRequest r = sample_request();
            if (c.reference) { r.images = {reference}; }
            if (c.marked) { r.prompt = "On <image1>, make the ground green."; }
            r.prompt_enhance = c.mode;
            const auto served = attempt([&] { return skip.generate(r, 1200); });
            check(!served.threw && seen == r.prompt && skip_enhancer->rewrites == 0 &&
                      served.response.contains("prompt_enhance_outcome") &&
                      served.response.at("prompt_enhance_outcome") == c.outcome,
                  std::string(c.outcome) + ": served from the client's own words, rewriter untouched, "
                                            "and the body says so");
            const auto rec = skip_store.get("img-1200-1");
            check(rec && rec->request.at("prompt_enhance_outcome") == c.outcome,
                  std::string(c.outcome) + ": the record carries that reason");
        }
    }

    // P9 multi-reference: every reference conditions the SAME forward, so the contract is that all
    // of them arrive and none is quietly dropped or averaged. Three things must hold together, and
    // they are the three the executor's joint assembly cannot recover from getting wrong: the
    // renderer is handed one vision count per picture (the pad runs it expands, and therefore the
    // joint sequence the admission sizes on, is the SUM over them), the executor is handed one plane
    // per picture in request order, and the canvas follows the LAST reference when the client named
    // no size -- image[-1] in the reference pipeline
    // (image-edit/refs/q21_pipeline_qwenimage21.py:630-636).
    {
        const std::string wide = base64_encode_bytes(
            infernix::media::encode::encode_png_rgba8(
                64, 48, std::vector<std::uint8_t>(64U * 48U * 4, 90U)));   // -> 1184x896
        const std::string tall = base64_encode_bytes(
            infernix::media::encode::encode_png_rgba8(
                48, 64, std::vector<std::uint8_t>(48U * 64U * 4, 200U)));  // -> 896x1184

        std::vector<std::uint64_t> rendered_pads;
        ReferenceRendererSeam recorder = [&](const std::string& prompt,
                                              const std::vector<std::uint64_t>& pads) {
            rendered_pads = pads;
            RenderedPrompt rendered;
            rendered.rendered = prompt;
            std::size_t rows = 8ULL;
            for (const std::uint64_t pad : pads) { rows += pad; }
            rendered.ids.assign(rows, 7);
            rendered.drop_rows = 2U;
            return rendered;
        };

        std::size_t   planes_at_executor = 0;
        std::uint32_t first_w = 0, first_h = 0, last_w = 0, last_h = 0;
        std::uint32_t canvas_w = 0, canvas_h = 0;
        std::uint64_t probed_with_two = 0, probed_with_one = 0;
        ExecutorSeam capture = [&] (const PreparedJob& job) -> FinishedPicture {
            const PreparedJobRequest& effective = job.request;
            const std::span<const PreparedReference> refs = job.request.referenced_planes();

            planes_at_executor = refs.size();
            if (!refs.empty()) {
                first_w = refs.front().vae.width_px;
                first_h = refs.front().vae.height_px;
                last_w  = refs.back().vae.width_px;
                last_h  = refs.back().vae.height_px;
            }
            canvas_w = effective.width;
            canvas_h = effective.height;
            return fake_picture(0x02U);
        
        };

        ImageJobStore store(8, 1 << 20);
        auto runner = std::make_unique<FakeRunner>();
        FakeRunner* eyes = runner.get();
        fake_family::reset();
        fake_family::state().seams.executor = capture;
        fake_family::state().seams.reference_renderer = recorder;
        ImageGenerationService service(make_deps(std::move(runner), store, {}));

        OpenAIImagesRequest request = sample_request();
        request.size_requested = false;  // an edit that named no size: the reference decides the canvas
        request.images         = {wide, tall};
        service.generate(request, 1000);
        probed_with_two = eyes->probed_target;

        check(rendered_pads.size() == 2ULL && rendered_pads[0] == 1036ULL &&
                  rendered_pads[1] == 1036ULL,
              "two references render one pad run each, not one run for the pair");
        check(planes_at_executor == 2ULL && first_w == 1184U && first_h == 896U &&
                  last_w == 896U && last_h == 1184U,
              "both planes reach the executor, in the order the client sent them");
        check(canvas_w == 672U && canvas_h == 896U,
              "with no size named the canvas follows the LAST reference, as the pipeline does");

        // The same request naming <image1> is the client saying "the canvas is THAT picture": the
        // other reference still conditions the edit, and only the geometry it follows moves.
        request.ratio_follow = "<image1>";
        service.generate(request, 1001);
        check(canvas_w == 896U && canvas_h == 672U && planes_at_executor == 2ULL,
              "ratio_follow moves the canvas without dropping a reference");

        // The ledger is the resident LLM's protection, so the sum has to be in the NUMBER and not
        // only in the prompt: one reference of the same two is strictly cheaper.
        OpenAIImagesRequest one_ref = sample_request();
        one_ref.size_requested = false;
        one_ref.images         = {wide};
        service.generate(one_ref, 1002);
        probed_with_one = eyes->probed_target;
        check(probed_with_two > probed_with_one,
              "the second reference is reserved for, not just conditioned on");
    }

    // M7 admission with a reference. The ledger is what protects the resident LLM, so every case here
    // asserts the same thing twice: the refusal code AND that nothing was yielded (probes<=1, runs==0)
    // and nothing was stored.
    {
        std::vector<std::uint8_t> rgba(64U * 48U * 4, 90U);
        for (unsigned i = 0; i < 64U * 48U; ++i) rgba[4 * i + 3] = 255U;
        const std::vector<std::uint8_t> png = infernix::media::encode::encode_png_rgba8(64, 48, rgba);
        const std::string payload = base64_encode_bytes(png);

        // A request that carries a picture but no way to size the ViT encode is refused as
        // unconfigured BEFORE the probe: guessing the vision term is how the resident LLM gets OOMed.
        {
            ImageJobStore store(8, 8ULL << 20);
            auto runner = std::make_unique<FakeRunner>();
            FakeRunner* eyes = runner.get();
            fake_family::reset();
            fake_family::state().seams.vision = nullptr;
            fake_family::state().seams.reference_renderer = nullptr;
            ImageGenerationService service(make_deps(std::move(runner), store, {}));
            OpenAIImagesRequest request = sample_request();
            request.images = {payload};
            const auto outcome = attempt([&] { return service.generate(request, 1900); });
            check(outcome.threw && outcome.status == 503 &&
                      outcome.code == "image_generation_not_configured",
                  "a reference with no vision component -> 503 image_generation_not_configured");
            check(eyes->probes == 0 && eyes->runs == 0 && store.size() == 0U,
                  "the unsizable reference never reaches the probe or the yield");
        }

        // The same request WITH the lane: the probe is asked for more than the picture-less request
        // asked for (the vision lane plus the structural sequence terms), and a "no" still stops it
        // before a byte is yielded and before any job is stored.
        std::uint64_t asked_without = 0, asked_with = 0;
        {
            ImageJobStore store(8, 8ULL << 20);
            auto runner = std::make_unique<FakeRunner>();
            FakeRunner* eyes = runner.get();
            fake_family::reset();
            ImageGenerationService service(make_deps(std::move(runner), store, {}));
            (void)attempt([&] { return service.generate(sample_request(), 1910); });
            asked_without = eyes->probed_target;
            OpenAIImagesRequest request = sample_request();
            request.images = {payload};
            const auto outcome = attempt([&] { return service.generate(request, 1920); });
            asked_with = eyes->probed_target;
            check(!outcome.threw, "the sized reference request is admitted");
            check(asked_with > asked_without + 100ULL * 1024ULL * 1024ULL,
                  "a reference raises what the probe is asked for (the vision lane is in the number)");
        }
        {
            ImageJobStore store(8, 8ULL << 20);
            auto runner = std::make_unique<FakeRunner>();
            FakeRunner* eyes = runner.get();
            eyes->probe_answer = FakeRunner::Fit{.fits = false, .freed_bytes_expected = 1ULL << 30};
            bool executor_ran = false;
            ExecutorSeam watch = [&executor_ran] (const PreparedJob& job) {

                    executor_ran = true;
                    return fake_picture(0x01U);
                
            };
            fake_family::reset();
            fake_family::state().seams.executor = watch;
            ImageGenerationService service(make_deps(std::move(runner), store, {}));
            OpenAIImagesRequest request = sample_request();
            request.images = {payload};
            const auto outcome = attempt([&] { return service.generate(request, 1930); });
            check(outcome.threw && outcome.status == 503 &&
                      outcome.code == "image_vram_insufficient",
                  "a reference whose ledger row does not fit -> 503 image_vram_insufficient");
            // The refusal is now REACHED by walking the canvas down to the floor, so more than one ask
            // happened. What still has to hold -- and what this case exists to pin -- is that none of
            // them yielded, ran or stored: a probe is pure arithmetic over the live pools, the yield is
            // what costs the resident model, and the door stayed shut.
            check(eyes->probes > 1 && eyes->runs == 0 && !executor_ran && store.size() == 0U,
                  "a reference the card cannot hold walks the canvas down at the probe alone: it yields "
                  "nothing, runs nothing and stores nothing");
        }
        // A canvas the card cannot hold is no longer the end of an edit. The same pure probe is asked
        // again one 32-px step smaller on the longer side until the plan fits, and the picture is DRAWN
        // at that canvas with both numbers reported. Measured reason: an edit refused at 768x768 on the
        // live engine was 508 MiB short of the gate while a draw of that size really holds about 2 GB,
        // and its own client redrew it at 512x512 one model round later. The server makes that call in
        // the round it already has, on the numbers it would have printed.
        {
            // What the walk has to be judged against is the service's OWN arithmetic, not a byte count
            // written down here: the admission need is image_device_need's certified-conservative sum, and
            // a constant chosen once would silently stop meaning "the card cannot hold 768" the day that
            // sum changes. So the need is READ from two runs against a generous fake -- one at the ask,
            // one at a canvas part-way down -- and the third run refuses everything above the smaller of
            // the two. The walk must then DRAW there instead of answering 503.
            auto need_at = [&](std::uint32_t side) {
                ImageJobStore measure_store(8, 8ULL << 20);
                auto measure_runner = std::make_unique<FakeRunner>(); // generous: every ask fits
                FakeRunner* measure_eyes = measure_runner.get();
                fake_family::reset();
                ImageGenerationService measure(make_deps(std::move(measure_runner), measure_store, {}));
                OpenAIImagesRequest r = sample_request();
                r.images         = {payload};
                r.size_requested = true;
                r.width          = side;
                r.height         = side;
                (void)measure.generate(r, 1900U + side);
                return measure_eyes->probed_target;
            };
            const std::uint32_t small_side   = 512U;
            const std::uint64_t need_asked   = need_at(768U);
            const std::uint64_t need_smaller = need_at(small_side);
            check(need_smaller < need_asked,
                  "the admission need shrinks with the canvas, which is the only reason a walk can work");

            ImageJobStore store(8, 8ULL << 20);
            auto runner = std::make_unique<FakeRunner>();
            FakeRunner* eyes = runner.get();
            const std::uint64_t budget = need_smaller; // admits 512x512, refuses everything above it
            eyes->probe_for = [budget](std::uint64_t target) {
                return FakeRunner::Fit{.fits = target <= budget, .freed_bytes_expected = budget};
            };
            std::uint32_t drew_w = 0;
            std::uint32_t drew_h = 0;
            ExecutorSeam watch = [&] (const PreparedJob& job) {
                const PreparedJobRequest& request = job.request;

                drew_w = request.width;
                drew_h = request.height;
                FinishedPicture picture; // the size the job was SUBMITTED at, as the real executor returns
                picture.width  = request.width;
                picture.height = request.height;
                picture.rgba.assign(4ULL * request.width * request.height, 0x02U);
                for (std::size_t i = 0; i < picture.rgba.size(); i += 4U) { picture.rgba[i + 3] = 255U; }
                return picture;
            
            };
            fake_family::reset();
            fake_family::state().seams.executor = watch;
            ImageGenerationService service(make_deps(std::move(runner), store, {}));
            OpenAIImagesRequest request = sample_request();
            request.images         = {payload};
            request.size_requested = true; // the ask is 768x768, and nothing else decides it
            request.width          = 768;
            request.height         = 768;
            const auto outcome = attempt([&] { return service.generate(request, 1931); });
            check(!outcome.threw, "a canvas the card cannot hold is drawn rather than refused");
            check(eyes->runs == 1 && store.size() == 1U,
                  "the downgraded draw pays exactly the one interlude any other draw pays");
            check(drew_w != 0U && drew_w < 768U && drew_w >= 256U && drew_w == drew_h,
                  "the job is submitted at the largest square the card will take, never below the floor");
            // Walking to the floor would also be "drawn, not refused". What makes it the LARGEST that
            // fits is that the last ask the probe answered is exactly the card's whole budget: one step
            // more and the need is over it, which is the step the walk already took and was refused.
            check(eyes->probed_target == budget,
                  "the walk stopped at the largest canvas the card will take, not short of it");
            const auto data = outcome.response.find("data");
            check(data != outcome.response.end() && data->is_array() && !data->empty() &&
                      data->front().value("size_asked", std::string()) == "768x768" &&
                      data->front().value("size", std::string()) ==
                          std::to_string(drew_w) + "x" + std::to_string(drew_h),
                  "the answer names the canvas asked AND the canvas it drew, so nothing was traded in "
                  "silence");
            check(eyes->probes > 1U, "the size that fits was found by asking the probe again, not guessed");

            // The other half of the walk, and the half the live engine found on its own: probe() is NOT
            // exclusive. A draw already inside its interlude has the frame and KV pools unmapped, so a
            // promise read at that instant can be gigabytes better than what this job's own yield delivers
            // once the other one restores them -- and the net inside the interlude, which compares the
            // DELIVERED bytes against the same gate, refuses. Measured: a 2016x2016 edit walked down to a
            // canvas needing 15540 MiB, was promised enough, delivered 15040 with 855 free and was refused.
            // So stopping at the first promise that merely CLEARS the gate is not enough: the walk keeps
            // going while the promise does not beat it by kVramWalkSlackBytes, and remembers the largest
            // that did clear it so a tight-but-true card still gets the canvas it asked for.
            struct Seen {
                std::uint32_t w = 0U, h = 0U;
                int  probes        = 0;
                bool named_second  = false;
            };
            auto draw_with = [&](std::function<FakeRunner::Fit(std::uint64_t)> answer) {
                ImageJobStore s(8, 8ULL << 20);
                auto r      = std::make_unique<FakeRunner>();
                FakeRunner* eyes2 = r.get();
                eyes2->probe_for  = std::move(answer);
                Seen seen;
                ExecutorSeam note = [&] (const PreparedJob& job) {
                    const PreparedJobRequest& request = job.request;

                    seen.w = request.width;
                    seen.h = request.height;
                    FinishedPicture picture;
                    picture.width  = request.width;
                    picture.height = request.height;
                    picture.rgba.assign(4ULL * request.width * request.height, 0x02U);
                    for (std::size_t i = 0; i < picture.rgba.size(); i += 4U) { picture.rgba[i + 3] = 255U; }
                    return picture;
                
                };
                fake_family::reset();
                fake_family::state().seams.executor = note;
                ImageGenerationService service(make_deps(std::move(r), s, {}));
                OpenAIImagesRequest request = sample_request();
                request.images              = {payload};
                request.size_requested      = true;
                request.width               = 768U;
                request.height              = 768U;
                const auto out  = attempt([&] { return service.generate(request, 1932); });
                seen.probes     = eyes2->probes;
                const auto data = out.response.find("data");
                seen.named_second = data != out.response.end() && data->is_array() && !data->empty() &&
                                    data->front().contains("size_asked");
                return seen;
            };
            // The gate's own margin. Named here because the fake answers the promise the real probe would
            // have made; the run's own margin is pinned to this number by the run_margin check above.
            const std::uint64_t margin = 512ULL * 1024ULL * 1024ULL;
            const Seen barely = draw_with([margin](std::uint64_t target) {
                return FakeRunner::Fit{.fits = true, .freed_bytes_expected = target + margin};
            });
            check(barely.w == 768U && barely.h == 768U && barely.probes > 1 && !barely.named_second,
                  "a card that promises EXACTLY what the job needs still gets the canvas it asked for: the "
                  "walk keeps looking for room and falls back to the largest that cleared the gate");
            const Seen roomy_small = draw_with([margin, budget](std::uint64_t target) {
                // Room to spare only once the ask is small enough: that is the walk's cue to stop.
                const std::uint64_t spare = target <= budget ? 8ULL * FakeRunner::kGiB : 0ULL;
                return FakeRunner::Fit{.fits = true, .freed_bytes_expected = target + margin + spare};
            });
            check(roomy_small.w == small_side && roomy_small.h == small_side &&
                      roomy_small.probes > 1 && roomy_small.named_second,
                  "where the promise only equals the need the walk goes on down, and stops at the largest "
                  "canvas the card can both pay for and spare");

            // The refusal the live engine actually printed, and the one no pre-yield walk can prevent:
            // probe() is not exclusive, so the promise was read off a card another draw had yielded. The
            // walk therefore stopped at the ask, and the yield then handed over far less than it promised.
            // What the net inside the interlude decides on is what it was GIVEN -- and the largest canvas
            // those bytes hold is drawn THERE, in the interlude the job already opened. Measured: an edit
            // at 2016x2016 promised 18092 MiB, delivered 14400 plus 479 free, and answered 503 for a
            // picture this machine can paint.
            const std::uint64_t delivered = need_smaller + margin; // exactly what small_side costs
            const auto lier = [margin](std::uint64_t target) {
                return FakeRunner::Fit{.fits = true,
                                       .freed_bytes_expected = target + margin + 8ULL * FakeRunner::kGiB,
                                       .device_free_bytes    = 8ULL * FakeRunner::kGiB};
            };
            {
                ImageJobStore gave_store(8, 8ULL << 20);
                auto        gave_runner = std::make_unique<FakeRunner>();
                FakeRunner* gave        = gave_runner.get();
                gave->probe_for  = lier;
                gave->freed_for  = [delivered](std::uint64_t) { return delivered; };
                gave->device_free = 0ULL; // the other draw restored its pools; the card is not free at all
                std::uint32_t gave_w = 0, gave_h = 0;
                ExecutorSeam gave_watch = [&] (const PreparedJob& job) {
                    const PreparedJobRequest& request = job.request;

                    gave_w = request.width;
                    gave_h = request.height;
                    FinishedPicture picture;
                    picture.width  = request.width;
                    picture.height = request.height;
                    picture.rgba.assign(4ULL * request.width * request.height, 0x02U);
                    for (std::size_t i = 0; i < picture.rgba.size(); i += 4U) { picture.rgba[i + 3] = 255U; }
                    return picture;
                
                };
                fake_family::reset();
                fake_family::state().seams.executor = gave_watch;
                ImageGenerationService gave_service(make_deps(std::move(gave_runner), gave_store, {}));
                OpenAIImagesRequest gave_request = sample_request();
                gave_request.images         = {payload};
                gave_request.size_requested = true;
                gave_request.width          = 768U;
                gave_request.height         = 768U;
                const auto gave_out = attempt([&] { return gave_service.generate(gave_request, 1933); });
                check(!gave_out.threw,
                      "a yield that delivers a fraction of what the probe promised is not a refusal");
                check(gave->probes == 1 && gave->runs == 1,
                      "the walk took the promise at its word and the shrinking happened inside the ONE "
                      "interlude the job opened: no second yield, no retry round");
                check(gave_w == small_side && gave_h == small_side,
                      "the picture is drawn at the largest canvas the DELIVERED bytes hold, not at the "
                      "canvas a borrowed promise looked good for");
                const auto gave_data = gave_out.response.find("data");
                check(gave_data != gave_out.response.end() && gave_data->is_array() &&
                          !gave_data->empty() &&
                          gave_data->front().value("size_asked", std::string()) == "768x768" &&
                          gave_data->front().value("size", std::string()) ==
                              std::to_string(gave_w) + "x" + std::to_string(gave_h),
                      "and the answer still names both canvases: a traded picture is never traded in silence");
            }
            {
                // What the walk inside the interlude bottoms out at is still a refusal, and the honest one:
                // it quotes the bytes the yield DELIVERED, because those are the ones the client's canvas
                // was measured against. A refusal that printed the promise would send a reader to fix a
                // number that was never the problem.
                ImageJobStore tight_store(8, 8ULL << 20);
                auto        tight_runner = std::make_unique<FakeRunner>();
                FakeRunner* tight        = tight_runner.get();
                tight->probe_for  = lier;
                tight->freed_for  = [](std::uint64_t) { return 1ULL << 30; }; // 1 GiB: nothing is drawable
                const auto tight_out = attempt([&] {
                    fake_family::reset();
                    ImageGenerationService tight_service(make_deps(std::move(tight_runner), tight_store, {}));
                    OpenAIImagesRequest tight_request = sample_request();
                    tight_request.images         = {payload};
                    tight_request.size_requested = true;
                    tight_request.width          = 768U;
                    tight_request.height         = 768U;
                    return tight_service.generate(tight_request, 1934);
                });
                check(tight_out.threw && tight_out.code == "image_vram_insufficient",
                      "a card that cannot hold even the floor canvas is still refused, not looped on");
                check(tight_out.message.find("can yield 1024 MiB") != std::string::npos,
                      "the refusal names the DELIVERED bytes (1 GiB), not the 24 GiB the probe promised");
            }
        }
    }

    // The stored record tells the truth about the canvas that was drawn. The host walk settles on the
    // asked canvas because the (non-exclusive) probe promised a card another draw had yielded; the net
    // inside this job's own interlude then hands over only what 512x512 costs and steps the canvas down
    // before the first allocation. The wire then names 512x512 (data[0].size) -- but the record, written
    // by put() BEFORE the interlude, kept advertising the 768x768 it was submitted at. It must agree with
    // the picture the client actually got back.
    {
        std::vector<std::uint8_t> rgba(64U * 48U * 4, 90U);
        for (unsigned i = 0; i < 64U * 48U; ++i) rgba[4 * i + 3] = 255U;
        const std::string payload =
            base64_encode_bytes(infernix::media::encode::encode_png_rgba8(64, 48, rgba));
        const std::uint64_t margin = 512ULL * 1024ULL * 1024ULL;

        // The delivered ceiling is read from the service's OWN arithmetic, not a constant: what a
        // generous run says 512x512 costs, plus the yield's margin.
        auto need_at = [&](std::uint32_t side) {
            ImageJobStore measure_store(8, 8ULL << 20);
            auto          measure_runner = std::make_unique<FakeRunner>(); // generous: every ask fits
            FakeRunner*   measure_eyes   = measure_runner.get();
            fake_family::reset();
            ImageGenerationService measure(make_deps(std::move(measure_runner), measure_store, {}));
            OpenAIImagesRequest r = sample_request();
            r.images         = {payload};
            r.size_requested = true;
            r.width          = side;
            r.height         = side;
            (void)measure.generate(r, 1000U + side);
            return measure_eyes->probed_target;
        };
        const std::uint32_t small_side = 512U;
        const std::uint64_t delivered  = need_at(small_side) + margin;

        ImageJobStore store(8, 8ULL << 20);
        auto          runner = std::make_unique<FakeRunner>();
        FakeRunner*   eyes   = runner.get();
        // The probe promises a generous card for every ask, so the host walk settles at the 768x768 it
        // was handed -- the promise is read off a card another draw had yielded, and this job's own yield
        // delivers only what 512x512 costs (device_free 0: the other draw restored its pools).
        eyes->probe_for = [](std::uint64_t target) {
            return FakeRunner::Fit{.fits = true,
                                   .freed_bytes_expected = target + margin + 8ULL * FakeRunner::kGiB,
                                   .device_free_bytes    = 8ULL * FakeRunner::kGiB};
        };
        eyes->freed_for   = [delivered](std::uint64_t) { return delivered; };
        eyes->device_free = 0ULL;
        std::uint32_t drew_w = 0, drew_h = 0;
        ExecutorSeam watch = [&] (const PreparedJob& job) {
            const PreparedJobRequest& request = job.request;

            drew_w = request.width;
            drew_h = request.height;
            FinishedPicture picture; // the size the job was SUBMITTED at, as the real executor returns
            picture.width  = request.width;
            picture.height = request.height;
            picture.rgba.assign(4ULL * request.width * request.height, 0x02U);
            for (std::size_t i = 0; i < picture.rgba.size(); i += 4U) { picture.rgba[i + 3] = 255U; }
            return picture;
        
        };
        fake_family::reset();
        fake_family::state().seams.executor = watch;
        ImageGenerationService service(make_deps(std::move(runner), store, {}));
        OpenAIImagesRequest request = sample_request();
        request.images         = {payload};
        request.size_requested = true;
        request.width          = 768U;
        request.height         = 768U;
        const auto outcome     = attempt([&] { return service.generate(request, 1000); });
        check(!outcome.threw, "the stepped-down edit is drawn, not refused");
        const auto record = only_record(store);
        check(record != nullptr && record->state == ImageJobState::Succeeded,
              "the served edit is stored once as Succeeded");
        const std::string drawn = outcome.response["data"].front().at("size").get<std::string>();
        check(drew_w == small_side && drew_h == small_side &&
                  drawn == std::to_string(drew_w) + "x" + std::to_string(drew_h),
              "the walk stepped the picture down and the answer names the canvas it drew");
        check(record && record->request.at("width") == drew_w &&
                  record->request.at("height") == drew_h,
              "the stored record records the canvas that was drawn, not the one that was asked for");
        check(record && record->request.at("width") != 768U && record->request.at("height") != 768U,
              "and the record no longer advertises the canvas the job was submitted at");
    }

    // ---- the committed peak (Task 3) ----
    //
    // The deployed defect this closes: an admitted 2048x2048/40-step draw died 1043 s into its OWN
    // allocation -- "cudaMallocAsync (image buffer): out of memory (request 2304 MiB, image ledger live
    // 9199 MiB, peak 10351 MiB, driver free 878 of 32579 MiB)", the text Buf::alloc produces
    // (models/qwen_image/image_device_util.h:271-277) -- and the same request answered 200 in 1134 s on
    // an uncontended card. Seventeen minutes of a user's work, lost to a promise the admission made and
    // nobody kept. The two halves of the fix, both judged here:
    //
    //   * the yield is ASSERTED at interlude entry against the price of the whole job plus the margin,
    //     through the one need_at/step_down net the walk already walks -- a price that includes the job's
    //     largest single allocation, because the reservation IS one of the decode planes the ledger's vae
    //     term bills (image_device_need.h), so it is inside `need` and no second comparator is needed. A job
    //     that cannot pay for its own peak is refused with the documented 503 image_vram_insufficient BEFORE
    //     its first DiT step, and the refusal names the peak it refused on;
    //   * the pipeline TAKES that buffer before its first step (image_pipeline.cu, at the drot site), is
    //     handed the number the serve admitted -- it never recomputes it, so the bytes the client's admission
    //     paid for are the bytes taken -- and HANDS IT TO THE DECODE, whose widest stage plane is those bytes
    //     (VaeGraph::offer_peak_reservation): the job pays for the planes it writes, once.
    //
    // The lane is the CUDA module, which no host suite can compile (sources.cmake keeps it out), so the
    // two cases below run a fake lane in the executor's seat: it holds the loop's steady state and asks
    // for its largest buffer, in the order it is handed. peak_committed is what the serve gave the job to
    // take up front; 0 means the job was handed no reservation, and then the peak is asked for LAST --
    // after every step, which is the order the deployed job died in.
    {
        // The largest single allocation the lane makes at this canvas, restated independently from the
        // sites (the ledger's own derivation, with its per-site list, is pinned in
        // tests/test_image_device_need.cpp -- this is the second reading, not a copy of the first).
        const auto peak_at = [](std::uint32_t w, std::uint32_t h) {
            namespace qi = infernix::models::qwen_image;
            const qi::DiTDims dims = fixed_dims()();
            const qi::VaeTopology vae = infernix::tests::qwen_image::qwen_image_2_1_topology();
            const qi::ImageGeometry geom = qi::ImageGeometry::derive(h, w);
            const std::uint64_t d = dims.hidden, mlp = dims.intermediate, cin = dims.image_in;
            // The certified row of this file's renderer: 8 ids, 4 drop rows -> 4 kept prompt rows, no
            // reference, no negative pass (the two requests below ask for neither).
            const std::uint64_t s_max = 4ULL + geom.tokens;
            std::uint64_t peak = 0;
            const auto take = [&peak](std::uint64_t bytes) { if (bytes > peak) { peak = bytes; } };
            // The decoder's final convolution plane, at the artifact's own final_channels and the full
            // canvas (image_device_need.h's final_planes arm, image_pipeline.cu's conv_out).
            take(static_cast<std::uint64_t>(vae.final_channels) * geom.height * geom.width *
                 qi::kImageElementBytes);
            // One plane of each decode stage: vae_peak prices `planes` of them standing together, so one
            // of them is the stage's single largest allocation (image_device_need.h's stage_bytes).
            std::uint32_t sh = geom.hl, sw = geom.wl;
            take(static_cast<std::uint64_t>(vae.mid_stage.channels_out) * sh * sw *
                 qi::kImageElementBytes);
            for (const auto& stage : vae.up_stages) {
                if (stage.doubles_side) { sh *= 2U; sw *= 2U; }
                take(static_cast<std::uint64_t>(stage.channels_out) * sh * sw * qi::kImageElementBytes);
            }
            // The loop's widest single buffers: one of the sixteen sD planes, one of the three sMlp
            // planes, the evolving latent, its hidden, a text stage (image_device_need.h's
            // dit_activations and latent_and_velocity arms).
            take(s_max * d * qi::kImageElementBytes);
            take(s_max * mlp * qi::kImageElementBytes);
            take(s_max * cin * qi::kImageElementBytes);
            take(geom.tokens * d * qi::kImageElementBytes);
            take(geom.tokens * cin * qi::kImageElementBytes);
            take(4ULL * d * qi::kImageElementBytes);
            take(cin * geom.hl * geom.wl * qi::kImageElementBytes);   // d_vae, the latent the decode is handed
            // The joint rope table: drot.alloc(bits.size() * 2) over bits_of(rot) of S * 128 floats, so 2
            // bytes per float of row width (image_pipeline.cu:905 edit route, image_pipeline.cu:905
            // text-to-image route, and bits_of gives exactly one uint16_t per element at
            // image_device_util.h:55-59), at the constant the pipeline's own rope gate compares against.
            take(s_max * qi::kRopeC64HeadRowFloats * 2ULL);
            // THE JOB'S OWN WEIGHT ALLOCATIONS (whole-branch review, Important 2). These are not activation
            // planes and this restater did not know about them, which is exactly the hole the ledger had: one
            // CopyLane block slot is a SINGLE Buf of the whole streamed block plan (image_pipeline.cu's
            // CopyLane::start, the lane's own slot loop), the widest resident top-level operand is uploaded as
            // its own Buf, and one operand of the decode graph is uploaded by name the same way. All three are
            // resident_weights' bytes, billed by the inventory this file's service is configured with, and all
            // three are single allocations the reservation has to clear -- on a small canvas they ARE the peak.
            // Restated from the independent accounts, as every other take() above is: the fixture's closed form
            // for the top-level operand, the ledger's own figures for a slot and for the decode operand table.
            const qi::ResidentLedger resident =
                infernix::tests::qwen_image::shipped_resident_ledger(dims, vae);
            // The ledger's closed form and this suite's independent one are checked together, so the arm this
            // file restates and the arm admission books cannot be two lists that drifted apart.
            check(qi::dit_top_level_max_object_bytes(dims) ==
                      infernix::tests::qwen_image::expected_dit_max_top_level_object_bytes(dims),
                  "the peak's top-level weight arm is the same figure in the ledger's closed form and this "
                  "suite's independent restatement: ledger " +
                      std::to_string(qi::dit_top_level_max_object_bytes(dims)) + " bytes, fixture " +
                      std::to_string(infernix::tests::qwen_image::expected_dit_max_top_level_object_bytes(dims)) +
                      " bytes");
            take(qi::dit_top_level_max_object_bytes(dims));
            take(resident.block_slot_bytes);
            take(resident.vae_decoder_max_operand_bytes);
            return peak;
        };

        struct Lane {
            std::uint64_t peak_committed = 0; // the peak the serve handed the job to take up front
            int steps = 0;                    // DiT steps the lane executed
            int steps_before_peak = -1;       // steps the lane had run when the peak was handed to it, read on
                                              // entry to the executor: -1 = the executor was never entered
            std::string death;                // the OOM text the lane produced, empty when it survived
        };

        // The need the service's own arithmetic prices at this canvas, from a generous run (the same
        // reading the walk cases above use: never a byte count written down here).
        const auto need_at = [](std::uint32_t side) {
            ImageJobStore store(8, 8ULL << 20);
            auto runner = std::make_unique<FakeRunner>();
            FakeRunner* eyes = runner.get();
            fake_family::reset();
            ImageGenerationService service(make_deps(std::move(runner), store, {}));
            OpenAIImagesRequest request = sample_request();
            request.size_requested = true;
            request.width          = side;
            request.height         = side;
            (void)service.generate(request, 2100U + side);
            return eyes->probed_target;
        };

        constexpr std::uint64_t margin = 512ULL * 1024ULL * 1024ULL; // kInterludeMarginBytes
        const std::uint32_t side = 256U; // kVramCanvasFloorPx: no canvas left to trade for bytes
        const std::uint64_t total   = need_at(side);
        const std::uint64_t peak    = peak_at(side, side);
        check(peak > 0ULL && peak < total,
              "the job's largest single allocation is a real buffer that fits inside the whole job");

        // (A) probe() promises a card this job's yield does not deliver. The canvas is the walk's FLOOR,
        // so the net has no smaller canvas to trade the shortfall for and the honest answer is the
        // documented 503 -- and it must arrive before any step work, with the peak it refused on named.
        //
        // The shortfall is calibrated against the job's OWN priced need, one MiB under the gate the net
        // applies (need + kInterludeMarginBytes + the probe's headroom), so this case has exactly the teeth
        // the brief asked for: delete the entry assertion (the net's one comparison) and the job is handed
        // the card, runs its steps, and both checks below fail. The delivered bytes cover the committed peak
        // many times over -- the peak is one of the decode planes the ledger's vae term bills, so it is
        // inside `need` and the net prices it there; see models/qwen_image/image_device_need.h.
        {
            ImageJobStore store(8, 8ULL << 20);
            auto runner = std::make_unique<FakeRunner>();
            FakeRunner* eyes = runner.get();
            eyes->probe_answer = FakeRunner::Fit{.fits = true,
                                                 .freed_bytes_expected = total + margin + 8ULL * FakeRunner::kGiB,
                                                 .device_free_bytes    = 8ULL * FakeRunner::kGiB};
            // 1 MiB short of the gate, on the need the service itself asks the yield for.
            eyes->freed_for  = [&](std::uint64_t target_bytes) {
                return target_bytes + margin - 1ULL * FakeRunner::kMiB;
            };
            eyes->device_free = 0ULL;
            Lane lane;
            ExecutorSeam watch = [&] (const PreparedJob& job) {
                const PreparedJobRequest& request = job.request;
                const std::uint64_t predicted_peak_bytes = job.predicted_peak_bytes;

                lane.peak_committed = predicted_peak_bytes;
                if (lane.peak_committed == 0ULL) {
                    for (int i = 0; i < static_cast<int>(request.steps); ++i) { ++lane.steps; }
                    lane.steps_before_peak = lane.steps;
                    lane.death = "cudaMallocAsync (image buffer): out of memory (request " +
                                 std::to_string(peak / FakeRunner::kMiB) + " MiB, image ledger live " +
                                 std::to_string((total - peak) / FakeRunner::kMiB) + " MiB, peak " +
                                 std::to_string(total / FakeRunner::kMiB) + " MiB, driver free " +
                                 std::to_string(1024ULL) + " of 32579 MiB)";
                    throw std::runtime_error(lane.death);
                }
                lane.steps_before_peak = 0; // the peak was taken before the loop opened
                for (int i = 0; i < static_cast<int>(request.steps); ++i) { ++lane.steps; }
                return fake_picture(0x03U);
            
            };
            // lane.peak_committed is written by the executor's peak argument below: the lane reads the
            // reservation the serve handed it, and today the serve hands none, so the lane asks for its
            // largest buffer last -- after every step -- and dies there, as the deployed job did.
            fake_family::reset();
            fake_family::state().seams.executor = watch;
            ImageGenerationService service(make_deps(std::move(runner), store, {}));
            OpenAIImagesRequest request = sample_request();
            request.size_requested = true;
            request.width          = side;
            request.height         = side;
            const auto outcome = attempt([&] { return service.generate(request, 2101); });
            check(outcome.threw && outcome.status == 503 &&
                      outcome.code == "image_vram_insufficient",
                  "a yield that cannot pay for the job's own peak is a 503 image_vram_insufficient, "
                  "not a 500 from inside the lane (got status " + std::to_string(outcome.status) +
                  " code " + outcome.code + " steps " + std::to_string(lane.steps) + ")");
            check(lane.steps == 0,
                  "the refusal lands with ZERO DiT steps executed -- the step counter the lane records, "
                  "not the message, is what proves no step work began (ran " +
                  std::to_string(lane.steps) + " steps)");
            check(outcome.message.find(std::to_string(peak / FakeRunner::kMiB) + " MiB") !=
                      std::string::npos,
                  "the refusal names the job's largest single allocation (" +
                      std::to_string(peak / FakeRunner::kMiB) +
                      " MiB) among the numbers it quotes, so a reader can see what the card could not pay");
            check(eyes->runs == 1 && eyes->probes == 1,
                  "the refusal is taken in the ONE interlude the job opened, after the yield delivered");
        }

        // (B) the generous card, where the job IS served: the serve must hand the pipeline the peak its
        // own admission priced, and the lane must take it BEFORE its first step. Today the executor is
        // handed no peak at all, so the lane asks for it last -- after all 40 steps -- which is the
        // order the deployed job died in.
        {
            ImageJobStore store(8, 8ULL << 20);
            auto runner = std::make_unique<FakeRunner>(); // generous: probe 24 GiB, yield 24 GiB
            Lane lane;
            ExecutorSeam watch = [&] (const PreparedJob& job) {
                const PreparedJobRequest& request = job.request;
                const std::uint64_t predicted_peak_bytes = job.predicted_peak_bytes;

                lane.peak_committed = predicted_peak_bytes;
                // Measured, not asserted by fiat (fix round 2, Open 3): the executor IS the lane, and the
                // reservation arrives as a parameter of THIS call, so the step counter read on entry is the
                // counter at the moment the peak is handed to the lane. What this proves is the serve-side
                // order -- the bytes reach the lane on the call that opens its loop, with no step of that loop
                // yet run. The order INSIDE the lane (the reservation's alloc at image_pipeline.cu:882,
                // before the loop's allocations at image_pipeline.cu:983-1046) is a card-side fact this
                // fake cannot measure: it
                // is the CUDA cert's claim check (last_peak_claim, tests/models/qwen_image/
                // test_image_need_ledger_real.cu), which Task 5's free-card window runs.
                lane.steps_before_peak = lane.steps;
                if (lane.peak_committed == 0ULL) {
                    for (int i = 0; i < static_cast<int>(request.steps); ++i) { ++lane.steps; }
                    lane.death = "cudaMallocAsync (image buffer): out of memory (request " +
                                 std::to_string(peak / FakeRunner::kMiB) + " MiB, image ledger live " +
                                 std::to_string((total - peak) / FakeRunner::kMiB) + " MiB, peak " +
                                 std::to_string(total / FakeRunner::kMiB) + " MiB, driver free " +
                                 std::to_string(24ULL * 1024ULL) + " of 32579 MiB)";
                    throw std::runtime_error(lane.death);
                }
                for (int i = 0; i < static_cast<int>(request.steps); ++i) { ++lane.steps; }
                FinishedPicture picture;
                picture.width  = request.width;
                picture.height = request.height;
                picture.rgba.assign(4ULL * request.width * request.height, 0x03U);
                for (std::size_t i = 0; i < picture.rgba.size(); i += 4U) { picture.rgba[i + 3] = 255U; }
                return picture;
            
            };
            fake_family::reset();
            fake_family::state().seams.executor = watch;
            ImageGenerationService service(make_deps(std::move(runner), store, {}));
            OpenAIImagesRequest request = sample_request();
            request.size_requested = true;
            request.width          = side;
            request.height         = side;
            request.steps          = 40; // the deployed row's step count
            const auto outcome = attempt([&] { return service.generate(request, 2102); });
            check(!outcome.threw,
                  "the served draw stays served (status " + std::to_string(outcome.status) +
                      " code " + outcome.code + " " + lane.death + ")");
            check(lane.peak_committed == peak,
                  "the job is handed the peak its own admission priced: " +
                      std::to_string(peak / FakeRunner::kMiB) + " MiB, got " +
                      std::to_string(lane.peak_committed / FakeRunner::kMiB) + " MiB");
            // What this pair proves, stated as it is measured: the counter is read on ENTRY to the executor,
            // which is the call the serve makes with the reservation as an argument. It is the serve-side order
            // -- the admission's bytes reach the lane before any step of its loop runs -- and the loop is
            // intact. The order INSIDE the pipeline, where the reservation is allocated beside the rope table
            // and before the loop's own buffers, is a card-side fact: the CUDA cert's claim check is its pin
            // (tests/models/qwen_image/test_image_need_ledger_real.cu, last_peak_claim; Task 5's window).
            check(lane.steps_before_peak == 0 && lane.steps == 40,
                  "the reservation reaches the lane on the call that opens its loop, with ZERO steps of that "
                  "loop already run, and the loop still runs all 40 of them (steps at the handover: " +
                  std::to_string(lane.steps_before_peak) + ", steps: " + std::to_string(lane.steps) + ")");
        }
    }

    // True CFG: with true_cfg_scale above 1 the negative prompt goes through the same embeds provider
    // and arrives at the executor; without it the executor gets no negative embeds and the (empty)
    // negative prompt never reaches the text tower.
    {
        std::vector<std::string> asked;
        EmbedsSeam recording = [&](const RenderedPrompt& rendered) {
            asked.push_back(rendered.rendered);
            return std::vector<std::uint16_t>(8U, 7U);
        };
        std::size_t neg_size = 0;
        double      seen_scale = 0.0;
        // The rows the family's forward answered with travel on the job it prepared: the negative lane is
        // empty exactly when the request asked for no guidance, because the family never renders (and so
        // never forwards) a negative prompt at true_cfg_scale 1.
        ExecutorSeam capture = [&](const PreparedJob& job) -> FinishedPicture {
            const PreparedJobRequest& request = job.request;
            neg_size   = request.negative_prompt_embeds.size();
            seen_scale = request.cfg_scale;
            return fake_picture(0x01U);
        };

        ImageJobStore store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.embeds = recording;
        fake_family::state().seams.executor = capture;
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::make_unique<FakeRunner>(), store, {}));
        OpenAIImagesRequest steered     = sample_request();
        steered.true_cfg_scale          = 3.5;
        steered.negative_prompt         = "blurry, low quality";
        service.generate(steered, 1000);
        check(neg_size == 8U && seen_scale == 3.5, "true_cfg_scale 3.5 -> negative embeds at executor");
        // Both prompts go through the tower exactly once; which one first is not part of the contract.
        const bool asked_prompt    = std::find(asked.begin(), asked.end(), "a lighthouse at dusk") !=
                                     asked.end();
        const bool asked_negative =
            std::find(asked.begin(), asked.end(), "blurry, low quality") != asked.end();
        check(asked.size() == 2U && asked_prompt && asked_negative,
              "both prompts pass the embeds provider exactly once");

        asked.clear();
        neg_size = 1;
        service.generate(sample_request(), 1000);
        check(neg_size == 0U && asked.size() == 1U,
              "true_cfg_scale 1 -> no negative embeds and no empty-prompt embeds");
    }

    {
        // Every generated image is also collected in an `images` directory under the working directory,
        // named after the stored job id (img-<created>-<sequence>), which is the served picture itself.
        EmbedsSeam embeds = [](const RenderedPrompt&) { return std::vector<std::uint16_t>(4U, 9U); };
        const FinishedPicture picture = fake_picture(0x89U);
        ExecutorSeam writer = [&] (const PreparedJob& job) -> FinishedPicture {

            return picture;
        
        };
        ImageJobStore store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.embeds = embeds;
        fake_family::state().seams.executor = writer;
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::make_unique<FakeRunner>(), store, {}));

        const std::filesystem::path saved =
            std::filesystem::current_path() / "images" / "img-2000-1.png";
        std::filesystem::remove(saved);
        service.generate(sample_request(), 2000);

        std::vector<std::uint8_t> on_disk;
        if (std::filesystem::exists(saved)) {
            std::ifstream input(saved, std::ios::binary);
            on_disk.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
        }
        check(on_disk == expected_png(picture),
              "generated image is written to images/<job id>.png in the cwd");
        std::filesystem::remove(saved);
    }

    // response_format url: the response carries an address on this process, and the id inside it is the
    // collection file on disk, so the delivered link resolves without the response payload.
    {
        const FinishedPicture picture = fake_picture(0x0DU);
        ExecutorSeam writer = [&] (const PreparedJob& job) -> FinishedPicture {

            return picture;
        
        };
        ImageJobStore store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.executor = writer;
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::make_unique<FakeRunner>(), store, {}));

        OpenAIImagesRequest request = sample_request();
        request.response_format     = ImageResponseFormat::Url;
        const auto response = service.generate(request, 3000, "http://127.0.0.1:8080/v1/images/");

        const std::string base = "http://127.0.0.1:8080/v1/images/";
        const std::string url  = response["data"][0]["url"].get<std::string>();
        check(url == base + "img-3000-1", "url delivery is the base plus the job id");
        check(!response["data"][0].contains("b64_json"), "url delivery carries no inline payload");

        const std::filesystem::path file = generated_image_path(url.substr(base.size()));
        check(file.filename().string() == "img-3000-1.png",
              "the id in the delivered url is the collection name");
        std::vector<std::uint8_t> on_disk;
        if (std::filesystem::exists(file)) {
            std::ifstream input(file, std::ios::binary);
            on_disk.assign(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
        }
        check(on_disk == expected_png(picture), "the delivered id resolves to the picture on disk");
        check(generated_image_path("generations").empty() &&
                  generated_image_path("img-3000-1/../x").empty() &&
                  generated_image_path("").empty(),
              "an id that is not an artifact id names no file at all");

        const auto record = store.size() == 1U ? store.get("img-3000-1") : nullptr;
        check(record != nullptr && record->state == ImageJobState::Succeeded &&
                  record->response["data"][0]["url"].get<std::string>() == url,
              "url delivery stores the response the client actually received");
        std::filesystem::remove(file);
    }

    // The job's live progress: the executor advances the shared state the record carries, the
    // service names the newest job's state for the streaming handlers' ticker, and a watchdog-
    // flagged job fails terminally with the pipeline's stall message.
    {
        // The progress handle is an argument of the family's EXECUTE step, so the case that drives the
        // job's progress replaces that step: same handle, same moment inside the yield.
        ExecuteSeam stepping = [](const PreparedJob&, void*,
                                  const std::shared_ptr<ImageJobProgress>& progress)
            -> std::expected<FinishedPicture, FinishedJobFailure> {
            progress->advance(24);
            progress->advance(97);
            return fake_picture(0x01U);
        };
        ImageJobStore store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.execute = stepping;
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService service(make_deps(std::make_unique<FakeRunner>(), store, {}));
        (void)service.generate(sample_request(), 4000);
        const auto live = service.last_job_progress();
        check(live != nullptr && live->percent.load() == 100,
              "the service names the newest job's progress, and it reads 100 once the job is done");
        const auto record = store.get("img-4000-1");
        check(record != nullptr && record->progress == live && live->percent.load() == 100,
              "the stored record carries the job's own shared progress state, not a copy");

        // The stall flag and the refusal it produces, from inside the step that owns the progress handle.
        ExecuteSeam stalled = [](const PreparedJob&, void*,
                                 const std::shared_ptr<ImageJobProgress>& progress)
            -> std::expected<FinishedPicture, FinishedJobFailure> {
            progress->stalled = true;
            if (!progress->advance(50)) {
                throw std::runtime_error("image job: stalled, flagged by the serving watchdog");
            }
            return fake_picture(0x01U);
        };
        ImageJobStore stalled_store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.execute = stalled;
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService stalled_service(make_deps(std::make_unique<FakeRunner>(), stalled_store, {}));
        bool threw = false;
        try {
            (void)stalled_service.generate(sample_request(), 5000);
        } catch (const ApiException& error) {
            threw = error.error().code == "image_generation_failed";
        }
        const auto failed = stalled_store.get("img-5000-1");
        check(threw && failed != nullptr && failed->state == ImageJobState::Failed &&
                  failed->error["message"].get<std::string>().find("stalled") != std::string::npos,
              "a watchdog-flagged job fails terminally with its stall message");

        // The status object the GET route serves for stored jobs (the route's own wiring is the
        // same call; this is its single authority).
        const auto succeeded_status = service.job_status_json("img-4000-1");
        check(succeeded_status != nullptr &&
                  succeeded_status["status"].get<std::string>() == "succeeded" &&
                  succeeded_status["progress_percent"].get<int>() == 100,
              "a succeeded job's status object is its stored terminal state at 100");
        const auto failed_status = stalled_service.job_status_json("img-5000-1");
        check(failed_status != nullptr && failed_status["status"].get<std::string>() == "failed",
              "a failed job's status object carries its failed state");
        check(service.job_status_json("img-9999-9").is_null(),
              "an unknown id names no status object (the route must still 404)");
        const auto stall_percent = failed->progress->percent.load();
        check(stall_percent == 50, "the failed job's stored percent is the last step it reported");
        const auto failed_status_percent = failed_status["progress_percent"].get<int>();
        check(failed_status_percent == stall_percent,
              "the status object's percent reads the job's live shared state");
    }

    // The producer half of that flag, on the serving side: the HeartbeatTicker's own thread. A draw whose
    // step reporting stops is flagged by the ticker that keeps the chat stream alive while the handler sits
    // inside the draw. The ticker is the ONLY writer of `stalled` (serve/image_job_progress.h): with no
    // ticker the flag has no writer at all, the step boundary above can never refuse, and a wedged draw
    // holds the interlude's VRAM with nobody observing it (docs/maintainer/image-integration-points.md).
    // The wedge is scripted in the execute seam -- the step that owns the progress handle -- so no card is
    // asked for anything, and the two doors the streaming handlers hand the lane (chat_image_progress_note,
    // chat_image_watch_progress) are this ticker's arguments, exactly as the handlers pass them.
    //
    // The production change each case fails on:
    //   - delete the stall block from HeartbeatTicker::run() (the elapsed test and `stalled.store(true)`):
    //     case one never sees a flag, its step gate never refuses, and the wedged job is released and
    //     succeeds, which is the dead watchdog this suite exists to keep alive;
    //   - delete the `armed` guard beside it: case two's job, which never entered its DiT loop, is killed
    //     for a span whose silence is a weight upload (the false positive job_progress.h warns about);
    //   - stop re-stamping the clock on a step (ImageJobProgress::advance): case three's job is killed for
    //     being slow, which is the failure the 2026-11-01 keepalive taskkill came out of.
    {
        struct TickerRun {
            bool flagged_by_ticker = false;  // the watchdog's own thread raised the flag
            bool step_gate_refused = false;  // the pipeline's step boundary refused the job
            bool job_failed        = false;  // it ended Failed, on the stall message
            std::size_t beats = 0;           // what the ticker put on the wire
            std::string first_beat;
            std::string note;                // the lane's own progress comment
        };
        enum class Wedge { Armed, NeverArmed, Advancing };

        const auto drive = [&](Wedge mode, std::chrono::milliseconds stall_bound,
                               std::chrono::milliseconds patience,
                               const std::filesystem::path& log_path) -> TickerRun {
            std::atomic<bool> released{false};
            std::atomic<bool> reporting{false};
            std::atomic<bool> step_gate_refused{false};
            std::shared_ptr<ImageJobProgress> job_progress;

            ExecuteSeam seam = [&](const PreparedJob&, void*,
                                   const std::shared_ptr<ImageJobProgress>& progress)
                -> std::expected<FinishedPicture, FinishedJobFailure> {
                job_progress = progress;
                if (mode != Wedge::NeverArmed) { progress->arm(); }  // the DiT loop opened the window
                (void)progress->advance(10);
                reporting.store(true, std::memory_order_release);
                if (mode == Wedge::Advancing) {
                    for (int step = 0; step < 40 && !released.load(std::memory_order_acquire); ++step) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                        (void)progress->advance(10 + step * 2);  // every step is liveness
                    }
                } else {
                    // The wedge: the loop stops reporting and stays inside the draw until the watchdog
                    // acts -- or, bounded, until this case gives up on it, so a dead watchdog fails the
                    // suite instead of hanging it.
                    for (int tick = 0;
                         tick < 5000 && !released.load(std::memory_order_acquire); ++tick) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    }
                }
                // image_pipeline.cu's step lambda, in its exact condition: the loop leaves the draw at
                // its next step boundary once the watchdog flagged it, and nowhere else.
                if (!progress->advance(20)) {
                    step_gate_refused.store(true, std::memory_order_release);
                    throw std::runtime_error("image job: stalled, flagged by the serving watchdog");
                }
                return fake_picture(0x01U);
            };

            ImageJobStore store(8, 1 << 20);
            fake_family::reset();
            fake_family::state().seams.execute               = seam;
            fake_family::state().seams.vision                = nullptr;
            fake_family::state().seams.reference_renderer    = nullptr;
            ImageGenerationService service(make_deps(std::make_unique<FakeRunner>(), store, {}));
            const ServeOptions options;
            JsonlRequestLog request_log(log_path.string());
            ImageModule module(service, options, request_log);

            std::thread worker([&] {
                try { (void)service.generate(sample_request(), 7000); }
                catch (const std::exception&) {}
            });
            for (int tick = 0; tick < 5000 && !reporting.load(std::memory_order_acquire); ++tick) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }

            // The ticker beats a sink this case owns: while the handler sits inside the draw these bytes
            // are the stream's only traffic, and they are the lane's progress comment.
            std::mutex writes_mutex;
            std::vector<std::string> writes;
            httplib::DataSink sink;
            sink.write = [&](const char* data, std::size_t size) {
                const std::lock_guard lock(writes_mutex);
                writes.emplace_back(data, size);
                return true;
            };
            sink.is_writable = [] { return true; };
            std::atomic<bool> cancelled{false};
            SseTransport transport(sink, cancelled, std::chrono::milliseconds(2));

            TickerRun out;
            {
                const HeartbeatTicker ticker(
                    transport, [&module] { return chat_image_progress_note(&module); },
                    [&module] { return chat_image_watch_progress(&module); }, stall_bound);
                const auto deadline = std::chrono::steady_clock::now() + patience;
                while (std::chrono::steady_clock::now() < deadline) {
                    if (job_progress != nullptr &&
                        job_progress->stalled.load(std::memory_order_relaxed)) {
                        break;
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                }
                out.flagged_by_ticker = job_progress != nullptr &&
                                       job_progress->stalled.load(std::memory_order_relaxed);
                out.note = chat_image_progress_note(&module);
                const std::lock_guard lock(writes_mutex);
                out.beats      = writes.size();
                out.first_beat = writes.empty() ? std::string() : writes.front();
            }  // ~HeartbeatTicker stops and joins the ticker, before the sink it writes goes away
            released.store(true, std::memory_order_release);
            worker.join();
            out.step_gate_refused = step_gate_refused.load(std::memory_order_acquire);
            const auto record = store.get("img-7000-1");
            out.job_failed    = record != nullptr && record->state == ImageJobState::Failed &&
                             record->error["message"].get<std::string>().find("stalled") !=
                                 std::string::npos;
            return out;
        };

        std::error_code ignored;
        const auto log_for = [&](const char* name) {
            const std::filesystem::path path = std::filesystem::temp_directory_path() / name;
            std::filesystem::remove(path, ignored);
            return path;
        };

        const auto armed = drive(Wedge::Armed, std::chrono::milliseconds(20), std::chrono::seconds(2),
                                 log_for("infernix_t17f1_watchdog_armed.jsonl"));
        check(armed.flagged_by_ticker && armed.step_gate_refused && armed.job_failed,
              "the serving watchdog's ticker flagged the draw that stopped reporting, the pipeline refused "
              "it at its next step, and it ended Failed on the stall message");
        check(armed.beats >= 1 && armed.first_beat == armed.note && armed.note == ": image 10%\n\n",
              "the ticker wrote the lane's own progress comment while the handler sat inside the draw: it "
              "is the stream's traffic, and it replaces the standard beat instead of joining it");

        const auto cold = drive(Wedge::NeverArmed, std::chrono::milliseconds(20),
                                std::chrono::milliseconds(300),
                                log_for("infernix_t17f1_watchdog_cold.jsonl"));
        check(!cold.flagged_by_ticker,
              "the watchdog measured nothing of the job that never opened its stall window: a draw that "
              "has not reached its DiT loop is a weight upload, not a wedge (job_progress.h's `armed` "
              "gate)");

        const auto slow = drive(Wedge::Advancing, std::chrono::milliseconds(50),
                                std::chrono::milliseconds(400),
                                log_for("infernix_t17f1_watchdog_slow.jsonl"));
        check(!slow.flagged_by_ticker && slow.beats >= 1,
              "the watchdog left the draw that kept reporting alone and kept the stream alive: it "
              "measures a stopped clock, not a slow one, and a flagged job is a job the pipeline throws "
              "at");

        for (const char* name :
             {"infernix_t17f1_watchdog_armed.jsonl", "infernix_t17f1_watchdog_cold.jsonl",
              "infernix_t17f1_watchdog_slow.jsonl"}) {
            std::filesystem::remove(std::filesystem::temp_directory_path() / name, ignored);
        }
    }

    // Generated-image retention. The sweep is the only thing that ever removes a picture, so what it
    // keeps and what it deletes is the promise a delivered URL rests on: a file older than the
    // retention whose job has ended is gone, a fresh one and one an unfinished job still owns are not,
    // and a file this route never drew is not the route's to touch.
    {
        ImageJobStore store(8, 1 << 20);
        const std::filesystem::path directory = std::filesystem::current_path() / "images";
        std::filesystem::create_directories(directory);
        const std::chrono::seconds retention{14 * 24 * 60 * 60};
        const auto now        = std::chrono::system_clock::now();

        auto draw = [&](const std::string& id, std::chrono::seconds old) {
            const std::filesystem::path file = generated_image_path(id);
            {
                std::ofstream out(file, std::ios::binary | std::ios::trunc);
                out << "picture-bytes";
            }
            std::filesystem::last_write_time(file, std::chrono::file_clock::now() - old);
        };
        auto succeed = [&](const std::string& id, std::int64_t stamp) {
            StoredImageJob job;
            job.id = id;
            store.put(job);
            (void)store.advance(id, {ImageJobState::WaitingForFrontier, stamp});
            (void)store.advance(id, {ImageJobState::Running, stamp});
            (void)store.advance(id, {ImageJobState::Restoring, stamp});
            (void)store.advance(id, {ImageJobState::Succeeded, stamp});
        };

        draw("img-10-1", std::chrono::days(20));
        succeed("img-10-1", 10);
        draw("img-11-1", std::chrono::days(1));
        draw("img-12-1", std::chrono::days(20));   // terminal record missing: aged out long ago
        draw("img-13-1", std::chrono::days(20));
        {
            StoredImageJob running;
            running.id = "img-13-1";
            store.put(running);
            (void)store.advance("img-13-1", {ImageJobState::WaitingForFrontier, 1});
            (void)store.advance("img-13-1", {ImageJobState::Running, 1});
        }
        // Two things the sweep must not decide about: a name that is not an artifact id, and a file
        // that merely shares the directory.
        { std::ofstream other(directory / "notes.txt", std::ios::trunc); other << "not a picture"; }
        { std::ofstream shape(directory / "img-not-an-id.png", std::ios::binary | std::ios::trunc);
          shape << "wrong shape"; }
        std::filesystem::last_write_time(directory / "notes.txt",
                                         std::chrono::file_clock::now() - std::chrono::days(60));
        std::filesystem::last_write_time(directory / "img-not-an-id.png",
                                         std::chrono::file_clock::now() - std::chrono::days(60));

        const ImageRetentionResult first = sweep_generated_images(store, retention, now);
        check(first.files == 2 && first.bytes == 2 * 13,
              "the sweep took exactly the two pictures past their retention");
        check(!std::filesystem::exists(generated_image_path("img-10-1")),
              "a terminal job older than its retention lost its file");
        check(store.get("img-10-1") == nullptr && store.get("img-13-1") != nullptr,
              "a swept picture loses its record too, so its URL answers 404 instead of a status "
              "object forever, while the job still protecting its picture keeps both");
        check(std::filesystem::exists(generated_image_path("img-11-1")),
              "a picture inside its retention keeps its file, so its URL still answers");
        check(!std::filesystem::exists(generated_image_path("img-12-1")),
              "a picture no job record names any more is swept once past its retention");
        check(std::filesystem::exists(generated_image_path("img-13-1")),
              "a picture a job that has not ended still owns is never swept out from under it");
        check(std::filesystem::exists(directory / "notes.txt") &&
                  std::filesystem::exists(directory / "img-not-an-id.png"),
              "files this route never drew stay exactly where they are, id-shaped name or not");

        // Retention off: the server that asked to keep everything keeps everything.
        const ImageRetentionResult off = sweep_generated_images(store, std::chrono::seconds::zero(),
                                                                now + std::chrono::days(365));
        check(off.files == 0 && std::filesystem::exists(generated_image_path("img-11-1")),
              "retention 0 removes nothing, however old the pictures are");

        // A second pass over what survives finds nothing left to do (no double counting, no churn).
        check(sweep_generated_images(store, retention, now).files == 0,
              "a second sweep of the same directory removes nothing more");

        // And no directory at all -- the state before this server drew its first picture -- is a
        // no-op, not a throw. Everything the earlier checks left in the collection is emptied out
        // first, since that is exactly what the end of this test does to it anyway.
        std::error_code unused;
        for (const auto& entry : std::filesystem::directory_iterator(directory)) {
            if (entry.is_regular_file()) { std::filesystem::remove(entry.path(), unused); }
        }
        std::filesystem::remove(directory, unused);
        check(!std::filesystem::exists(directory) &&
                  sweep_generated_images(store, retention, now).files == 0,
              "a missing images directory is an ordinary empty sweep");
    }

    // The joint sequence is admitted on the host, before the probe: a request whose rendered prompt and
    // canvas cannot be assembled is a 400 that names its own numbers, not a job that yields the card and
    // then dies inside the attention Op with a 500. 2048x2048 is 16384 target tokens, so 4096 prompt
    // rows sit exactly on the 20480 ceiling (admitted) and 4097 is the first refusal.
    //
    // The service admits on the FAMILY's joint_max_tokens and counts a canvas on the family's downscale,
    // so both boundary row counts are computed from that contract here rather than written down: the
    // admitted prompt is the ceiling less exactly what the asked canvas costs, and the first refusal is
    // one row more. For the shipped family that is the 4096/4097 the deployed engine produced.
    {
        const std::size_t downscale = qwen_constants().spatial_downscale;
        const std::size_t asked_canvas_tokens = (2048U / downscale) * (2048U / downscale);
        const std::size_t ceiling_rows        = qwen_constants().joint_max_tokens - asked_canvas_tokens;
        // The smallest canvas the snap can produce is one grid step on a side, and a prompt that leaves
        // the target one token short of it cannot be carried by any canvas.
        const std::size_t grid_step_tokens =
            (image_latent_grid_px(qwen_constants().spatial_downscale) / downscale) *
            (image_latent_grid_px(qwen_constants().spatial_downscale) / downscale);
        const std::size_t hopeless_rows = qwen_constants().joint_max_tokens - grid_step_tokens + 1U;
        const auto rows_renderer = [](std::size_t rows) {
            return [rows](const std::string&) {
                RenderedPrompt rendered;
                rendered.ids       = std::vector<int>(rows, 1);
                rendered.drop_rows = 0;
                return rendered;
            };
        };
        const auto big_canvas = [] {
            OpenAIImagesRequest request = sample_request();
            request.width  = 2048U;
            request.height = 2048U;
            return request;
        };
        ImageJobStore store(8, 1 << 20);
        auto at_ceiling = std::make_unique<FakeRunner>();
        FakeRunner& ceiling_runner = *at_ceiling;
        fake_family::reset();
        fake_family::state().seams.renderer = rows_renderer(ceiling_rows);
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService at_limit(make_deps(std::move(at_ceiling), store, {}));
        check(!attempt([&] { return at_limit.generate(big_canvas(), 1000); }).threw,
              "a joint sequence of exactly the ceiling is served");
        check(ceiling_runner.probes == 1, "the admitted request reached the probe");

        ImageJobStore refused_store(8, 1 << 20);
        auto over = std::make_unique<FakeRunner>();
        FakeRunner& over_runner = *over;
        fake_family::reset();
        fake_family::state().seams.renderer = rows_renderer(ceiling_rows + 1U);
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService past_limit(make_deps(std::move(over), refused_store, {}));
        const auto outcome = attempt([&] { return past_limit.generate(big_canvas(), 1000); });
        check(outcome.threw && outcome.status == 400 && outcome.code == "image_prompt_too_long",
              "one row past the ceiling is a 400 image_prompt_too_long");
        check(over_runner.probes == 0 && refused_store.size() == 0U,
              "the refusal never probes the device and stores no job");

        // Naming the numbers is not enough to act on. Measured on the deployed engine: an edit asked
        // for 2048x2048, was refused five rounds running with a message quoting both counts and no
        // size, and only on the sixth did the model settle on 1536 by itself. The ceiling less this
        // request's fixed 4097 rows leaves 16383 target tokens -- one short of the 16384 a 2048x2048
        // costs -- so the honest answer is the asked canvas with its longer side stepped down one 32
        // grid step, and the message has to say that instead of "a smaller size".
        check(outcome.message.find("2016x2048 fits") != std::string::npos,
              "the refusal names the largest canvas that fits this prompt");
        check(outcome.message.find("2048x2048") == std::string::npos,
              "and never offers back the canvas it just refused");

        // When the rows alone overflow the ceiling, no canvas helps and "a smaller size" is a lie that
        // costs the caller another round. hopeless_rows is that prompt: the family's ceiling less one
        // token of what its smallest canvas costs, so the target is left with 3 of the 4 a 32x32 needs.
        ImageJobStore hopeless_store(8, 1 << 20);
        fake_family::reset();
        fake_family::state().seams.renderer = rows_renderer(hopeless_rows);
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService hopeless(make_deps(std::make_unique<FakeRunner>(), hopeless_store, {}));
        const auto hopeless_outcome = attempt([&] { return hopeless.generate(big_canvas(), 1000); });
        check(hopeless_outcome.threw && hopeless_outcome.code == "image_prompt_too_long" &&
                  hopeless_outcome.message.find("no canvas fits") != std::string::npos &&
                  hopeless_outcome.message.find("only a shorter prompt works") != std::string::npos,
              "a prompt no canvas can carry is refused as one only shortening fixes");
    }

    // The two arms a family's answer can hand the admission that are the lane's own 500s, one case each:
    // a job need() refuses to price, and an arm the parser accepted that the family's prepare refuses.
    // Both answer before the probe and before the store, because a job with no price is a job that
    // reserves nothing and a job the family will not build is a job that never existed.
    {
        ImageJobStore store(8, 1 << 20);
        auto runner = std::make_unique<FakeRunner>();
        FakeRunner& unpriceable_runner = *runner;
        fake_family::reset();
        fake_family::state().seams.price_nothing = true;
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService unpriceable(make_deps(std::move(runner), store, {}));
        const auto outcome = attempt([&] { return unpriceable.generate(sample_request(), 1000); });
        check(outcome.threw && outcome.status == 500 &&
                  outcome.code == "image_need_unpriceable" && outcome.param == "image",
              "a family that prices the job at zero bytes -> 500 image_need_unpriceable on the image field");
        check(outcome.message.find("zero bytes") != std::string::npos,
              "the answer says the job could not be sized, which is what the caller can act on");
        check(unpriceable_runner.probes == 0 && store.size() == 0U,
              "an unpriceable job is refused at the admission: no probe, no stored job");
    }
    {
        ImageJobStore store(8, 1 << 20);
        auto runner = std::make_unique<FakeRunner>();
        FakeRunner& unservable_runner = *runner;
        fake_family::reset();
        fake_family::state().seams.refuse_prepare = infernix::image::PreparedJobFailure{
            PrepareRefusal::Request, "this family cannot build a 64x64 canvas"};
        fake_family::state().seams.vision = nullptr;
        fake_family::state().seams.reference_renderer = nullptr;
        ImageGenerationService unservable(make_deps(std::move(runner), store, {}));
        const auto outcome = attempt([&] { return unservable.generate(sample_request(), 1000); });
        check(outcome.threw && outcome.status == 500 &&
                  outcome.code == "image_request_unservable" && outcome.param == "image",
              "a prepare refusal the parser let through -> 500 image_request_unservable, not a 400");
        check(outcome.message.find("this family cannot build a 64x64 canvas") != std::string::npos,
              "the family's words say WHICH arm the admission missed, and the code is not the words");
        check(unservable_runner.probes == 0 && store.size() == 0U,
              "a job the family will not build is refused at the admission: no probe, no stored job");
    }

    // The four-channel composition the reference does: alpha is the VAE's fourth decoded plane, not a
    // constant 255. The tie case (a channel of exactly 0 -> 127.5) is in here because it is the only
    // value where the rounding rule could be seen to differ from numpy's.
    {
        constexpr std::size_t kPixels = 6ULL;
        std::vector<float> channels(4ULL * kPixels);
        for (std::size_t i = 0; i < kPixels; ++i) {
            channels[0 * kPixels + i] = -1.0F; // red   -> 0
            channels[1 * kPixels + i] =  1.0F; // green -> 255
            channels[2 * kPixels + i] =  0.0F; // blue  -> 128
            channels[3 * kPixels + i] = -0.5F; // alpha -> 64
        }
        const std::vector<std::uint8_t> rgba = rgba_from_generated_channels(channels, 3U, 2U);
        bool pixels_ok = rgba.size() == 4ULL * kPixels;
        for (std::size_t i = 0; i < kPixels && pixels_ok; ++i) {
            pixels_ok = rgba[4 * i + 0] == 0U && rgba[4 * i + 1] == 255U &&
                        rgba[4 * i + 2] == 128U && rgba[4 * i + 3] == 64U;
        }
        check(pixels_ok, "all four planes map through the reference's denormalize-round, alpha included");
        check(rgba_from_generated_channels(std::vector<float>(4ULL * 4, 1.0F), 2U, 2U) ==
                  std::vector<std::uint8_t>(4ULL * 4, 255U),
              "an opaque decode still comes back opaque");
        bool refused = false;
        try {
            (void)rgba_from_generated_channels(std::vector<float>(3ULL * 4, 0.0F), 2U, 2U);
        } catch (const std::runtime_error&) {
            refused = true;
        }
        check(refused, "a plane that is not the VAE's four channels is refused, not read past its end");
    }

    // Every check that reached a job wrote its picture into the working directory; leave nothing behind.
    if (const std::filesystem::path directory = std::filesystem::current_path() / "images";
        std::filesystem::is_directory(directory)) {
        for (const auto& entry : std::filesystem::directory_iterator(directory)) {
            const std::string name = entry.path().filename().string();
            if (entry.is_regular_file() && name.rfind("img-", 0) == 0 && entry.path().extension() == ".png") {
                std::filesystem::remove(entry.path());
            }
        }
        std::error_code unused;
        std::filesystem::remove(directory, unused);
    }

    std::cout << (failures == 0 ? "IMAGE_GENERATION_SERVICE_TEST: PASS"
                                : "IMAGE_GENERATION_SERVICE_TEST: FAIL")
              << " (" << (failures == 0 ? "all" : std::to_string(failures) + " failed") << ")\n";
    return failures == 0 ? 0 : 1;
}

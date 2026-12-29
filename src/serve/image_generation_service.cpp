#include "serve/image_generation_service.h"

// The picture itself is the family's (infernix::image::ImageFamily's prepare, need and execute, named by
// the reference in Dependencies): what a job is conditioned on, what it costs and what it draws. What this
// file compiles against of the image layer is therefore the shared value types and the ONE picture mapping
// the route's suite pins -- and no model, artifact, tokenizer, tower, VAE, DiT or device header, which is
// the same rule the header states and the reason this file has no models/ include at all: a serving file
// that names a model is a second family-resolution site, and the lane has exactly one.
#include "infernix/image/job_helpers.h"

#include "media/decode/decode.h"
#include "media/encode/png_encode.h"

#include <spdlog/logger.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <utility>

namespace infernix::serve {

namespace md = media::decode;

namespace {

namespace img = infernix::image;

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;

// The free VRAM an image job leaves below what it takes. A yield that lands a hair short of the job's
// need is the failure mode that hurts: the allocation throws inside the interlude, and (depending on
// where) the restoration is the thing that fails. Half a GiB is the price of not finding out.
constexpr std::uint64_t kInterludeMarginBytes = 512ULL * kMiB;

// What the prompt enhancer is promised before it is asked to load: measured, not estimated. One real
// rewrite of the 5118-token kingfisher edit -- load, vision tower, prefill, 2473 tokens of thinking
// -- costs 19564 MiB above an idle card on this machine, of which 17947 MiB is the checkpoint's BF16
// weights, and the high-water mark the worker's own allocator reports for it is 19042 MiB reserved
// (image-edit/_p10_resident.json, worker_cost_mib and torch_peak_reserved_mib). The number below is
// that peak, so the promise the fit check makes -- this constant plus kInterludeMarginBytes plus the
// engine's headroom -- comes to the measured peak plus half a GiB, and the fit check still keeps its
// own margin on top: an allocation that lands a hair short is discovered here, not inside the worker.
// The constant used to be 20 GiB, which is 1438 MiB above the measured peak, and that excess is what
// made `prompt_enhance: "auto"` refuse itself: a request with 16000 MiB of yield and 4988 MiB already
// free had 20988 MiB against a floor of 20480 + 512 + headroom and skipped the rewriter by a few MiB,
// so the advertised auto never rewrote anything with the chat model resident. Over-reserving stays the
// safe direction -- a refused enhancer is a skip for auto and a 503 naming the numbers for true, while
// an under-reserved one allocates inside its own process while the resident LLM is quiesced and the
// shortage is discovered by whatever touches the card next -- but the promise is now the measurement
// plus the margin, not the measurement plus a second slack nobody re-measured.
// The enhancer is a SEPARATE process (tools/prompt_enhancer/pe_worker.py) whose weights are its own
// cudaMalloc, so the only currency it can spend is what the driver itself has free at the yield:
// measured 2026-11-29 on the RTX 5090 with the chat model resident, the interlude unmaps 17984 MiB and
// lands at 18549 MiB of driver-free memory. The BF16 checkpoint cannot live in that: its weights are
// 17947 MiB (reserved 17962) before a single activation and one rewrite peaks at 18840 MiB, so the
// floor formed below was unreachable at every canvas -- prompt_enhance:true answered 503 from 256x256
// to 1792x1792, and auto skipped, exactly as the pre-probe's freed_bytes_expected = 0 promised.
// int8 weight-only on the language tower is what makes the promise keepable
// (tools/prompt_enhancer/build_quantized.py, pe_worker._load_prequantized), component by component from
// those same measurements: 11356 MiB of weights (13196 MiB of language-tower Linears at one byte each,
// with lm_head 1940 + embed_tokens 1940 + vision 870 + norms and buffers 8 staying exact), the
// allocator's 15 MiB of reservation over its parameters, the widest activation delta any rewrite was
// seen to cost over its weights (19042 - 17962 = 1080 MiB, the high-water mark above; a 3430-token
// rewrite cost 878 MiB and the budget is 24000 tokens, so the wider one is the promise), and 288 MiB
// for the dequantized copy of the largest Linear (12288x4096 in fp32 plus bf16) that a layer's matmul
// lives on. 12800 MiB is that sum rounded up, and the floor it forms -- 12800 + 512 + 256 = 13568 --
// sits 4.9 GiB under the 18549 MiB the card hands over. That is arithmetic on measured parts, not a
// live reading of the quantized worker:
// build_quantized.py prints the worker's own peak when the build runs, and over-reserving is the safe
// direction -- the gate then refuses, which is a skip for auto and a 503 naming the numbers for true,
// while the worker is never asked to allocate what the card does not have.
constexpr std::uint64_t kEnhancerReserveBytes = 12800ULL * kMiB;

// Whether `prompt_enhance: "auto"` should spend an enhancer interlude on this request. The rule is
// the two facts that decide whether the edit rewriter can do anything at all -- not a judgement about
// the quality of the client's prose, which nothing outside a model could make here. PE-I2I reads the
// picture, so with no reference a plain text-to-image call hands it nothing to read and the rewrite
// buys ~68 s and ~19.5 GiB for nothing. And an instruction that already carries the tag the rewriter
// is required to address its inputs with (image-edit/refs/q21_system_prompt_edit.txt:57-61, the very
// tag serve/image_text_tower.cpp:229 renders) is a rewriter's own answer arriving back: running it
// through the rewriter again is how a good prompt drifts. Anything else gets the rewrite, including
// the one-phrase instruction -- which is exactly what the enhancer exists to be handed
// (image-edit/CLAUDE.md, "A short client instruction is the intended input"). A client that sent
// true never consults this: it asked for the rewrite, so it gets it or gets the documented refusal.
// What `auto` asks for, told apart BY REASON: the three are three different facts (nothing to read,
// already read, go and read it) and the stored record has to be able to say which one happened.
enum class AutoWish : std::uint8_t { Rewrite, SkipNoReference, SkipAlreadyRewritten };

[[nodiscard]] AutoWish wants_prompt_enhancement(const OpenAIImagesRequest& request) {
    if (request.images.empty()) { return AutoWish::SkipNoReference; }
    const std::string_view prompt = request.prompt;
    for (std::size_t at = prompt.find("<image"); at != std::string_view::npos;
         at = prompt.find("<image", at + 1)) {
        std::size_t end = at + 6;                        // past the literal "<image"
        while (end < prompt.size() && prompt[end] >= '0' && prompt[end] <= '9') { ++end; }
        if (end > at + 6 && end < prompt.size() && prompt[end] == '>') {
            return AutoWish::SkipAlreadyRewritten;
        }
    }
    return AutoWish::Rewrite;
}

// The enum and its wire words live in the header, where the capability document can reach them: the
// document lists these same strings by CALLING to_string, and a list kept in two places is a list that
// drifts. Defined there (inline) rather than here, so it is not inside this file's anonymous namespace.


// The one refusal the request can be told about in its own words: what the job needs, what the model
// could give, and what was already free. A retry with a smaller size or without true CFG is the fix,
// so this is 503 (the answer changes with the device's state), not 400 (the size is never forbidden).
// The 503 a client can act on. `canvas_is_the_lever` says whether shrinking the picture could have lowered
// the need at all: below roughly 1024 the need is dominated by a term that does not move with the canvas,
// and a refusal that then tells the client to ask for a smaller size sends it shrinking into the same
// refusal -- measured as five refusals in fifteen seconds while a model edited its own canvas down. The
// sentence is chosen from the arithmetic that decided it, never from a guess about the request.
// `predicted_peak_bytes` is the job's largest single allocation, from the same ledger reading as
// `need` (ImageDeviceNeed::predicted_peak). It is named in the refusal because it is the number the
// job is refused on when the ceiling covers the sum of the lane's buffers and still cannot pay for the
// one buffer the lane asks for -- the deployed 2048x2048 death's 2304 MiB -- and a reader who is told
// only the total cannot see that. Zero means the refusal is not about a job's buffers at all (the
// rewriter's reserve is a fixed promise, not a lane), and the clause is left out.
[[noreturn]] void throw_vram_insufficient(std::uint64_t need, const ImageInterludeRunner::Fit& fit,
                                         bool canvas_is_the_lever,
                                         std::uint64_t predicted_peak_bytes = 0) {
    const std::string peak_clause =
        predicted_peak_bytes == 0
            ? std::string{}
            : "its largest single allocation is " + std::to_string(predicted_peak_bytes / kMiB) + " MiB; ";
    throw ApiException{ApiError{503, "server_error",
                                "the image job needs " + std::to_string(need / kMiB) +
                                    " MiB; " + peak_clause + "the model can yield " +
                                    std::to_string(fit.freed_bytes_expected / kMiB) + " MiB with " +
                                    std::to_string(fit.device_free_bytes / kMiB) +
                                    " MiB already free and " +
                                    std::to_string(fit.headroom_bytes / kMiB) +
                                    " MiB reserved below the headroom; " +
                                    (canvas_is_the_lever
                                         ? "a smaller canvas lowers this need"
                                         : "this need does not fall with the canvas, so a smaller size "
                                           "will not help"),
                                "size", "image_vram_insufficient"}};
}

// The smallest canvas the server will trade a refused request for (see the walk in generate()). The
// admission need is dominated by a term that does NOT shrink with the picture -- the topology's resident
// calibration (VaeTopology::weight_resident_bytes) and the resident block slots -- so a card that can hold
// the job at all converges above this line, and
// below it the documented 503 with its two numbers is the honest answer rather than a thumbnail. It is a
// multiple of the geometry's own grid, so a canvas that reaches it is still a legal request.
inline constexpr std::uint32_t kVramCanvasFloorPx = 256U;

// How much the walk wants the probe's PROMISE to beat the need by before it is satisfied -- on top of
// the margin and the headroom the gate itself compares. The reason it is not enough to stop at the first
// promise that clears the gate: probe() is not exclusive. A draw already inside its interlude has the
// frame and KV pools unmapped, so a promise read at that instant can be gigabytes better than what THIS
// job's own yield delivers once the other one restores them -- and the net inside the interlude, which
// compares the delivered bytes against the same gate, refuses. Measured on the deployed engine: a
// 2016x2016 edit walked down to a canvas needing 15540 MiB, was promised enough, then delivered 15040
// with 855 MiB free and was refused by that net -- the walk found a size the card could not actually pay
// for. Uncontended a real promise beats the need by tens of GiB, so this slack costs nothing; it bites
// only in the band where a concurrent draw could push the job over.
inline constexpr std::uint64_t kVramWalkSlackBytes = 2048ULL * 1024ULL * 1024ULL;

// The BF16 codec the seed's noise is snapped with and the signed-unit-to-byte mapping are NOT here: the
// family's device step takes the model layer's own codec, and the four-channel picture mapping is the
// shared infernix::image::rgba_from_generated_channels (infernix/image/job_helpers.h), which the picture
// families compile too. A second copy of the bytes a picture is made of is the drift the --reproducible
// route's bit-stability gates exist to catch -- and a serving file that carried one would also be a serving
// file that could draw a picture, which is the seam this file no longer has.

class EngineInterludeRunner final : public ImageInterludeRunner {
public:
    explicit EngineInterludeRunner(infernix::Engine& engine) noexcept : engine_(engine) {}

    [[nodiscard]] bool supports_interlude() const noexcept override {
        return engine_.supports_image_interlude();
    }
    [[nodiscard]] bool is_available() const noexcept override { return engine_.is_available(); }

    [[nodiscard]] Fit probe(std::uint64_t target_bytes, std::uint64_t margin_bytes) override {
        const infernix::ImageYieldProbe probe = engine_.probe_image_yield(target_bytes, margin_bytes);
        return Fit{.fits = probe.fits,
                   .expert_pool_frozen_by_lease = probe.expert_pool_frozen_by_lease,
                   .freed_bytes_expected = probe.freed_bytes_expected,
                   .device_free_bytes    = probe.device_free_bytes,
                   .headroom_bytes       = probe.headroom_bytes,
                   .host_pin_room_bytes  = probe.host_pin_room_bytes,
                   .host_pin_lendable_bytes     = probe.host_pin_lendable_bytes,
                   .host_pin_unpinned_bytes     = probe.host_pin_unpinned_bytes,
                   .host_pin_release_in_flight  = probe.host_pin_release_in_flight,
                   .host_pin_doors_shut         = probe.host_pin_doors_shut};
    }

    std::uint64_t
    run(std::uint64_t target_bytes, std::uint64_t margin_bytes,
        const std::function<bool(const infernix::ImageInterludeContext&)>& job,
        std::uint64_t host_pin_bytes = 0) override {
        // The Program's single-flight gate answers with a message; the HTTP contract must not depend on
        // its words, so it is translated to a type here, at the only place that reads the Engine.
        try {
            return engine_.run_image_interlude(target_bytes, margin_bytes, job, 60000, host_pin_bytes);
        } catch (const std::runtime_error& error) {
            const std::string_view words = error.what();
            if (words.find("already in flight") != std::string_view::npos) {
                throw ImageInterludeInFlight{};
            }
            // The other soft-fail: the LLM never reached a safe point inside the drain deadline and the
            // quiesce unwound itself. Nothing is broken and nothing moved, so this is a retry, not a
            // failure -- and the retry must be of THIS request, at the canvas that was asked for.
            if (words.find("no yieldable LLM frontier") != std::string_view::npos) {
                throw ImageInterludeBusy{};
            }
            throw;
        }
    }

private:
    infernix::Engine& engine_;
};

std::string base64_from(const std::uint8_t* data, std::size_t size) {
    constexpr std::string_view alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((size + 2) / 3 * 4);
    for (std::size_t i = 0; i < size; i += 3) {
        const std::size_t left = size - i;
        std::uint32_t group    = static_cast<std::uint32_t>(data[i]) << 16;
        if (left > 1) { group |= static_cast<std::uint32_t>(data[i + 1]) << 8; }
        if (left > 2) { group |= static_cast<std::uint32_t>(data[i + 2]); }
        out += alphabet[group >> 18 & 63];
        out += alphabet[group >> 12 & 63];
        out += left > 1 ? alphabet[group >> 6 & 63] : '=';
        out += left > 2 ? alphabet[group & 63] : '=';
    }
    return out;
}

} // namespace

// See the header. The body is the shared one (infernix/image/job_helpers.h), which the picture families
// compile too: the bytes a decoded plane becomes a picture are produced in ONE place, and this is the
// serve-side name the route's own suite pins. The tie case of the rounding was checked rather than
// assumed: a channel value that lands exactly on .5 of 255 must be of the form (2k-254)/255, and the only
// such BF16 value is 0, where numpy's round-half-to-even and lround agree on 128 -- so it stays lround.
std::vector<std::uint8_t> rgba_from_generated_channels(const std::vector<float>& channels,
                                                       std::uint32_t width,
                                                       std::uint32_t height) {
    return infernix::image::rgba_from_generated_channels(channels, width, height);
}

std::unique_ptr<ImageInterludeRunner> make_engine_interlude_runner(infernix::Engine& engine) {
    return std::make_unique<EngineInterludeRunner>(engine);
}


std::string base64_encode_bytes(std::span<const std::uint8_t> bytes) {
    return base64_from(bytes.data(), bytes.size());
}

// Generated images are collected in an `images` directory under the engine's working directory, so a
// run leaves the pictures on disk without the caller decoding the response body. The file name is the
// stored job id (img-<created>-<sequence>): unique per process and chronological.
std::filesystem::path generated_image_path(std::string_view id) {
    if (!is_image_artifact_id(id)) { return {}; }
    return std::filesystem::current_path() / "images" / (std::string(id) + ".png");
}

std::vector<std::uint8_t> load_generated_image(std::string_view id) {
    const std::filesystem::path file = generated_image_path(id);
    if (file.empty()) { return {}; }

    std::error_code error;
    const std::uintmax_t size = std::filesystem::file_size(file, error);
    if (error || size == 0 || size > kMaximumImageInputBytes) { return {}; }

    std::ifstream input(file, std::ios::binary);
    if (!input) { return {}; }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
    if (!input) { return {}; }
    return bytes;
}

std::filesystem::path save_generated_image(const std::string& id, std::span<const std::uint8_t> png) {
    std::error_code error;
    const std::filesystem::path file      = generated_image_path(id);
    const std::filesystem::path directory = file.parent_path();
    std::filesystem::create_directories(directory, error);
    if (error || !std::filesystem::is_directory(directory)) {
        throw std::runtime_error("image save: cannot create " + directory.string() + " (" +
                                 (error ? error.message() : std::string("not a directory")) + ")");
    }
    std::ofstream output(file, std::ios::binary | std::ios::trunc);
    if (!output) { throw std::runtime_error("image save: cannot open " + file.string() + " for writing"); }
    output.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    output.close();
    if (!output) { throw std::runtime_error("image save: the write of " + file.string() + " did not finish"); }
    return file;
}

namespace {

// Where the sweep looks. Taken through `generated_image_path` rather than spelled out again, so the
// sweep cannot drift from the directory a picture is really written to.
[[nodiscard]] std::filesystem::path generated_image_directory() {
    return generated_image_path("img-0-0").parent_path();
}

constexpr std::chrono::seconds kGeneratedImageSweepInterval{std::chrono::hours(1).count()};

} // namespace

ImageRetentionResult sweep_generated_images(ImageJobStore& store, std::chrono::seconds retention,
                                            std::chrono::system_clock::time_point now) {
    ImageRetentionResult removed;
    if (retention <= std::chrono::seconds::zero()) { return removed; }

    const std::filesystem::path directory = generated_image_directory();
    std::error_code error;
    if (!std::filesystem::is_directory(directory, error)) { return removed; }

    const auto cutoff = now - retention;
    std::vector<std::filesystem::directory_entry> entries;
    try {
        for (const auto& entry : std::filesystem::directory_iterator(directory)) { entries.push_back(entry); }
    } catch (const std::filesystem::filesystem_error&) {
        // The directory vanished mid-listing (or was never readable): whatever was already seen is
        // still worth a pass, and the next hour will find the rest.
    }

    for (const auto& entry : entries) {
        const std::filesystem::path& file = entry.path();
        if (file.extension() != ".png") { continue; }
        const std::string id = file.stem().string();
        // The route's own id shape, in the route's own place. Anything else that lives in the
        // directory belongs to someone else and is left exactly where it is.
        if (generated_image_path(id) != file) { continue; }

        std::error_code time_error;
        const auto written = std::filesystem::last_write_time(file, time_error);
        if (time_error) { continue; }
        if (std::chrono::clock_cast<std::chrono::system_clock>(written) > cutoff) { continue; }

        // A job that has not ended still owns its file, however old the file looks: the writer stamps
        // it before the lifecycle reaches a terminal state.
        const std::shared_ptr<const StoredImageJob> record = store.get(id);
        if (record != nullptr && !is_terminal(record->state)) { continue; }

        std::uint64_t size = 0;
        {
            const std::uintmax_t bytes = std::filesystem::file_size(file, time_error);
            if (!time_error) { size = static_cast<std::uint64_t>(bytes); }
        }
        std::filesystem::remove(file, time_error);
        if (time_error) { continue; }
        // The record goes with the picture. The artifact route answers a missing file from the stored
        // job, so keeping a terminal record behind would leave the delivered URL answering a status
        // object forever instead of the 404 that tells a client the picture is gone; and a record of a
        // picture this server no longer has is not information worth keeping.
        (void)store.erase(id);
        ++removed.files;
        removed.bytes += size;
    }
    return removed;
}

GeneratedImageRetention::GeneratedImageRetention(ImageJobStore& store, std::chrono::seconds retention,
                                                 std::shared_ptr<spdlog::logger> logger)
    : store_(store), retention_(retention), logger_(std::move(logger)) {
    // Once at start-up: files left by a previous run of the server are already past due, and the
    // first hour of this one should not be spent carrying them.
    (void)sweep_now();
    thread_ = std::thread([this] { run_loop(); });
}

GeneratedImageRetention::~GeneratedImageRetention() {
    {
        std::lock_guard lock(mutex_);
        done_ = true;
    }
    wake_.notify_all();
    if (thread_.joinable()) { thread_.join(); }
}

ImageRetentionResult GeneratedImageRetention::sweep_now() {
    const ImageRetentionResult removed =
        sweep_generated_images(store_, retention_, std::chrono::system_clock::now());
    if (removed.files != 0 && logger_ != nullptr) {
        logger_->info("image retention: removed {} picture file(s), {} MiB, past their retention of "
                      "{} s",
                      removed.files, removed.bytes / kMiB,
                      static_cast<long long>(retention_.count()));
    }
    return removed;
}

void GeneratedImageRetention::run_loop() {
    std::unique_lock lock(mutex_);
    while (!done_) {
        wake_.wait_for(lock, kGeneratedImageSweepInterval, [this] { return done_; });
        if (done_) { break; }
        lock.unlock();
        (void)sweep_now();
        lock.lock();
    }
}

// The service is the lane's policy over three family steps and one yield. It takes them as they are: the
// runner is moved in (the service owns the yield's handle), the store and the family are bound as the
// references they are, and nothing here is defaulted, wrapped, aliased or filled in when absent. A
// service built over a family whose steps answer with the documented 503 is the state a serve with no
// --image-artifact reaches, and is_configured() below is what keeps that serve from advertising a picture
// it cannot draw.
ImageGenerationService::ImageGenerationService(Dependencies dependencies)
    : runner_(std::move(dependencies.runner)),
      strict_host_pin_(dependencies.strict_host_pin),
      store_(dependencies.store),
      family_(dependencies.family),
      enhancer_(std::move(dependencies.enhancer)),
      logger_(std::move(dependencies.logger)) {}

namespace {

// The family's device step answered "it did not finish", carrying WHICH of the three answers that is. It
// leaves the interlude as a type for the catch below to map, for the reason the two interlude refusals
// above are types: the code a client is told must not depend on the words a family chose. The three are
// three different answers to the model that asked for the picture -- "the draw failed" (retrying is right),
// "a kernel refused the geometry it was handed" (retrying reproduces it, and the host admission is the
// bug), "a weight could not be bound" (the artifact lane, not the request) -- and the production executor
// used to produce that taxonomy by the C++ type it threw. The seam carries it as data; this is the trip
// from that data back to the route's documented answer.
struct ImageJobExecutionFailed : std::runtime_error {
    ImageJobExecutionFailed(img::ExecuteFailure kind, std::string message)
        : std::runtime_error(std::move(message)), kind_(kind) {}

    [[nodiscard]] img::ExecuteFailure kind() const noexcept { return kind_; }

private:
    img::ExecuteFailure kind_;
};

// Registers one image job for the duration of its generate() and removes it on every way out.
// RAII rather than a counter incremented and decremented by hand: generate() leaves through a throw
// on almost every path, and a count left behind by a failed job would tell the keepalive that the
// card is busy forever and no healing would ever happen again -- the opposite failure of the one
// this exists to fix.
class InFlightJob {
public:
    InFlightJob(std::mutex& mutex, std::map<std::uint64_t, std::int64_t>& in_flight,
                std::uint64_t& token_source, std::int64_t now)
        : mutex_(mutex), in_flight_(in_flight) {
        const std::lock_guard lock(mutex_);
        token_        = ++token_source;
        in_flight_[token_] = now;
    }
    ~InFlightJob() {
        const std::lock_guard lock(mutex_);
        in_flight_.erase(token_);
    }
    InFlightJob(const InFlightJob&)            = delete;
    InFlightJob& operator=(const InFlightJob&) = delete;

private:
    std::mutex& mutex_;
    std::map<std::uint64_t, std::int64_t>& in_flight_;
    std::uint64_t token_ = 0;
};

std::int64_t unix_now() {
    return std::chrono::duration_cast<std::chrono::seconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}
} // namespace

// The one reading of the family's advertised contract, and the only place this library touches a member of
// ImageFamily for a publisher: the capability document, the request parsers, the injected chat tool and the
// admission all take the limits from this call, so the digits a client reads and the digits the route
// refuses on are the same fields of the same object the device work was built over.
const infernix::image::FamilyConstants& ImageGenerationService::family_constants() const noexcept {
    return family_.constants;
}

// What this serve can actually complete a job with: the yield, and a family that can do all three of its
// steps. Every term is checked WITHOUT being called -- this is a query, not IO, and not an artifact
// opening -- and HttpServer gates /v1/models and /v1/capabilities on it (http_server.cpp:643), so a serve
// that could never draw a picture must not advertise one. A family with a missing step is in that class:
// the price is what the admission reserves against, the prepare is what names the canvas and the
// conditioning, and the execute is the picture, so a job that could run two of the three would end in the
// refusal generate() raises, after the LLM had been quiesced for it.
bool ImageGenerationService::is_configured() const noexcept {
    return runner_ != nullptr && family_.prepare != nullptr && family_.need != nullptr &&
           family_.execute != nullptr;
}

std::size_t ImageGenerationService::in_flight_jobs() const {
    const std::lock_guard lock(in_flight_mutex_);
    return in_flight_.size();
}

std::int64_t ImageGenerationService::oldest_in_flight_age_seconds(std::int64_t now) const {
    const std::lock_guard lock(in_flight_mutex_);
    if (in_flight_.empty()) { return 0; }
    return std::max<std::int64_t>(0, now - in_flight_.begin()->second);
}


std::string ImageGenerationService::next_job_id(std::int64_t created) {
    std::lock_guard lock(sequence_mutex_);
    return "img-" + std::to_string(created) + "-" + std::to_string(++sequence_);
}

std::shared_ptr<ImageJobProgress> ImageGenerationService::last_job_progress() const {
    const std::lock_guard lock(progress_mutex_);
    return last_progress_;
}

nlohmann::json ImageGenerationService::job_status_json(std::string_view id) const {
    const auto record = store_.get(std::string(id));
    if (record == nullptr) { return nullptr; }
    const bool running = !is_terminal(record->state);
    nlohmann::json status{{"id", record->id},
                          {"status", running ? "running" : state_to_string(record->state)},
                          {"progress_percent",
                           record->progress ? record->progress->percent.load() : -1}};
    // What the server decided about the rewriter, on the object a client can actually poll. A client that
    // sent `prompt_enhance: "auto"` is entitled to know which of the four skips it got: the capability
    // document describes that decision, and a described decision with no observable answer is exactly the
    // situation the 2026-11-01 auto 503 came out of. Omitted -- never sent as "" -- for a record written
    // before the key existed, so the document cannot promise an answer this particular job does not have.
    if (record->request.contains("prompt_enhance_outcome")) {
        status["prompt_enhance_outcome"] = record->request.at("prompt_enhance_outcome");
    }
    return status;
}

RequestJson ImageGenerationService::generate(const OpenAIImagesRequest& request, std::int64_t now,
                                             std::string_view artifact_url_base) {
    // The first question is whether this process can complete a job at all: the yield, and a family whose
    // three steps are all there. It is a query, not IO -- nothing is opened, no artifact is read, no
    // tokenizer is loaded -- and it is asked BEFORE the busy signal starts and before the card is touched,
    // because a job that can never run must not store a record, close the submit door, or leave a second
    // request waiting behind it. What the family answers with when its artifact, its processor directory or
    // its declared shapes are missing is the 503 below and the refusals prepare() carries; nothing
    // compiled-in stands in for any of those answers.
    if (!is_configured()) {
        throw ApiException{ApiError{503, "server_error", "the image pipeline is not configured",
                                    "image_artifact", "image_generation_not_configured"}};
    }
    if (!runner_->supports_interlude()) {
        throw ApiException{ApiError{503, "server_error",
                                    "the loaded model supports no image interlude", "",
                                    "image_interlude_unsupported"}};
    }
    if (!runner_->is_available()) {
        throw ApiException{ApiError{503, "server_error", "the engine is not available", "",
                                    "engine_unavailable"}};
    }
    // From here the card is ours until the function returns, so this is where the busy signal starts:
    // the rewriter's sampling, the yield, the diffusion and the encode all belong to it. /health reads
    // it so a supervisor waits instead of killing a serve that is only busy.
    const InFlightJob in_flight{in_flight_mutex_, in_flight_, in_flight_token_, unix_now()};

    // The draw's starting noise, decided at submit rather than inside the yield: it is host work, it
    // belongs to the request and not to the device, and the record below cannot carry it otherwise. A
    // client that named no seed gets one the engine picked -- and the only way it can ever ask for that
    // picture again is if the server remembers the number. It stays in the record; job_status_json
    // reports id, status and progress, so this is a diagnosis field and not a new response field. It is
    // picked BEFORE the enhancer because the enhancer samples on it too: the same request and the same
    // seed then reproduce the instruction and the noise together, which is the only pairing a diagnosis
    // of "the rewrite went wrong" can be written against.
    std::uint64_t seed = 0;
    if (request.seed.has_value()) {
        seed = *request.seed;
    } else {
        std::random_device random;
        seed = (static_cast<std::uint64_t>(random()) << 32U) | random();
    }

    // The family's prompt enhancer is a separate shipped model, not a template the server can put
    // on an existing tower: PE-I2I is a fine-tuned Qwen3.5-VL 9B that reads the instruction AND the
    // pictures and answers {rewritten_prompt, wh_ratio, ratio_follow}
    // (image-edit/refs/q21_prompt_rewrite_README.md:1-12, q21_system_prompt_edit.txt:175-183), and
    // the vision-language tower inside this image artifact is a different checkpoint that was never
    // trained against that system prompt -- running it would return the picture's embeddings, not a
    // better instruction. So it runs as its own process (tools/prompt_enhancer/pe_worker.py) behind
    // --image-prompt-enhancer-url, and a client that asked for enhancement while that is absent or
    // not answering is told so instead of getting a drawing made from words it believed had been
    // rewritten.
    //
    // Its ~20 GB of BF16 weights (refs/q21_prompt_rewrite_README.md:52-56) come onto the card through
    // an interlude of their own -- the same acquire/yield/restore the picture uses, one at a time --
    // because this card also holds the resident LLM and the DiT and may not hold all three at once.
    // The rewrite changes the INSTRUCTION. It may decide the canvas only where the request left the
    // canvas free: a client that named size, wh_ratio or ratio_follow keeps what it named, since the
    // enhancer's job is the wording and a server that overrode a client's explicit size would be
    // changing the picture the client asked for.
    OpenAIImagesRequest effective = request;
    // `auto` is the client's judgement delegated (openai_images.h PromptEnhanceMode). Two things can
    // make the rewrite impossible -- no rewriter answering, and no card to hand it -- and for auto
    // both are a skip, because the client asked the server to choose rather than promising itself a
    // rewrite. For true they stay the documented refusals: a client that believed its words were being
    // rewritten must never be handed a picture drawn from them as written. healthy() is asked only
    // when something was actually asked for, so a plain request still costs no sidecar round trip.
    const bool auto_mode = request.prompt_enhance == PromptEnhanceMode::Auto;
    EnhancerOutcome enhancer_outcome = EnhancerOutcome::Off;
    bool enhance = request.prompt_enhance != PromptEnhanceMode::Off;
    if (enhance && auto_mode) {
        // A client that sent true never consults the wish: it asked for the rewrite, so it gets it or
        // gets the documented refusal.
        const AutoWish wish = wants_prompt_enhancement(request);
        enhance = wish == AutoWish::Rewrite;
        if (!enhance) {
            enhancer_outcome = wish == AutoWish::SkipNoReference
                                   ? EnhancerOutcome::SkippedNoReference
                                   : EnhancerOutcome::SkippedAlreadyRewritten;
        }
    }
    bool enhancer_up = false;
    if (enhance) { enhancer_up = enhancer_ != nullptr && enhancer_->healthy(); }
    if (enhance && !enhancer_up) {
        if (!auto_mode) {
            // The enhancer this refusal names is the selected family's, read from the same field
            // /v1/capabilities publishes under image_edit.prompt_enhancer.model: the client that was
            // told a rewriter exists and the client refused for want of one are told about the same
            // model. A family that declares none has no sidecar to point the route at, and the refusal
            // says it has none rather than naming a model no such family ships.
            std::string message = "this build has no prompt enhancer running";
            if (!family_.constants.prompt_enhancer_model.empty()) {
                message += "; the family's is " + std::string(family_.constants.prompt_enhancer_model);
            }
            message += " (serve --image-prompt-enhancer-url, see tools/prompt_enhancer/pe_worker.py), "
                       "and in its absence the client writes the instruction itself (see GET "
                       "/v1/capabilities image_edit.instruction)";
            throw ApiException{ApiError{503, "server_error", std::move(message), "prompt_enhance",
                                        "image_prompt_enhancer_unavailable"}};
        }
        enhance          = false;
        enhancer_outcome = EnhancerOutcome::SkippedNoRewriter;
    }
    // The rewrite itself, behind a lambda: the shortfall net inside the interlude measures itself
    // against the probe that promised this much, so the two have to live in one scope -- and auto is
    // allowed to decline after that probe, which must then skip the whole body rather than run it.
    // The decline that actually happens is the one BELOW, inside the interlude: the probe only promised
    // this much, and what it promised and what the yield unmapped are two different answers.
    bool enhancer_declined = false;
    const auto run_rewrite = [&](const ImageInterludeRunner::Fit& fit) {
        EnhancerAnswer answer;
        runner_->run(kEnhancerReserveBytes, kInterludeMarginBytes,
                     [&](const infernix::ImageInterludeContext& context) -> bool {
                         // The same shortfall net the picture runs: if the yield did not unmap what the
                         // enhancer was promised, say so BEFORE it allocates, rather than letting a
                         // foreign process discover the shortage in its own allocator while the LLM is
                         // quiesced.
                         // What the yield ACTUALLY delivered on the card, the same measurement
                         // the picture's own net applies at :1324-1326. The pre-yield probe is a
                         // promise about a card that may be somebody else's yielded one.
                         //
                         // The freed bytes are not one of the terms, and that is not an oversight: the
                         // rewriter is a SEPARATE PROCESS (tools/prompt_enhancer/pe_worker.py) whose
                         // weights are its own cudaMalloc, so it can spend only what the driver still has
                         // free at the yield. What this job's yield unmapped lands in the engine's own KV
                         // and residency pools, which the in-process picture can be handed and a foreign
                         // allocator cannot. A gate that counted them admitted a ~19 GB sidecar onto bytes
                         // it could never touch, and the load -- not the gate -- discovered the shortage.
                         if (context.device_free_bytes <
                             kEnhancerReserveBytes + kInterludeMarginBytes + fit.headroom_bytes) {
                             // The same rule the pre-probe applies, and for the same reason: for auto the
                             // card not being there is a SKIP and never a refusal, because the client
                             // delegated this judgement and the picture is then drawn from its own words.
                             // Only a client that named prompt_enhance: true may be refused over the
                             // enhancer -- it believed its words were being rewritten, and handing it the
                             // words as written would be the lie the document above forbids.
                             if (!auto_mode) {
                                 // No freed term here, and that is the honest zero rather than an
                                 // omission: this gate decided on context.device_free_bytes alone,
                                 // because the rewriter is a SEPARATE PROCESS whose weights are its own
                                 // cudaMalloc and can therefore spend only what the driver still has
                                 // free (see the two comments above). What this job's yield unmapped
                                 // lands in the engine's own KV and residency pools -- spendable by the
                                 // in-process picture, not by the sidecar. Reporting it in the refusal
                                 // would have throw_vram_insufficient print "the model can yield 14400
                                 // MiB" beside a refusal that never considered those bytes, which reads
                                 // to an operator as a check too strict instead of as a card with too
                                 // little driver-free room. The picture lane keeps its own wording and
                                 // its own delivered-bytes number.
                                 throw_vram_insufficient(
                                     kEnhancerReserveBytes,
                                     ImageInterludeRunner::Fit{.fits = false,
                                                               .freed_bytes_expected = 0ULL,
                                                               .device_free_bytes = context.device_free_bytes,
                                                               .headroom_bytes = fit.headroom_bytes},
                                     // The rewriter's reserve is a fixed amount the picture's size does not
                                     // touch, so a smaller canvas was never the answer here either.
                                     /*canvas_is_the_lever*/ false);
                             }
                             // Nothing was allocated, so nothing has to be released: leave before the
                             // Releaser is even constructed, and before the sidecar is asked for anything.
                             enhancer_declined  = true;
                             enhancer_outcome   = EnhancerOutcome::SkippedNoDevice;
                             return false;
                         }
                         // Released whatever the rewrite does to us: weights left resident in the
                         // sidecar would sit on the card the picture is about to yield for.
                         struct Releaser {
                             PromptEnhancer* enhancer;
                             ~Releaser() {
                                 try {
                                     enhancer->unload();
                                 } catch (...) { /* the idle timer in the worker is the backstop */ }
                             }
                         } releaser{enhancer_.get()};
                         enhancer_->load();
                         answer = enhancer_->rewrite(request.prompt, request.images, seed,
                                                     request.images.size());
                         return true;
                     },
                     /*host_pin_bytes=*/0); // the enhancer's own weights are device-resident: no page-locked
                                             // host cache to price, so the tier is not asked to move
        // A declined rewrite leaves `effective` exactly as the client spelled it. `answer` was never
        // filled, and copying it would blank the very instruction the picture is about to be drawn from.
        if (enhancer_declined) { return; }
        effective.prompt = answer.rewritten_prompt;
        if (!request.size_requested && !request.wh_ratio && !request.ratio_follow) {
            if (!answer.wh_ratio.empty()) { effective.wh_ratio = answer.wh_ratio; }
            if (!answer.ratio_follow.empty()) { effective.ratio_follow = answer.ratio_follow; }
        }
        enhancer_outcome = EnhancerOutcome::Applied;
    };
    if (enhance) {
        // A request the client wrote itself if this probe declines auto: `effective` is replaced only
        // inside run_rewrite, so a declined rewrite leaves it exactly as the client spelled it.
        const auto fit = runner_->probe(kEnhancerReserveBytes, kInterludeMarginBytes);
        // The same blindness as the picture's own walk: while the chat holds the residency lease the
        // promise is KV-only, and the interlude would take the ring back before loading the rewriter. So a
        // blind no here admits the attempt and lets the net over the DELIVERED bytes decline it (a skip for
        // auto, the documented refusal for a client that named prompt_enhance: true) rather than refusing
        // over a yield this job never asked for.
        const bool enhancer_probe_blind = fit.expert_pool_frozen_by_lease;
        if (!fit.fits && !enhancer_probe_blind) {
            if (!auto_mode) {
                // The rewriter's reserve does not shrink with the canvas: never send this client shrinking.
                throw_vram_insufficient(kEnhancerReserveBytes, fit, /*canvas_is_the_lever*/ false);
            }
            // The same judgement the interlude applies below, one level earlier: the pre-probe already
            // said the card cannot hold the rewriter, so auto skips it and says WHICH reason -- and a
            // client that named prompt_enhance: true keeps the documented refusal, because handing it its
            // own words back would be the lie the document above forbids. Left as Off, auto would report
            // "the client asked for no rewrite", which is what a client reading the answer would retry
            // forever over.
            enhancer_outcome = EnhancerOutcome::SkippedNoDevice;
        }
        // A blind no goes in too: the interlude is where the ring comes back, and the net inside it is the
        // one that knows what the yield delivered.
        if (fit.fits || enhancer_probe_blind) {
            try {
                run_rewrite(fit);
            } catch (const ApiException& exception) {
                // The two ways the rewriter can be impossible were both written down as a skip for
                // auto, but only one of them was ever checked: `healthy()` is a GET on a port that
                // answers, and the load that follows it is the sidecar's whole weight set -- 12.5 GiB
                // quantized, 17.5 GiB BF16 -- that may not be there beside the resident LLM. A sidecar
                // that dies under that load is the same impossibility as a
                // refused connection -- the rewrite did not happen, and the client that delegated the
                // judgement gets its own words drawn rather than an error it can do nothing with. A
                // client that named prompt_enhance: true believed its words were rewritten, and keeps
                // the documented refusal; any other code is not this case and travels unchanged.
                if (!auto_mode || exception.error().code != "image_prompt_enhancer_unavailable") {
                    throw;
                }
                enhancer_outcome = EnhancerOutcome::SkippedNoRewriter;
            }
        }
    }

    // #75 reference image: base64/decode/resize is host work and fails fast as a 400 before any
    // VRAM is yielded. The device encode of the prepared plane runs inside the job.
    // Both planes of one decode and one resize: the raw-alpha VAE plane the encoder consumes and the
    // white-composited copy the Qwen3-VL tower was trained on. They come from the same call so the two
    // can never disagree about what picture is being edited.
    std::vector<ReferencePlanes> planes;
    for (const std::string& payload : request.images) {
        // The codec's own words never reach the wire: they name decoders, byte offsets and internal
        // limits, which is both a leak and noise to a client that only wants to know its picture was
        // bad. The CODE distinguishes the cases a caller can act on.
        try {
            planes.push_back(prepare_reference_planes(payload, family_.constants));
        } catch (const md::Error& error) {
            throw ApiException{ApiError{400, "invalid_request_error",
                                        error.kind() == md::ErrorKind::BudgetExceeded
                                            ? "the decoded reference image exceeds the accepted budget"
                                            : "the image is not a decodable PNG or JPEG",
                                        "image",
                                        error.kind() == md::ErrorKind::BudgetExceeded
                                            ? "image_too_large"
                                            : "image_decode_failed"}};
        } catch (const std::invalid_argument& error) {
            // Strict base64 rejected the payload, or the decoded bytes were not an image at all.
            throw ApiException{ApiError{400, "invalid_request_error",
                                        "the image is not a base64-encoded PNG or JPEG", "image",
                                        "image_decode_failed"}};
        }
    }

    // The canvas, decided once and here: an edit that named no size follows its reference's aspect
    // (openai_images.h resolve_canvas_geometry), filled to the family's working area. The
    // reference it follows is the picture decoded just above, so the grid an edit is sampled onto and
    // the picture conditioning it cannot disagree -- a fixed square default used to make a portrait
    // reference generate a square, which is a conditioning mismatch the model was never trained on.
    // Host work, before the probe: the ledger below and the job both size on this answer. (`effective`
    // was made above, from the request and -- when enhancement ran -- from the enhancer's answer.)
    // Which reference the canvas follows: the one `ratio_follow` names, else the LAST one -- the
    // reference pipeline derives the geometry from image[-1]
    // (image-edit/refs/q21_pipeline_qwenimage21.py:630-636). A tag naming a picture the request did
    // not carry was refused at parse time, so the only states left here are "named one" and "none".
    std::size_t followed = planes.size();
    if (effective.ratio_follow) {
        (void)parse_image_reference_tag(*effective.ratio_follow, planes.size(), followed);
    } else if (!planes.empty()) {
        followed = planes.size() - 1;
    }
    resolve_canvas_geometry(effective,
                            followed < planes.size() ? planes[followed].source_width_px : 0U,
                            followed < planes.size() ? planes[followed].source_height_px : 0U,
                            effective.width, effective.height, family_.constants);

    // Admission, entirely before the LLM is touched, and in the family's hands. The planes above are the
    // serving layer's own work (media acquisition is the lane's, and the plugin may not touch it); what
    // those planes MEAN -- how many rows the rendered prompt carries, what the joint sequence costs, what
    // the canvas is worth -- is the family's, and it is asked for by name below. The probe then answers
    // from the live pools without quiescing anything, and a request that cannot fit gets its refusal HERE:
    // no stored job, no closed submit door, no other request waiting behind a job that could never run.
    //
    // The x4 invariant stays here, because it is a claim about THIS file's resize: a reference's latent
    // rows are (height / the family's spatial downscale) * (width / that), its vision rows are the
    // <|image_pad|> runs the ti2i template expands, and the joint assembly the family builds asserts that
    // the second times the DiT's 2x2 latent packing equals the first. One plane whose resize broke that is
    // our bug, not the client's -- a 500 of our own making, raised host-side, before a single byte is
    // yielded -- and the sums the family takes would hide it inside the other references' numbers, so it
    // is checked per plane.
    for (const ReferencePlanes& plane : planes) {
        const std::size_t ref =
            static_cast<std::size_t>(plane.vae.height_px / family_.constants.spatial_downscale) *
            (static_cast<std::size_t>(plane.vae.width_px) / family_.constants.spatial_downscale);
        const std::size_t vis = static_cast<std::size_t>(
            vision_token_count(plane.vae.height_px, plane.vae.width_px));
        if (4ULL * vis != ref) {
            throw ApiException{ApiError{500, "server_error",
                                        "a prepared reference disagrees with itself: 4 * " +
                                            std::to_string(vis) + " vision tokens != " +
                                            std::to_string(ref) + " latent tokens",
                                        "image", "image_conditioning_inconsistent"}};
        }
    }

    // What the family is asked to prepare: the canvas the client asked for (or the one its reference's
    // aspect decided), the schedule length, the guidance, the seed, and the two planes of every reference
    // in the order they were sent. Nothing else. No render, no embedding, no latents, no schedule -- the
    // family renders the prompt with its own tokenizer and chat template, seeds the noise, builds the
    // schedule from its own artifact's constants and prices the sequences. The serving layer counts none
    // of it, because it owns no tokenizer and a route that measured conditioning its own way would admit
    // a job on a sequence the family never builds.
    img::PreparedJobRequest ask;
    ask.prompt          = effective.prompt;
    ask.negative_prompt = effective.negative_prompt;
    ask.width           = effective.width;
    ask.height          = effective.height;
    ask.steps           = effective.steps;
    ask.cfg_scale       = effective.true_cfg_scale;
    ask.seed            = seed;
    // The planes are handed over ONCE, as an immutable shared handle: the walk below prepares this same
    // picture at every rung, and each rung's PreparedJob is a copy of this request, so a vector by value
    // would copy every decoded byte of it per rung. The decode is done, nothing writes these planes
    // again, and the family reads them host-side and device-side.
    std::vector<img::PreparedReference> reference_planes;
    reference_planes.reserve(planes.size());
    for (const ReferencePlanes& plane : planes) {
        reference_planes.push_back(img::PreparedReference{
            plane.vae, plane.vision, plane.source_width_px, plane.source_height_px});
    }
    ask.references = std::make_shared<const std::vector<img::PreparedReference>>(
        std::move(reference_planes));

    // The family's refusal, mapped. What the status is, which wire code names it and which field it
    // blames are THIS file's decisions -- they are the documented HTTP surface, and they must not depend
    // on how a family happened to word an answer, which is the failure the lane's typed seams
    // (ImageInterludeInFlight, ImageInterludeBusy) were introduced to remove. What the refusal is ABOUT
    // -- which lane, which ceiling, which reading of the artifact -- is the family's, and its words travel
    // to the client for every arm the client can act on. An artifact refusal is the one exception: the
    // documented answer is the service's own 503, and the family's words go to the log, because an
    // artifact's text names components, byte ranges and containers, which is a leak and not information.
    const auto log_family_words = [&](const char* step, const std::string& words) {
        if (logger_ != nullptr) { logger_->info("image {}: {}", step, words); }
    };
    const auto prepare_job = [&](const img::PreparedJobRequest& request_to_prepare) -> img::PreparedJob {
        auto prepared = family_.prepare(request_to_prepare);
        if (prepared.has_value()) { return std::move(*prepared); }
        const img::PreparedJobFailure& failure = prepared.error();
        switch (failure.kind) {
        case img::PrepareRefusal::Request:
            // The family refused an arm the lane's OWN parser accepted, and both read the same
            // FamilyConstants -- so the two disagree, which is ours to fix and not the client's to
            // retry with a smaller size. The route's documented name for "an arm the admission should
            // have refused and did not" is the unservable answer, and the family's words say which arm.
            log_family_words("prepare", failure.message);
            throw ApiException{ApiError{500, "server_error", failure.message, "image",
                                        "image_request_unservable"}};
        case img::PrepareRefusal::PromptTooLong:
            // The client's own, with the family's numbers in it: the joint sequence its prompt and canvas
            // make, the ceiling the capability document publishes, and the canvas it can be traded for.
            throw ApiException{ApiError{400, "invalid_request_error", failure.message, "prompt",
                                        "image_prompt_too_long"}};
        case img::PrepareRefusal::Unpriceable:
            // The artifact's answer cannot price this job: nothing was reserved, nothing was yielded, and
            // the field named is ours.
            log_family_words("prepare", failure.message);
            throw ApiException{ApiError{500, "server_error", failure.message, "image",
                                        "image_need_unpriceable"}};
        case img::PrepareRefusal::Artifact:
            log_family_words("prepare", failure.message);
            throw ApiException{ApiError{503, "server_error",
                                        "the image artifact's answer cannot be read, so an image job "
                                        "cannot be sized",
                                        "image_artifact", "image_generation_not_configured"}};
        }
        // A value no family produces today: an unreadable answer is the unconfigured state, and it is
        // never a job.
        log_family_words("prepare", prepared.error().message);
        throw ApiException{ApiError{503, "server_error",
                                    "the image artifact's answer cannot be read, so an image job cannot "
                                    "be sized",
                                    "image_artifact", "image_generation_not_configured"}};
    };

    // What the card can hold is a function of the canvas, and the probe that answers for it is PURE --
    // no quiesce, no drain, no unmap, just the yield plan over the live pools -- so a refusal at this
    // canvas is an invitation to ask again one grid step smaller rather than the end of the request.
    // Measured on the deployed engine: an edit refused here for 768x768 was 508 MiB short of the gate,
    // and its own client redrew it at 512x512 one model round later (142 s lost, then 157 s drawn) and
    // got its picture. The server can make that judgement inside the round it already has, on the same
    // numbers it would have printed, and the walk is the one largest_fitting_canvas uses -- longer side
    // first, so the aspect the client chose survives. It does not stop at the FIRST promise that clears
    // the gate: a promise can be bought from a card another draw has temporarily yielded, and the net
    // inside this job's own interlude is what refuses then, so it wants kVramWalkSlackBytes of play and
    // remembers the largest canvas that merely cleared the gate for a card that never has it. It stops at
    // kVramCanvasFloorPx, below which the documented 503 with its two numbers is the honest answer. `effective` is what the job is submitted
    // as, so a canvas settled here is the canvas that is drawn.
    const std::uint32_t asked_width  = effective.width;
    const std::uint32_t asked_height = effective.height;
    // The walk's step is the family's grid, the same lattice the parser's size gate and the canvas snap
    // use: a canvas this code settles on is one the family's latent geometry can tile.
    const std::uint32_t canvas_step  = image_latent_grid_px(family_.constants.spatial_downscale);
    std::uint64_t need = 0;
    std::uint64_t peak = 0;
    ImageInterludeRunner::Fit fit{};
    // The largest canvas whose PLAIN gate held, remembered in case nothing on the way down clears the
    // bar above: drawing at it is what this code did before the slack existed, and it is a better answer
    // than a refusal when the card was never contended.
    bool have_plain_fit = false;
    std::uint32_t plain_w = 0U, plain_h = 0U;
    std::uint64_t plain_need = 0U;
    std::uint64_t plain_peak = 0U;
    ImageInterludeRunner::Fit plain_fit{};
    // The record of that canvas beside its two numbers. Every term the fallback below restores travels
    // together with the job it was priced from, because `prepared` is what the device step is handed: a
    // fallback that restored the canvas, the sum and the peak from the plain rung while `prepared` still
    // carried the floor rung the walk had walked to would draw the picture at one canvas and reserve,
    // probe and price it at another.
    img::PreparedJob plain_prepared{};
    // The need and the one step of the walk, named ONCE: the shortfall net inside the interlude below
    // makes this same walk again, on the bytes the yield actually delivered, and two copies of this
    // arithmetic is exactly how a canvas and a need would learn to disagree.
    // The job the walk decides on, and the two numbers it decides on, all from ONE family call at ONE
    // canvas. `prepared` is the record the device step runs, so the job that is drawn IS the job that was
    // priced -- same canvas, same rows, same artifact reading. `need` is the ledger's sum: the yield gate,
    // the walk's bar and the net's comparator all compare it, and it INCLUDES the committed peak, because
    // the pipeline holds that buffer for the whole job beside the loop's own live set. `peak` is that same
    // prepared record's largest single allocation, which the device step is handed, so the bytes the
    // admission reserved for the peak and the bytes the lane allocates are one figure.
    //
    // Every rung of the walk re-prepares, because the canvas is an INPUT to the family's price and a peak
    // left over from a bigger canvas is a reservation the job never asked for. The family reads its
    // artifact's declarations once per process and caches its renders, so a rung costs arithmetic, not IO.
    img::PreparedJob prepared = prepare_job(ask);
    const auto price = [&](std::uint32_t w, std::uint32_t h) {
        img::PreparedJobRequest rung = ask;
        rung.width  = w;
        rung.height = h;
        prepared    = prepare_job(rung);
        need        = family_.need(prepared);
        // Zero is the seam's own "this cannot be priced" (need() is noexcept, so it can say nothing more).
        // An admission that reserves nothing for a job that has weights, sequences and a decode is the OOM
        // this ledger exists to make impossible, so the job is refused AT the admission with the 500 named
        // for the field, and never served.
        if (need == 0ULL) {
            throw ApiException{ApiError{500, "server_error",
                                        "the image job cannot be sized: the family priced it at zero bytes",
                                        "image", "image_need_unpriceable"}};
        }
        peak = prepared.predicted_peak_bytes;
    };
    // The sum at a canvas the job is NOT being prepared at: the two comparisons below ask for the floor and
    // for the asked canvas, and keep neither record. The same family call, so the two sides of the
    // comparison are priced by one arithmetic.
    const auto sum_at = [&](std::uint32_t w, std::uint32_t h) {
        img::PreparedJobRequest rung = ask;
        rung.width  = w;
        rung.height = h;
        const img::PreparedJob job = prepare_job(rung);
        const std::uint64_t    sum = family_.need(job);
        if (sum == 0ULL) {
            throw ApiException{ApiError{500, "server_error",
                                        "the image job cannot be sized: the family priced it at zero bytes",
                                        "image", "image_need_unpriceable"}};
        }
        return sum;
    };
    const auto step_down = [canvas_step](std::uint32_t& side) {
        side = side > kVramCanvasFloorPx + canvas_step ? side - canvas_step : kVramCanvasFloorPx;
    };
    // Whether trading canvas for bytes is a real trade at this size. The need is dominated by a resident
    // term that does not move with the picture, so under roughly 1024 a smaller canvas asks for the same
    // memory: walking there costs a probe per step and finds the same number every time, and until
    // 2026-11-05 the refusal at the end of it advised exactly that walk. Measured: 768x768 and 640x640
    // both need 3701 MiB.
    const std::uint32_t asked_w = effective.width, asked_h = effective.height;
    const bool canvas_is_the_lever =
        sum_at(kVramCanvasFloorPx, kVramCanvasFloorPx) < sum_at(asked_w, asked_h);
    for (;;) {
        price(effective.width, effective.height);
        fit  = runner_->probe(need, kInterludeMarginBytes);
        if (fit.fits) {
            const std::uint64_t promise = fit.freed_bytes_expected + fit.device_free_bytes;
            const std::uint64_t gate    = need + kInterludeMarginBytes + fit.headroom_bytes;
            if (promise >= gate + kVramWalkSlackBytes) { break; } // the card can pay for this and spare
            if (!have_plain_fit) {                                // the largest canvas that cleared the gate
                have_plain_fit = true;
                plain_w        = effective.width;
                plain_h        = effective.height;
                plain_need     = need;
                plain_peak     = peak;
                plain_fit      = fit;
                plain_prepared = prepared;
            }
        } else if (fit.expert_pool_frozen_by_lease && !have_plain_fit) {
            // The only "no" that is not evidence. The yield plan keeps the frame pool whole while the LLM
            // holds a residency lease, so this promise is KV-only and the shortfall is measured against a
            // yield this job would never ask for: an interlude begins by taking the ring back
            // (begin_image_quiesce) and yields the frames after that. Refusing here threw away pictures the
            // same server draws in 44 s once the chat is quiet -- measured, 18 refusals against 26
            // successes in one instance, every one of them 1-32 ms and none of them ever reaching the
            // quiesce that would have answered. So submit at the canvas that was ASKED and let the net
            // inside the interlude decide on the bytes the yield ACTUALLY delivered: it refuses, before the
            // first allocation, when even the floor is unpayable. It is the authority precisely because it
            // is not a snapshot of somebody else's yielded card.
            effective.width  = asked_w;
            effective.height = asked_h;
            price(asked_w, asked_h);
            break;
        }
        if ((effective.width <= kVramCanvasFloorPx && effective.height <= kVramCanvasFloorPx) ||
            !canvas_is_the_lever) { // nothing left to trade: decide here, once
            if (have_plain_fit) { // nothing ever beat the gate by the slack: take the biggest that cleared it
                effective.width  = plain_w;
                effective.height = plain_h;
                need             = plain_need;
                peak             = plain_peak;
                fit              = plain_fit;
                prepared         = plain_prepared;
                break;
            }
            throw_vram_insufficient(need, fit, canvas_is_the_lever, peak);
        }
        if (effective.width >= effective.height) { step_down(effective.width); }
        else                                      { step_down(effective.height); }
    }

    StoredImageJob record;
    record.id       = next_job_id(now);
    record.state    = ImageJobState::Queued;
    record.created  = now;
    record.progress = std::make_shared<ImageJobProgress>();
    // The canvas the HOST walk settled on, written by put() here -- before the interlude, whose own net
    // (below) can still step it down on the bytes the yield actually delivers. So this is not yet the
    // picture the client gets back; the one terminal advance on the way to Succeeded rewrites
    // width/height to the canvas that was really drawn, so a served record never advertises a canvas
    // that never went out on the wire. A job that never reaches Succeeded keeps the canvas the host
    // walk settled on: it served no picture, so its record is the ask a replay would resend.
    // `prompt_enhance_outcome` is the reason, not the request field: the field would say what the client
    // asked and leave the four legitimate auto skips identical in the log.
    record.request  = nlohmann::json{{"prompt", effective.prompt},
                                     {"width", effective.width},
                                     {"height", effective.height},
                                     {"steps", effective.steps},
                                     {"seed", seed},
                                     {"prompt_enhance_outcome", to_string(enhancer_outcome)}};
    // The strict gate, on the probe's readings and with NOTHING stored and no door closed: a job whose weight
    // cache cannot be page-locked is refused as an admission refusal, beside the canvas walk's own 503s, so
    // the chat is never quiesced and no job record is born dying for a picture this card would paint five
    // times slower. Off (the default) the lane serves it and the interlude's own line reports what the loan
    // delivered.
    //
    // The price is what the loan can PAY, not what the tier holds. The free page-lock room alone is near zero
    // on a card whose chat tier claimed the page-lock budget at startup (measured: 47156 MiB claimed of
    // 48832, 651 MiB free, a 6658 MiB cache), so the loan is priced in -- the owner's ruling of 2026-12-28.
    // `HostExpertTier::shrink` bills its byte budget on the PAGEABLE records FIRST, which give back no
    // page-lock room at all, so the lane pays for that set ON TOP of its shortfall, in its own ask
    // (device_lease.cpp's lend_host_pin): a gate that subtracted the records from the shortfall would refuse a
    // picture the loan can pay for, which is exactly what the 18:58:35 refusals did. The published split is
    // what makes the price known here, and it is an estimate, not a promise: the loan measures its own rounds
    // on the tier's pinned total, and the grant the interlude hands back is what authorises the draw.
    // The margin the interlude
    // adds to its own ask (kHostPinMargin) is the loan's headroom, not part of the cache's price, so the gate
    // does not demand it. A release the driver has not taken means the tier cannot lend right now: that is an
    // admission refusal too, rather than a quiesced chat and a loan that throws.
    const std::uint64_t room        = fit.host_pin_room_bytes;
    const std::uint64_t shortfall   = prepared.host_pin_bytes > room ? prepared.host_pin_bytes - room : 0;
    // The whole shortfall can reach the pinned chunks, because lend_host_pin drains the tier's pageable records
    // in their own ask before it bills the shortfall: shrink spends its byte budget on the records first, and
    // paying for them on top is what keeps them out of the pinned half of the ask. The reach is bounded by what
    // the tier can retire above its floor, and that bound is what the refusal has to tell: printing the whole
    // shortfall here claimed a loan the tier cannot give, in the one case the message exists for.
    const std::uint64_t for_chunks =
        fit.host_pin_lendable_bytes < shortfall ? fit.host_pin_lendable_bytes : shortfall;
    const std::uint64_t host_pin_coverable = room + for_chunks;
    // A release in flight stops the TIER, so it only matters when the job needs the tier: a cache the machine
    // can page-lock from its own free room is nobody's refusal. The flag is broader than chunk frees anyway
    // (`HostExpertTier::releasing()` reports the record decommits of a RAM shrink too, which move no
    // page-lock budget), so a release during ordinary chat pressure must not become a 503 for a healthy job.
    const bool needs_loan = prepared.host_pin_bytes > room;
    // The doors the Program published (the tier not quiet, no RAM monitor) say the same thing as a release in
    // flight: the tier cannot lend RIGHT NOW. They refuse only a job that needs the loan, and they are named
    // as the SET the published bit covers -- the Program publishes one bit for six conditions, so the
    // refusal can list them and cannot tell which one it met. The Program deliberately does not zero the
    // estimate for a busy moment, because the publish is event-gated and a stale zero would refuse healthy
    // pictures for the rest of a quiet chat.
    const bool loan_blocked = fit.host_pin_release_in_flight || fit.host_pin_doors_shut;
    // A refusal on the BLOCK prints the cover the machine can reach right now, and while the tier is blocked
    // that is the free room alone: the loan is not on the table. Printing the priced total there writes
    // "needs 6658 MiB ... can page-lock 6658 MiB" on a job the price did not refuse, and that reads as a
    // machine that offered exactly what the job needed -- the look the rounding rule exists to prevent.
    const std::uint64_t printed_coverable =
        (needs_loan && loan_blocked && room < host_pin_coverable) ? room : host_pin_coverable;
    if (strict_host_pin_ &&
        (prepared.host_pin_bytes > host_pin_coverable || (needs_loan && loan_blocked))) {
        throw ApiException{ApiError{503,
                                    "server_error",
                                    // The need is ceiled and the coverable floored: a refusal must never print
                                    // two equal numbers and look like the machine offered what the job needed.
                                    "the image job needs " +
                                        std::to_string((prepared.host_pin_bytes + kMiB - 1) / kMiB) +
                                        " MiB of page-locked host RAM for its weight cache and this machine can"
                                        " page-lock " +
                                        std::to_string(printed_coverable / kMiB) +
                                        " MiB for it (" +
                                        std::to_string(room / kMiB) +
                                        " MiB free right now, " +
                                        std::to_string(fit.host_pin_lendable_bytes / kMiB) +
                                        " MiB lendable above the expert tier's floor, of which " +
                                        std::to_string(for_chunks / kMiB) +
                                        " MiB reaches the pinned chunks the lane can page-lock; the tier's " +
                                        std::to_string(fit.host_pin_unpinned_bytes / kMiB) +
                                        " MiB of pageable records are billed by its shrink first and buy no"
                                        " page-lock room, so the lane pays for them on top of its " +
                                        std::to_string(shortfall / kMiB) + " MiB shortfall" +
                                        (needs_loan && loan_blocked
                                             ? (fit.host_pin_release_in_flight
                                                    ? "; a release is in flight, so the tier cannot lend now"
                                                    : "; the expert tier is busy right now (no RAM monitor, no"
                                                      " residency, a transaction open, a round open, a stream"
                                                      " holding its slots, or loads pending)")
                                             : "") +
                                        "); the block cache would read from pageable memory, which the strict"
                                        " image lane refuses",
                                    "image", "image_host_pin_insufficient"}};
    }
    store_.put(record);
    {
        const std::lock_guard lock(progress_mutex_);
        last_progress_ = record.progress;
    }

    std::atomic<bool> job_started{false};
    RequestJson response;
    FinishedPicture finished;
    try {
        store_.advance(record.id, JobUpdate{.to = ImageJobState::WaitingForFrontier, .now = now});
        // The fourth argument is the page-locked host RAM the family priced its weight cache at. It is
        // canvas-independent -- the block cache holds the DiT's own weights, not the plane -- so the number
        // the walk's re-pricing settles on and the number asked for here cannot disagree: both are read from
        // the same prepared record the device step runs.
        runner_->run(need, kInterludeMarginBytes,
                     [&](const infernix::ImageInterludeContext& context) -> bool {
                         // What the yield ACTUALLY gave this job, both terms measured after its pools
                         // moved -- not the number the probe above promised. The probe is a guess read off
                         // the live pools while some OTHER draw may be holding those pools yielded, and its
                         // promise can then be gigabytes better than what this job's own yield delivers.
                         // Measured on the deployed engine: a walk that stopped at 2016x2016 on a promise
                         // of 18092 MiB, was handed 14400 MiB plus 479 free, and printed a 503 for a
                         // picture this machine can paint.
                         //
                         // A shortfall is therefore not the end of the request. The card is yielded HERE,
                         // the ceiling is these bytes, and this job has allocated nothing yet -- so the
                         // canvas walks down to the largest one the delivered bytes hold and is DRAWN in
                         // this same interlude, rather than refused so the client can ask again one model
                         // round later. Only a canvas already at the floor the card still cannot pay for is
                         // a refusal, and what it names are the bytes the yield delivered. A shortfall that
                         // the walk cannot answer stops the job BEFORE its first allocation: the LLM
                         // restores through the ordinary failed-job path and stays healthy, instead of the
                         // job discovering the shortage in a kernel.
                         //
                         // The committed peak is asserted on the SAME comparison, because the bytes it prices
                         // are inside the number this comparison prices: the reservation is the decode's
                         // widest plane, which the family's ledger bills its decoder term for, and the
                         // family's pipeline hands the bytes it takes at the drot site to that plane. So a yield that
                         // lands here short of what the job's own buffers cost cannot clear `need + margin`
                         // and is refused -- before the first DiT step, with the peak named in the message.
                         // That is the deployed 1043 s death's 2304 MiB becoming a refusal instead of a late
                         // cudaMallocAsync hope, and it is the same one need_at/step_down pair the host walk
                         // above walks: no second comparator, so the canvas, the need and the peak cannot
                         // learn to disagree, and no term of the account is charged for a buffer the job does
                         // not hold.
                         const std::uint64_t available = context.freed_bytes + context.device_free_bytes;
                         for (;;) {
                             if (available >= need + kInterludeMarginBytes + fit.headroom_bytes) { break; }
                             if (effective.width <= kVramCanvasFloorPx &&
                                 effective.height <= kVramCanvasFloorPx) {
                                 throw_vram_insufficient(
                                     need, ImageInterludeRunner::Fit{.fits = false,
                                                                      .freed_bytes_expected =
                                                                          context.freed_bytes,
                                                                      .device_free_bytes =
                                                                          context.device_free_bytes,
                                                                      .headroom_bytes = fit.headroom_bytes},
                                     canvas_is_the_lever, peak);
                             }
                             if (effective.width >= effective.height) { step_down(effective.width); }
                             else                                      { step_down(effective.height); }
                             price(effective.width, effective.height);
                         }
                         store_.advance(record.id, JobUpdate{.to = ImageJobState::Running, .now = now});
                         job_started = true;
                         // `seed` is the submit-time number above: the same one the record carries, so a
                         // replay of this job asks for the same noise -- and that is all the pairing
                         // promises. It does not promise the picture: the one terminal advance that
                         // rewrites width/height to the canvas the pipeline ACTUALLY drew runs only on the
                         // way to Succeeded (the record-build comment above), so a job that failed
                         // here -- or later in the walk below, on the bytes the yield really delivered --
                         // keeps the canvas the HOST walk settled on. Replaying such a record re-asks at
                         // the pre-interlude host-walk size, which is not the canvas this route was last
                         // asked to draw. Nothing reads it today: every failure advance below carries no
                         // `.request` at all, so the stored canvas of a failed job is used only if
                         // somebody replays it, and the ask a client can still see is `size_asked` on a
                         // SERVED response.
                         // The device work, in the family's hands. The reference VAE encode, the vision
                         // tower, the conditioned text-tower forward, the denoising loop, the decode and
                         // the four-channel mapping all need the yielded VRAM, so they are the family's
                         // device step and they run HERE -- inside the yield, on the stream the interlude
                         // handed this job. That stream crosses the seam erased (a void*): the serving
                         // layer names no device type, and the family casts it back at its own pipeline.
                         // The job that runs is the record `price` last produced, which is the record this
                         // canvas was admitted on, and `peak` is its committed reservation -- re-priced at
                         // every step the net walked, so the number the lane allocates is the one this
                         // canvas was admitted on and the pipeline derives no peak of its own.
                         // The lease, not the snapshot, is the authority on the loan. The gate above priced
                         // the job on the Program's PUBLISHED estimate (the tier's last shrinkable walk), and
                         // the blackout of 2026-12-28 14:19-14:47 measured what an estimate is worth when the
                         // chat reloads its experts between the publish and the shrink: the gate agreed to a
                         // 6658 MiB loan, the tier gave back 0 MiB, and the 14:35:15 pass drew with 4113 MiB
                         // of its block cache in pageable memory (objects 151/288, INCOMPLETE) while the
                         // strict lane's whole promise is that it never does that. A published number
                         // informs the admission; the number that AUTHORISES a strict draw is the grant the
                         // interlude measured behind the closed door -- the rule `device_free_bytes` above
                         // already follows, applied one floor down to the page-locked host RAM.
                         // The price rounds UP (the message must never name less than what the lane refused
                         // to draw without) and the grant rounds DOWN, exactly as the pre-flight gate ceils
                         // the need and floors the coverable: a refusal that prints two equal MiB numbers
                         // reads as a refusal over nothing. Row 1825 keeps that pairing pinned.
                         if (strict_host_pin_ && prepared.host_pin_bytes > 0 &&
                             context.host_pin_granted_bytes < prepared.host_pin_bytes) {
                             throw ApiException{ApiError{
                                 503, "server_error",
                                 "the image job's block cache is priced at " +
                                     std::to_string((prepared.host_pin_bytes + kMiB - 1) / kMiB) +
                                     " MiB of page-locked host RAM and the expert tier's lease granted " +
                                     std::to_string(context.host_pin_granted_bytes / kMiB) +
                                     " MiB for it, so the cache would read from pageable memory, which the"
                                     " strict image lane refuses",
                                 "image", "image_host_pin_insufficient"}};
                         }
                         const auto drawn = family_.execute(prepared, context.image_stream,
                                                             record.progress);
                         if (!drawn.has_value()) {
                             // The family's own words travel to the client and the stored record, exactly
                             // as the exception the production executor threw used to; which of the three
                             // 500s the route answers with is decided by the KIND below, never by those
                             // words, and the kind is logged beside them so the terminal can say what the
                             // client's answer does not.
                             log_family_words("execute", drawn.error().message);
                             throw ImageJobExecutionFailed{drawn.error().kind, drawn.error().message};
                         }
                         finished = *drawn;
                         // The grant's other consumer, on the lane's side of the seam: the engine's
                         // "engine | host pin lease" line names what the tier gave, and this is the size the
                         // DRAW actually had to work with. A grant below the family's price means the block
                         // cache fell back to pageable memory -- the slow route, and the one the lease exists
                         // to remove. Said here, a picture that took minutes reads as a loan that came up
                         // short, not as noise; the fallback itself stays the default (the lane's own
                         // accounting in the pipeline counts what was pinned). On the strict flag this line
                         // is unreachable for a short grant: the check above refused the draw on the same
                         // number, so a warn here is the operator's own choice, made below.
                         if (prepared.host_pin_bytes > 0 && logger_ != nullptr &&
                             context.host_pin_granted_bytes < prepared.host_pin_bytes) {
                             logger_->warn("image host pin | the draw was granted {} MiB of page-locked room "
                                           "for a cache priced at {} MiB: the shortfall draws pageable",
                                           context.host_pin_granted_bytes / kMiB,
                                           prepared.host_pin_bytes / kMiB);
                         }
                         store_.advance(record.id, JobUpdate{.to = ImageJobState::Restoring, .now = now});
                         return true;
                     },
                     prepared.host_pin_bytes);
        // The paused window ends with the last byte the DEVICE had to touch. The PNG encode, the
        // base64 and the disk write are host work the yielded VRAM has no opinion about, so they run
        // here -- after the engine reported the LLM restored (bundle B fas 1). A failure in this block
        // is still a failed job whose restoration was confirmed: 500 image_generation_failed.
        const auto png = media::encode::encode_png_rgba8(finished.width, finished.height, finished.rgba);
        save_generated_image(record.id, png);
        // The pipeline reported (steps + VAE)/100; the written picture is the job's last unit.
        if (record.progress) { record.progress->advance(100); }
        response = request.response_format == ImageResponseFormat::Url
                     ? make_openai_image_url_response(now, {std::string(artifact_url_base) + record.id})
                     : make_openai_image_response(now, {base64_encode_bytes(png)});
        // Additive on the OpenAI image response, and the reason a client that never polls still learns
        // which decision it got: the synchronous route is all some clients use, and the status object is
        // only what the artifact route serves while no picture file exists. Advertised in
        // /v1/capabilities image_edit.prompt_enhancer.reported_as, so nobody has to know it exists.
        response["prompt_enhance_outcome"] = to_string(enhancer_outcome);
        // The canvas the picture IS, named only when the card made it differ from the canvas the request
        // named -- so the ordinary answer stays the byte-exact OpenAI object, and a swapped one cannot be
        // mistaken for it. `finished` is the truth the pipeline handed back, not what was asked of it.
        // Advertised in /v1/capabilities image_generation.canvas.vram_downgrade.
        if (const std::string drawn = std::to_string(finished.width) + "x" + std::to_string(finished.height);
            drawn != std::to_string(asked_width) + "x" + std::to_string(asked_height)) {
            response["data"][0]["size"]       = drawn;
            response["data"][0]["size_asked"] = std::to_string(asked_width) + "x" + std::to_string(asked_height);
        }
        // The record was written by put() before the interlude, so its request still names the canvas the
        // host walk settled on. The net inside the interlude may have stepped it further down on the bytes
        // the yield actually delivered, and the picture the client got back -- which is what the response
        // above names -- is `finished`. Hand the record that same canvas here, in the one terminal advance
        // the job already makes; no second move, and no request at all when the walk never stepped.
        nlohmann::json served_request;
        if (record.request.value("width", 0ULL) != static_cast<std::uint64_t>(finished.width) ||
            record.request.value("height", 0ULL) != static_cast<std::uint64_t>(finished.height)) {
            served_request          = record.request;
            served_request["width"]  = finished.width;
            served_request["height"] = finished.height;
        }
        store_.advance(record.id,
                       JobUpdate{.to = ImageJobState::Succeeded, .now = now,
                                 .response = nlohmann::json::parse(response.dump()),
                                 .request  = served_request});
        return response;
    } catch (const std::exception& error) {
        const std::string message  = error.what();
        const auto failure         = nlohmann::json{{"message", message}};
        const bool degraded        = !runner_->is_available();
        // A refusal that already carries its own public code is the client's answer as it stands: renaming
        // it to "the job failed" would hide the fix. Two refusals are raised inside the interlude on a
        // measurement the pre-flight probe could not make -- the bytes the yield really delivered, and the
        // page-locked grant the tier's lease really gave -- and both name the resource the client can act on.
        if (const auto* api = dynamic_cast<const ApiException*>(&error);
            api != nullptr && (api->error().code == "image_vram_insufficient" ||
                               api->error().code == "image_host_pin_insufficient")) {
            try {
                store_.advance(record.id,
                              JobUpdate{.to = ImageJobState::Failed, .now = now, .error = failure});
            } catch (const ApiException&) {
                // A terminal race: the stored terminal state wins, the client still gets the refusal.
            }
            throw;
        }
        const bool in_flight_claim = dynamic_cast<const ImageInterludeInFlight*>(&error) != nullptr;
        // A third party to the same contract: the card was never handed over because the LLM did not reach
        // a safe point in time. Nothing began, so nothing failed -- and a 500 here told the model the draw
        // was broken, which is how it ended up redrawing its own prompt instead of asking again.
        const bool busy_claim = dynamic_cast<const ImageInterludeBusy*>(&error) != nullptr;
        try {
            if (in_flight_claim || busy_claim) {
                store_.advance(record.id, JobUpdate{.to = ImageJobState::Failed, .now = now,
                                                    .error = failure});
            } else if (degraded) {
                // The C5 state machine: restoration could not be confirmed. Both failures are kept.
                store_.advance(record.id, JobUpdate{.to = ImageJobState::FailedEngineDegraded, .now = now,
                                                    .error = failure, .restoration_error = failure});
            } else {
                store_.advance(record.id, JobUpdate{.to = ImageJobState::Failed, .now = now,
                                                    .error = failure});
            }
        } catch (const ApiException&) {
            // A terminal race (an earlier cancellation): the stored terminal state wins.
        }
        if (in_flight_claim) {
            throw ApiException{ApiError{429, "rate_limit_error", message, "", "image_interlude_in_flight"}};
        }
        if (busy_claim) {
            throw ApiException{ApiError{429, "rate_limit_error", message, "", "image_interlude_busy"}};
        }
        if (degraded) {
            throw ApiException{ApiError{503, "server_error", message, "", "image_engine_degraded"}};
        }
        if (job_started) {
            // The job ran and the LLM was restored, so the picture simply did not come -- but WHICH answer
            // it is comes from the family, and it is not only for the log: chat_image_tool.cpp hands this
            // code and message to the model as the tool's error result, and "try again" is the wrong
            // advice for a kernel that refused the geometry it was handed. The kind is the family's
            // typology (infernix/image/family.h); an Op rejecting its input's shape or range is a case the
            // host admission should have refused and never did -- ours to fix, and retrying reproduces it
            // -- and an unbindable weight is the artifact lane, not the request. An ordinary draw failure,
            // and anything the family did not classify, is the documented generation failure.
            if (const auto* failed = dynamic_cast<const ImageJobExecutionFailed*>(&error);
                failed != nullptr) {
                switch (failed->kind()) {
                case img::ExecuteFailure::KernelRefused:
                    throw ApiException{ApiError{500, "server_error", message, "image",
                                                "image_request_unservable"}};
                case img::ExecuteFailure::ArtifactBind:
                    throw ApiException{ApiError{500, "server_error", message, "image_artifact",
                                                "image_artifact_failed"}};
                case img::ExecuteFailure::Draw:
                    break;
                }
            }
            throw ApiException{ApiError{500, "server_error", message, "", "image_generation_failed"}};
        }
        throw ApiException{ApiError{503, "server_error", message, "", "image_interlude_failed"}};
    }
}

} // namespace infernix::serve

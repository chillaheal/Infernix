#pragma once

// The synchronous POST /v1/images/generations execution. One validated OpenAI image request
// becomes ONE Engine image interlude (frontier drain + VRAM yield + restoration), one production
// image job on the yielded VRAM, and the OpenAI images response -- returned only after the LLM's
// restoration is confirmed. The lifecycle is recorded in the ImageJobStore
// (Queued -> WaitingForFrontier -> Running -> Restoring -> Succeeded / Failed /
// FailedEngineDegraded); the synchronous wire does not expose cancellation or retrieval.
//
// Host-testable seams: the interlude behind ImageInterludeRunner (production: infernix::Engine) and the
// picture behind ONE family -- infernix::image::ImageFamily's prepare (host: the family renders the
// prompt, sizes the canvas, refuses what it cannot serve and prices the sequences), need (the VRAM the
// prepared job takes, from the artifact's own topology) and execute (the device work inside the yield,
// ending at the finished pixels). This file names no model, no tokenizer, no tower, no VAE, no DiT and no
// artifact: a second family is a file in plugins/image/families and one case in the switch that hands it
// out, and nothing here learns its name. Every request is first priced by the family and probed against
// the yield it would need: a job that cannot fit is refused BEFORE the LLM quiesces. A second concurrent
// request is told the interlude is already in flight (429); a Degraded engine answers 503 until the
// process restarts (the recovery unit the C5 state machine defines).

#include "infernix/engine.h"
#include "infernix/image/family.h"            // the family: the steps a job runs and the limits it draws with

#include <nlohmann/json.hpp>

#include "serve/image_job_store.h"
#include "serve/openai_images.h"
#include "serve/prompt_enhancer.h"
#include "serve/reference_image.h"
#include "serve/request_json.h"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace spdlog {
class logger;
}

namespace infernix::image {
// The family's three steps are behind family.h's std::expected gate, which this tree's C++20 targets do
// not open -- and this header is included by C++20 translation units (the HTTP routes, the capability
// document, the injected chat tool, the chat handlers). The service only HOLDS a reference to the family
// and hands it to the two lane files that call its steps, which are compiled at C++23
// (target_compile_features in src/serve/image_lane.sources.cmake), so a forward declaration is all a C++20
// consumer needs: it can pass a family it cannot inspect, which is exactly the layering -- a route has no
// business reading a family's steps, and a route that could would be one step away from naming a model.
struct ImageFamily;
} // namespace infernix::image

namespace infernix::serve {

// Thrown when another interlude already owns the VRAM yield. A type, not a message match: the HTTP
// surface (429 image_interlude_in_flight) must not depend on the words a Program happens to use.
struct ImageInterludeInFlight : std::runtime_error {
    ImageInterludeInFlight() : std::runtime_error("image interlude: another interlude is already in flight") {}
};

// Thrown when the Program could not reach a yieldable frontier in time: it closed the submit door, the LLM
// did not come to a safe point inside the deadline, and begin_image_quiesce cleanly unwound -- nothing moved,
// the LLM kept serving, and only this image job was rejected. That is contention, not a malfunction: a
// client told "failed" retries a draw that never began, while a client told "busy" retries the SAME request
// and gets the picture. A type for the same reason as above -- the HTTP contract must not read the Program's
// prose.
struct ImageInterludeBusy : std::runtime_error {
    ImageInterludeBusy()
        : std::runtime_error("image interlude: no yieldable LLM frontier within the deadline") {}
};

// The finished picture as the family's device work leaves it: RGBA8 bytes on the host, exactly what the
// PNG encoder consumes. This is the boundary the LLM's pause ends at -- the encode, the base64 and the
// disk write are host work that costs the resident model nothing and therefore happen after the interlude
// has restored it (bundle B fas 1). It is the family's own record (include/infernix/image/job_types.h),
// named here for this namespace's callers and the route's suite; the service defines no picture type of
// its own, because a serving-side copy of the bytes a draw produces is a second answer to what was drawn.
using infernix::image::FinishedPicture;

// The serve-side name of the family's four-channel picture mapping (infernix/image/job_helpers.h, which
// the families compile too): the checkpoint's image autoencoder is a FOUR-channel one and the reference
// pipeline hands all four decoded channels straight to its PIL conversion, so the picture's alpha IS the
// fourth channel, never a constant. `channels` is the job's channel-major [-1,1] plane and the result is
// the RGBA8 bytes with the reference's denormalize-then-round mapping. One definition of those bytes, in
// the image layer; this is the name the route's own suite pins.
[[nodiscard]] std::vector<std::uint8_t> rgba_from_generated_channels(const std::vector<float>& channels,
                                                                     std::uint32_t width,
                                                                     std::uint32_t height);

// What the server finally decided about the rewriter -- the answer to the question the capability
// document's `when_auto` clause raises. Until 2026-11-01 the four ways an `auto` request can end up
// drawn from the client's own words were indistinguishable from outside: the card-shortage one surfaced
// only because a probe timed two identical requests against a live server and a capability sentence
// turned out to be false. A skip is legitimate (delegating that judgement is what auto IS), so it is
// RECORDED and reported rather than merely allowed -- "skipped_no_rewriter" versus "skipped_no_device"
// is the difference between a deployment missing a sidecar and a deployment whose card is too tight.
// These strings are the wire values, and the capability document lists them by CALLING to_string, so the
// document can never advertise an outcome the server does not write.
enum class EnhancerOutcome : std::uint8_t {
    Off,                     // absent, false, or prompt_enhance: off
    SkippedNoReference,      // auto, but PE-I2I has no picture to read
    SkippedAlreadyRewritten, // auto, but the instruction already addresses <imageN>
    SkippedNoRewriter,       // auto, but no sidecar answers healthy()
    SkippedNoDevice,         // auto, but the yield cannot cover the rewriter's reserve
    Applied,                 // the rewrite ran; its words are what the picture was drawn from
};

// The wire value for one outcome. The default branch exists for a value no enumerator produces today:
// a reader gets "unknown" rather than being told "off", which would be a different claim.
//
// Inline HERE, not defined in the .cpp: a definition there lands inside that file's anonymous namespace,
// and a call from the same translation unit then matches two functions (C2668), the header's and the
// file-local one. One definition, at the one scope both the record and the capability document see.
[[nodiscard]] inline const char* to_string(EnhancerOutcome outcome) noexcept {
    switch (outcome) {
        case EnhancerOutcome::Off:                     return "off";
        case EnhancerOutcome::SkippedNoReference:      return "skipped_no_reference";
        case EnhancerOutcome::SkippedAlreadyRewritten: return "skipped_already_rewritten";
        case EnhancerOutcome::SkippedNoRewriter:       return "skipped_no_rewriter";
        case EnhancerOutcome::SkippedNoDevice:         return "skipped_no_device";
        case EnhancerOutcome::Applied:                 return "applied";
    }
    return "unknown";
}

// Seam over Engine's image interlude; the host test runs the job inline on a fake context.
class ImageInterludeRunner {
public:
    virtual ~ImageInterludeRunner() = default;
    [[nodiscard]] virtual bool supports_interlude() const noexcept = 0;
    [[nodiscard]] virtual bool is_available() const noexcept       = 0;

    // Whether a job needing `target_bytes` (+ `margin_bytes`) fits, answered WITHOUT quiescing the LLM.
    // The service refuses on this before the submit door closes, and keeps `freed_bytes_expected` to
    // check what the yield actually delivered against what the plan promised.
    struct Fit {
        bool fits = false;
        // Copied from ImageYieldProbe: the no was produced by a frame pool the LLM is holding, so it is a
        // blind no and the walk must not shrink the canvas on it. See the walk in generate().
        bool expert_pool_frozen_by_lease = false;
        std::uint64_t freed_bytes_expected = 0;
        std::uint64_t device_free_bytes    = 0;
        std::uint64_t headroom_bytes       = 0;
        // Page-locked host RAM the chat model's offloaded expert tier could lend the job's weight cache
        // (0 = nothing to lend: a model whose experts stay resident, or a chat with no tier). A picture's
        // DiT block cache needs it: sourced from pageable RAM, the copy stream's H2D goes through a
        // driver-side bounce that cannot overlap the block's compute, which is the difference between a
        // 40 s and a 200 s denoise loop on the same card. Never a refusal on its own -- the loan is
        // requested by the interlude and measured afterwards, so this number only INFORMS the log and the
        // pre-flight gate. It is a published snapshot, not a guarantee: the chat can reload its experts
        // between the publish and the shrink, and the measured blackout of 2026-12-28 shows a gate that
        // agreed on a snapshot the tier could not pay. What AUTHORISES a strict draw is the grant the
        // interlude hands the job (ImageInterludeContext::host_pin_granted_bytes), which generate()
        // compares against the price inside the interlude, before it asks the family for the device step.
        std::uint64_t host_pin_room_bytes  = 0;
        // What the tier can lend ON TOP of that room (see ImageYieldProbe::host_pin_lendable_bytes). The strict
        // gate prices the job on the sum: room alone is near zero on a card whose chat tier holds the page-lock
        // budget, which is the case the loan exists for.
        std::uint64_t host_pin_lendable_bytes = 0;
        // The tier's committed pageable records, which `shrink` bills its byte budget on BEFORE the pinned
        // chunks and which buy no page-lock room. The lane pays for them ON TOP of its shortfall (their own
        // ask in device_lease.cpp), so the gate counts the WHOLE shortfall as reaching the chunks and uses
        // this number only to name the pageable set in the refusal.
        std::uint64_t host_pin_unpinned_bytes = 0;
        // A release the driver has not taken yet: the tier cannot lend during it, so strict mode refuses at
        // admission instead of quiescing the chat for a loan that cannot land.
        bool host_pin_release_in_flight = false;
        // The loan's doors shut at the Program's last publish (the tier is not quiet, no RAM monitor): the
        // same refusal, said as the doors rather than as a lendable of zero.
        bool host_pin_doors_shut = false;
    };
    [[nodiscard]] virtual Fit probe(std::uint64_t target_bytes, std::uint64_t margin_bytes) = 0;

    // `host_pin_bytes` is the page-locked host RAM the job's weight cache needs, carried to the Engine so
    // the interlude can borrow it from the chat model's expert tier for the duration of the job. No
    // default: a lane that runs a picture always knows the price its family measured, and a silent zero
    // there is the slow route chosen by an omission.
    virtual std::uint64_t
    run(std::uint64_t target_bytes, std::uint64_t margin_bytes,
        const std::function<bool(const infernix::ImageInterludeContext&)>& job,
        std::uint64_t host_pin_bytes) = 0;
};

// Production runner over the live Engine.
[[nodiscard]] std::unique_ptr<ImageInterludeRunner> make_engine_interlude_runner(infernix::Engine& engine);

// Standard-alphabet base64 (no line breaks), shared by the image route and its tests.
[[nodiscard]] std::string base64_encode_bytes(std::span<const std::uint8_t> bytes);

// Where a finished picture lives: the `images` collection under the engine's working directory, named
// after the stored job id (img-<created>-<sequence>). This is the single authority on that location --
// the writer here and the GET /v1/images/<id> route both resolve through it. An id that is not the
// job-id shape resolves to an empty path, so a request can never turn a name into a path.
[[nodiscard]] std::filesystem::path generated_image_path(std::string_view id);

// Reads a finished picture back off the same path. This is how the chat tool's `image` argument turns
// into a reference: the picture the model names is this server's own file, not something it can paste.
// Empty when `id` is not an id the artifact route serves, when the file cannot be read, or when it is
// larger than `kMaximumImageInputBytes` -- the caller cannot tell those apart and must not claim to:
// the picture is simply not available to draw from (never drawn here, or retired by the retention
// sweep), which is what the tool tells the model.
[[nodiscard]] std::vector<std::uint8_t> load_generated_image(std::string_view id);

// What one retention pass removed, for the log line the caller reports.
struct ImageRetentionResult {
    std::size_t files = 0;
    std::uint64_t bytes = 0;
};

// One pass of the retention policy over the same `images` collection the writer uses: a picture older
// than `retention` is deleted when the job that drew it is terminal, or when no job names it any more
// (its record aged out long before the file's URL was ever promised to expire). Three things keep the
// sweep from being a janitor with a broad broom: only names that are this route's own job-id shape are
// looked at, so a file another program put in the directory is not ours to delete; a job that is still
// running is never touched; and `retention` of zero or less means keep everything, which is what the
// server does when it starts with the retention switched off. A missing directory is the ordinary
// state before the first picture, not an error. `now` is the caller's clock so the policy is testable
// without waiting a day for the sun.
[[nodiscard]] ImageRetentionResult sweep_generated_images(
    ImageJobStore& store, std::chrono::seconds retention, std::chrono::system_clock::time_point now);

// Runs that sweep once when the server starts and then every hour, until the object goes away -- which
// is the server's own shutdown order, so no sweep is ever running against a store it reads. The hourly
// interval is part of the policy, not a knob: a picture's URL is promised for its retention, and an
// hour is how loosely that promise may then be kept.
class GeneratedImageRetention {
public:
    GeneratedImageRetention(ImageJobStore& store, std::chrono::seconds retention,
                            std::shared_ptr<spdlog::logger> logger);
    ~GeneratedImageRetention();

    GeneratedImageRetention(const GeneratedImageRetention&)            = delete;
    GeneratedImageRetention& operator=(const GeneratedImageRetention&) = delete;

    // The policy's own pass, exposed so a caller (and a test) may run it without owning a thread.
    [[nodiscard]] ImageRetentionResult sweep_now();

private:
    void run_loop();

    ImageJobStore& store_;
    std::chrono::seconds retention_;
    std::shared_ptr<spdlog::logger> logger_;
    std::mutex mutex_;
    std::condition_variable wake_;
    bool done_ = false;
    std::thread thread_;
};

class ImageGenerationService {
public:
    // Everything this process serves pictures with, in the objects the lane hands it once at startup
    // (src/serve/image_startup.cpp builds them, and apps/serve/main.cpp makes the one call per process).
    // The service owns no model, no artifact, no tokenizer and no device code, so it has nothing to be
    // given beyond these: it validates against `family.constants`, yields the card through `runner`,
    // records every transition in `store`, asks `family` to prepare, price and draw, and gates the
    // rewrite on `enhancer`.
    //
    // `runner` is the VRAM yield the picture is drawn inside (production: infernix::Engine). Null -- as
    // every field may be -- is the documented 503 image_generation_not_configured, and it keeps is_
    // configured() false so a serve that could never draw a picture never advertises one.
    // `store` is the job record every lifecycle transition is written to, and the source of the GET
    // /v1/images/<id> status object. A reference: the store outlives the service, and both are process
    // objects made by startup.
    // `family` is the selected picture family: the three steps a job runs (prepare, need, execute) and the
    // advertised contract those steps' limits are read from. A reference, never a copy and never defaulted,
    // for one reason: the contract /v1/capabilities publishes, the request parsers enforce, the injected
    // chat tool quotes and this admission sizes on is THE SAME object -- the one the family's file
    // declares -- and a service that silently picked a family would advertise one set of limits behind a
    // pipeline built from another. The family is named once, by the operator's --image-family, resolved
    // once in src/serve/image_startup.cpp, and every consumer is handed THAT one; there is no second
    // resolution and no default family anywhere on this path.
    // `enhancer` is the family's prompt enhancer sidecar (serve/prompt_enhancer.h). Null -- or set but not
    // answering -- keeps `prompt_enhance` on its documented 503, which is why it may be empty: every
    // text-to-image caller and host test gets the text-to-image and edit admission unchanged.
    // `logger` is where the lane's job lines and the family's stage telemetry go (the family was handed the
    // same logger when it was built). The lane owns the terminal panel, so nothing on this path writes raw
    // stderr.
    struct Dependencies {
        std::unique_ptr<ImageInterludeRunner> runner;
        ImageJobStore& store;
        const infernix::image::ImageFamily& family;
        std::shared_ptr<PromptEnhancer> enhancer;
        std::shared_ptr<spdlog::logger> logger;
        // Refuse a job whose weight cache cannot be page-locked, on the probe's free room PLUS what the
        // chat model's tier can lend above its floor -- the operator's choice
        // (INFERNIX_TMP_IMAGE_PIN_STRICT), off by default. A pageable
        // cache is not a failure: it is the same picture drawn with a block loop that cannot overlap its
        // uploads, measured at 204.8 s of a 231.3 s job on the deployed card against 40 s pinned. Off, the
        // lane serves it and the interlude's own line records what the loan delivered; on, an operator who
        // would rather have no picture than a slow one gets a 503 image_host_pin_insufficient.
        // The refusal has two sites, and the chat pays for them differently. The PRE-FLIGHT gate asks the
        // PUBLISHED snapshot and answers BEFORE the submit door closes, so the chat is never quiesced for a
        // job that was never going to run. The LEASE-TIME check asks the GRANT the interlude measured
        // behind the closed door and answers before the device step -- after the drain and the shrink, which
        // costs the chat one quiesce. It exists to keep the lane's own promise, and it does: the blackout of
        // 2026-12-28 admitted two passes on a snapshot the tier could not pay for, and they drew with ~4 GiB
        // of pageable cache. It is NOT a measured speedup: in that same window the fully pinned 256-block
        // pass took 76999 ms and the pass with 4065 MiB pageable took 40184 ms, and the 204.8 s upload wall
        // of the baseline job did not reproduce. Turning the flag on trades 503s for the promise, not yet for
        // time: why a fully pinned block loop cost MORE there (76999 ms) than the pageable one for the same
        // 53270 MiB (40184 ms) is the open measurement, and its answer decides whether the flag is worth
        // running with.
        bool strict_host_pin = false;
    };

    explicit ImageGenerationService(Dependencies dependencies);

    // The contract this service draws with and publishes, read out of the family it was built over.
    // HttpServer reads it for /v1/capabilities at attach time and the chat hook reads it for the tool
    // schema it injects, so the capability document, the parsers, the admission and the injected tool all
    // quote one object: the one the family's file declares, through the one family this process resolved.
    // Defined in the .cpp, not inline: this header only forward-declares ImageFamily, so reading a member
    // of it here would make every C++20 consumer of this header (the routes, the capability document, the
    // chat handlers) a translation unit that opens the family -- which is the layering the forward
    // declaration exists to keep closed.
    [[nodiscard]] const infernix::image::FamilyConstants& family_constants() const noexcept;

    // False when serve started without the image pipeline: the route answers a documented 503.
    [[nodiscard]] bool is_configured() const noexcept;

    // How many pictures this process is drawing right now, and how long the oldest of them has been
    // going. /health carries both so a supervisor can tell a BUSY engine from a dead one: a chat probe
    // queued behind a two-minute picture times out, and a keepalive that reads that timeout as death
    // taskkills the serve and the picture with it -- which is what happened on 2026-11-01 22:30. The
    // count covers the whole of generate(), the rewriter's sampling included, because the card is held
    // for all of it. Zero means no picture is in flight and the age is reported as 0.
    [[nodiscard]] std::size_t in_flight_jobs() const;
    [[nodiscard]] std::int64_t oldest_in_flight_age_seconds(std::int64_t now) const;

    // Synchronous generation. `now` is the store clock (epoch seconds), stamped as `created`.
    // `artifact_url_base` is the absolute URL prefix of this server's artifact route
    // (http://<host>/v1/images/); a request that asked for response_format "url" receives that prefix
    // followed by the stored job id, which is the picture's durable name on disk.
    // Returns the OpenAI images response object only after the interlude restored the LLM.
    // Every failure ends the stored job terminally and throws ApiException:
    //   503 image_generation_not_configured / image_interlude_unsupported / engine_unavailable
    //   429 image_interlude_in_flight          (another interlude owns the VRAM yield)
    //   503 image_engine_degraded              (Degraded: process restart is the recovery unit)
    //   503 image_interlude_failed             (the job never ran, e.g. a drain-deadline miss)
    //   500 image_generation_failed            (the job itself failed; restoration confirmed)
    //   400 image_too_large / image_decode_failed (the `image` payload exceeded its budget, or is not
    //       a base64 PNG/JPEG the decoders accept; the codec's own words are never echoed)
    RequestJson generate(const OpenAIImagesRequest& request, std::int64_t now,
                         std::string_view artifact_url_base = {});

    // Process-unique stored-job id: img-<created>-<sequence>.
    [[nodiscard]] std::string next_job_id(std::int64_t created);

    // The most recently accepted job's live progress state, or null before the first job. The
    // streaming chat handlers poll it from their HeartbeatTicker while the picture is drawn (the
    // hidden tool round runs before the response, so the request that triggered the job is the
    // one ticker this can ever name).
    [[nodiscard]] std::shared_ptr<ImageJobProgress> last_job_progress() const;

    // The GET /v1/images/<id> status object for a stored job: {"id", "status",
    // "progress_percent"}. Non-terminal jobs report "running"; terminals carry their stored
    // state name ("succeeded", "failed", ...). Null when the id names no job at all (the route
    // keeps its documented 404 for that). The picture itself still answers from the file for
    // succeeded jobs; this object is what an unfinished or failed job exposes.
    [[nodiscard]] nlohmann::json job_status_json(std::string_view id) const;

private:
    std::unique_ptr<ImageInterludeRunner> runner_;
    // Read once from Dependencies at construction, which is where startup read
    // INFERNIX_TMP_IMAGE_PIN_STRICT: the request path never touches the environment.
    const bool strict_host_pin_;
    ImageJobStore& store_;
    // The family this service serves: the steps a job runs and the limits it is admitted on, in one
    // object. A reference, not a copy -- the same reason Dependencies names it as one (see above), and the
    // reason the service has no per-seam provider members left to hold: a family that is a set of
    // independently-injected callbacks is a set of seams a caller can half-fill, and half-filling one of
    // them is an admission that prices a job from a rendering nobody produced.
    const infernix::image::ImageFamily& family_;
    std::shared_ptr<PromptEnhancer> enhancer_;
    std::shared_ptr<spdlog::logger> logger_;
    std::mutex sequence_mutex_;
    std::uint64_t sequence_ = 0;
    mutable std::mutex progress_mutex_;
    std::shared_ptr<ImageJobProgress> last_progress_;
    // One entry per job inside generate(): the token InFlightJob was built with, mapped to the second
    // it started. A map rather than a counter because the age has to survive jobs ending out of order,
    // and std::map's first key is the oldest token, which is the oldest job.
    mutable std::mutex in_flight_mutex_;
    std::map<std::uint64_t, std::int64_t> in_flight_;
    std::uint64_t in_flight_token_ = 0;
};

} // namespace infernix::serve

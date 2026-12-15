#include "serve/image_startup.h"

#include "image/serve/image_module.h"
#include "infernix/image/family.h"
#include "serve/generation_service.h"
#include "serve/http_server.h"
#include "serve/image_generation_service.h"
#include "serve/image_job_store.h"
#include "serve/serve_options.h"

#include <spdlog/logger.h>

#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::serve {

std::unique_ptr<ImageLane> start_image_lane(HttpServer& server, GenerationService& service,
                                            const ServeOptions& options,
                                            const std::shared_ptr<spdlog::logger>& logger) {
    // The lane's attachment is built FIRST, and every ON build gets one: the routes, the advertised model,
    // the /health busy fields, the capability blocks and the chat tool belong to the lane, and they exist
    // whether or not this process was given an artifact to draw with.
    auto lane = std::make_unique<ImageLane>();

    // The lane's own early return, and the only one: with no image artifact this process draws no picture,
    // so nothing below is created -- the store, the enhancer, the service and the sweep stay unmade. The
    // module is made, and it is the documented no-pipeline lane: the routes are registered and answer their
    // 503, and nothing about a picture is advertised (plugins/image/serve/image_module.h keeps that whole
    // list, and the OFF build's answer beside it). That is exactly what the inline code in main.cpp did.
    // The `if` that follows is HEAD's line kept byte for byte and reads the very same option, so the two
    // cannot disagree.
    if (options.image_artifact_path.empty()) {
        lane->module = std::make_unique<ImageModule>(options, server.request_log());
        server.attach_image_module(*lane->module);
        // The advertised id is read, not kept: this lane has no pipeline, so its register_routes answer is
        // the empty string -- which is exactly the fact the line below states, and the reason /v1/models
        // lists the chat model alone.
        (void)lane->module->register_routes(server);
        logger->info("no --image-artifact: the image lane is attached with no pipeline, so the picture "
                     "routes answer image_generation_not_configured and no image model is advertised");
        return lane;
    }

        // The family is resolved before anything is constructed. The operator named it, the switch in
        // infernix/image/family.h is the only thing that hands one out, and an artifact this process
        // was not given a family for is a startup failure rather than a lane that draws with the
        // pipeline of a family nobody chose. Task 2 and Task 3 take the family the rest of the way --
        // the advertised limits, then the three steps -- and the check is in place from the first day
        // so a misnamed family never reaches a running server.
        const auto family_kind = infernix::image::parse_image_family(options.image_family);
        if (!family_kind.has_value()) {
            throw std::runtime_error("image artifact configured without a family: --image-family must name one of " +
                                     std::string(infernix::image::image_family_names_for_help()));
        }
        // Resolved once, here, and everything under this point is built from it: the contract below is
        // the object the request parsers validate against, the document /v1/capabilities publishes, the
        // injected chat tool quotes to the model, and the service admits a job on. family_constants_for
        // is the same one switch image_family_for is, so there is no second place a family could be
        // chosen and no lane that draws with one family's pipeline while advertising another's numbers.
        logger->info("image family {} serving artifact {}", options.image_family,
                     options.image_artifact_path);

        // The family, built over the two paths the operator named. This is the lane's ONE family
        // construction, and it is a STARTUP step, not a request-time one: init_family reads the artifact's
        // declarations and the processor's files NOW, so an artifact that cannot be bound, a component that
        // is missing, and a processor directory without a tokenizer all fail here -- the same shape a bad
        // --image-artifact activation plan already has -- and never surface as a 503 on a server that is
        // already taking traffic. A configured prompt-enhancer sidecar that is not answering is
        // deliberately NOT in that class (below), because losing one field is not a reason to refuse to
        // start.
        auto family = infernix::image::init_family(
            *family_kind,
            infernix::image::FamilyInitOptions{options.image_artifact_path,
                                               options.image_text_processor_path, logger});
        if (!family.has_value()) {
            throw std::runtime_error("image family " + options.image_family + " cannot serve " +
                                     options.image_artifact_path + ": " + family.error());
        }
        // The lane owns the built family (ImageLane::family, declared first so it outlives every reader),
        // and everything below reads THAT object: the contract the request parsers validate against, the
        // document /v1/capabilities publishes and the chat tool quotes to the model, and the three steps
        // the service runs, are fields of one family from one resolution -- not a contract copied from a
        // switch and a pipeline taken from another.
        auto family_owner = std::make_unique<infernix::image::ImageFamily>(std::move(*family));
        const infernix::image::FamilyConstants& constants = family_owner->constants;

        // The synchronous image pipeline: the runner yields the LLM's VRAM through the Engine's interlude,
        // and the family binds the artifact and renders prompts on its own side -- this file names no
        // renderer, no embeds provider, no DiT, no VAE, no vision lane and no executor, because none of
        // those is the serving layer's to hand out. A raw-prompt route that was given no
        // --image-text-processor is a family that cannot render, which is the documented 503 the route
        // answers, not a compiled-in tokenizer standing in for one.
        std::unique_ptr<infernix::serve::ImageJobStore> image_jobs;
        std::unique_ptr<infernix::serve::ImageGenerationService> images;
        // Declared after the store it reads, so the shutdown order is sweep-stopped then store-gone.
        std::unique_ptr<infernix::serve::GeneratedImageRetention> image_retention;
        if (!options.image_artifact_path.empty()) {
            image_jobs = std::make_unique<infernix::serve::ImageJobStore>(64, 256ULL << 20);
            // The family's prompt enhancer is a separate checkpoint in a separate process (it wants
            // about 20 GB of the card the LLM and the DiT also live on), and this is the handle on it.
            // A configured sidecar that is not answering is deliberately NOT a startup failure: the
            // route answers its documented 503 for prompt_enhance and every other request keeps
            // serving, so an operator who starts the worker late -- or not at all -- loses one field.
            std::shared_ptr<infernix::serve::PromptEnhancer> enhancer;
            if (!options.image_prompt_enhancer_url.empty()) {
                enhancer = std::make_shared<infernix::serve::PromptEnhancer>(
                    options.image_prompt_enhancer_url, std::chrono::minutes(15),
                    constants.prompt_enhancer_model);
                logger->info("image prompt enhancer configured at {} ({})",
                             options.image_prompt_enhancer_url,
                             enhancer->healthy() ? "answering" : "not answering now");
            }
            // The whole of what the serving layer hands the pipeline: the yield, the store, the ONE family,
            // the enhancer handle and the logger. The family carries the renderer, the conditioning, the
            // DiT, the VAE, the vision lane and the executor with it, because those are its halves -- the
            // service asks it to prepare a job, to price it and to draw it, and never reaches past those
            // three calls into a model library.
            images = std::make_unique<infernix::serve::ImageGenerationService>(
                infernix::serve::ImageGenerationService::Dependencies{
                    infernix::serve::make_engine_interlude_runner(service.engine()), *image_jobs,
                    *family_owner, std::move(enhancer), logger});
            // The module over the ONE family's service, attached once, and it is the module that registers
            // this process's picture routes and hands back the id it advertises for them -- the artifact's
            // own stem, which is the name a client sends as `model` and the name /v1/models lists.
            lane->module = std::make_unique<ImageModule>(*images, options, server.request_log());
            server.attach_image_module(*lane->module);
            logger->info("image model {} serving the /v1/images routes",
                         lane->module->register_routes(server));
            // A picture's URL is the only handle a chat reply hands out, so the file behind it is kept
            // for a stated number of days and then swept; 0 switches the cleanup off, and the server
            // keeps everything it ever drew.
            if (options.image_retention_days > 0) {
                image_retention = std::make_unique<infernix::serve::GeneratedImageRetention>(
                    *image_jobs, std::chrono::days(options.image_retention_days), logger);
            }
        }
    // The four handles move into the lane in the order ImageLane declares them, which is the destruction
    // contract: ImageLane dies reverse order, so the sweep stops, then the service goes, then the store it
    // read, and the family every one of them read is the last thing standing. The module went in above,
    // where it is declared -- first, so it is the last of the lane to go, and it reads the service the
    // routes it registered draw through.
    lane->family    = std::move(family_owner);
    lane->jobs      = std::move(image_jobs);
    lane->service   = std::move(images);
    lane->retention = std::move(image_retention);
    return lane;
}

// Empty by design: the shutdown order is ImageLane's member declaration order and nothing else.
ImageLane::~ImageLane() = default;

} // namespace infernix::serve

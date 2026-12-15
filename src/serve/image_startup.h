#pragma once

#include <memory>

namespace spdlog {
class logger;
}

// The lane's ONE family, owned below. Declared at global scope and NOT inside infernix::serve: a nested
// `namespace infernix { ... }` opened within the serve namespace makes `infernix::X` name
// `infernix::serve::infernix::X` for every header that is included after this one, and the serve headers
// say `infernix::TokenId`, `infernix::ReasoningLoopAction` and friends.
namespace infernix::image {
struct ImageFamily;
} // namespace infernix::image

namespace infernix::serve {

class GenerationService;
class HttpServer;
class ImageGenerationService;
class ImageJobStore;
class GeneratedImageRetention;
class ImageModule;
struct ServeOptions;  // (it lives in serve/serve_options.h -- include it in the .cpp)

using infernix::image::ImageFamily;

// The startup of the image lane: the job store, the family the operator named, the prompt enhancer
// handle, the generation service, the ONE module the server attaches (plugins/image/serve/image_module.h),
// its registration with the server and the retention sweep all live in this file (serve/image_startup.cpp),
// so an upstream change to apps/serve/main.cpp never has to carry image text or image rules. main.cpp
// reaches the lane through the single typed call below; there is no registry and no name-driven dispatch.

// Owns what start_image_lane created. Destroyed by its owner after listen() returns. Members die in
// reverse declaration order: the sweep, then the service, then the store, then the family, then the
// module. That order is the shutdown contract, and it must not change: a reader goes before what it
// reads -- the module into the service, the service into the family it publishes, and the server's
// routes into the module.
struct ImageLane {
    // The one module this process attaches to the server: its routes, its advertised model, its capability
    // blocks, its /health fields and its chat tool. Declared above everything it reads, so it is the last of
    // the lane to go -- it reads the service below, and the server's registered routes read it -- and
    // attached exactly once, by start_image_lane, over the one family resolved below. With no
    // --image-artifact it is the lane's documented no-pipeline state: the routes are registered and answer
    // their 503. An INFERNIX_IMAGE=OFF build compiles this file out and attaches nothing;
    // plugins/image/serve/image_module.h is where that whole OFF answer is kept, once.
    std::unique_ptr<ImageModule> module;
    // The family this process serves. The generation service holds a REFERENCE to it (its
    // Dependencies::family -- the service publishes that one object's contract and runs that one object's
    // three steps), and members die in reverse declaration order, so declaring it above the service is what
    // keeps the reference the service reads from ever being a dead one.
    std::unique_ptr<infernix::image::ImageFamily> family;
    std::unique_ptr<ImageJobStore>            jobs;
    std::unique_ptr<ImageGenerationService>   service;
    std::unique_ptr<GeneratedImageRetention>  retention;

    // Declared here and defined in the .cpp, where the types above are complete: the lane owns their
    // headers and main.cpp must not need them, and a unique_ptr can only destroy what it can see. An
    // empty definition, so the contract above is still plain member order -- reverse declaration, which
    // is the sweep, then the service, then the store, then the family they all read, then the module
    // that reads the service.
    ~ImageLane();
};

// What the inline startup in main.cpp always did, in the same order: the store, then the enhancer
// handle and the service whose executor binds the image artifact's weights on the first job, then the
// module's construction, its one attach to the server and its route registration, then the sweep when
// --image-retention-days is above zero. Never null in an INFERNIX_IMAGE=ON build: with no image artifact
// the lane holds only its module, in the documented no-pipeline state, and the routes it registered answer
// their documented 503 -- the exact behaviour those routes had when the server owned them. An OFF build
// compiles this function out and attaches nothing (plugins/image/serve/image_module.h keeps that answer).
// A sidecar that is configured but not answering stays a startup success, as before. `logger` is main.cpp's
// own application logger (const std::shared_ptr<spdlog::logger> at main.cpp:252), handed to the two callees
// that take it.
// The caller keeps the handle alive until after listen() returns.
[[nodiscard]] std::unique_ptr<ImageLane>
start_image_lane(HttpServer& server, GenerationService& service, const ServeOptions& options,
                 const std::shared_ptr<spdlog::logger>& logger);

} // namespace infernix::serve

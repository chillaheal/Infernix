# The image lane's own build entries for the infernix_serve library.
#
# Everything the lane adds to the serve library is here, and src/serve/CMakeLists.txt reaches it with
# one include line: a file the lane does not own then carries no lane entry at all, so an upstream
# change to that list never conflicts with the lane and the lane never has to be re-added by hand after
# a merge. The include sits after add_library(infernix_serve ...) and after infernix_internal_includes,
# which is where target_sources and target_link_libraries belong for it; the same idiom upstream uses
# for its own split lists (see tests/ops/tests.cmake's include of linear/tests.cmake).
#
# The eleven sources below are the whole lane: the artifact-backed job store, the two image routes,
# the reference-picture decode, the server-executed chat tool, the service that yields the LLM's VRAM
# for a draw, the prompt enhancer's sidecar handle, and the four seam files that keep the lane's text out
# of the protocol, options, capabilities and startup files
# (docs/maintainer/image-integration-points.md names each seam and what stays upstream). The text tower
# is not one of them: the prompt renderer, the packer and the tower forwards are the family's, in
# plugins/image/families, and the serving layer reaches them only through the family's three steps.
#
# Relative paths resolve against this file's directory, which is src/serve, the same directory
# add_library(infernix_serve ...) was written in.

# The last two entries are the lane's serve-side files, which live in plugins/image/serve (their directory,
# their CMakeLists.txt names where they compile and why): the one module the image lane attaches to the
# server, and the chat tool's schema. Relative paths resolve against src/serve, so they carry the ../..
# prefix; they are compiled into infernix_serve, not into infernix_image_plugin, because both are the wire
# half of the serving library -- the module's handlers call the route parser, the base64 helper and the
# request log that live in infernix_serve, and a plugin target that named them would need infernix_serve
# back, which is a dependency cycle. The same file list is what an OFF build compiles out.
target_sources(infernix_serve PRIVATE
  image_job_store.cpp
  openai_images.cpp
  reference_image.cpp
  openai_images_http.cpp
  ../../plugins/image/serve/chat_image_tool.cpp
  image_generation_service.cpp
  prompt_enhancer.cpp
  image_serve_options.cpp
  ../../plugins/image/serve/image_module.cpp
  image_startup.cpp
  image_chat_hook.cpp
)

# The libraries only the lane needs. Upstream's own PRIVATE list keeps everything the plain server
# also uses (media acquire/decode, grammar, text, cuda runtime), so nothing outside the image code
# depends on these: infernix_media_encode is the PNG writer a finished picture is stored with, and
# infernix_image_plugin is the picture family the operator named with --image-family (the switch in
# include/infernix/image/family.h hands out the one family this build can run, and init_family is the
# lane's ONE construction of it).
#
# No model library is named here, and that is the seam: the serving layer binds no DiT, no VAE, no vision
# tower and no artifact, so it has no reason to link them. The forwards a job runs are the family's, and
# they arrive through infernix_image_plugin, which links them PUBLICLY for exactly that reason -- a
# serving target that grew a direct model dependency would be a serving target that started naming models,
# which is what the lane's one-family rule exists to prevent.
target_link_libraries(infernix_serve PRIVATE infernix_media_encode infernix_image_plugin)

# The family's steps return std::expected, which this tree compiles per target at C++23 (the default is
# C++20, and the CUDA lane stays there). Only two files of this library open that gate --
# image_generation_service.cpp, which calls the three steps, and image_startup.cpp, which builds the family
# once at startup -- and both include infernix/image/family.h, whose steps are visible only at C++23. The
# rest of the library, and every consumer that includes the service's header (the HTTP routes, the
# capability document, the chat handlers), stays at C++20: the header forward-declares the family, so a
# consumer can hand a family over without reading it.
target_compile_features(infernix_serve PRIVATE cxx_std_23)

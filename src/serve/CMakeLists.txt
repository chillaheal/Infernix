# Windows kept awake while requests or downloads run: for infernix-serve and the launcher, with nothing of the Engine.
add_library(infernix_keep_awake STATIC
  keep_awake.cpp
)
infernix_internal_includes(infernix_keep_awake)
target_link_libraries(infernix_keep_awake PUBLIC Threads::Threads)

add_library(infernix_serve STATIC
  http_transport.cpp
  request_validation.cpp
  openai_chat_request.cpp
  openai_chat_response.cpp
  openai_chat_http.cpp
  decide.cpp
  decide_http.cpp
  score.cpp
  score_http.cpp
  openai_common.cpp
  openai_responses_request.cpp
  openai_responses_state.cpp
  openai_responses_response.cpp
  anthropic_messages_request.cpp
  anthropic_messages_response.cpp
  anthropic_messages_http.cpp
  anthropic_tool_search.cpp
  citations.cpp
  documents.cpp
  tool_search.cpp
  server_tools.cpp
  openai_responses_store.cpp
  translate.cpp
  tool_loop_guard.cpp
  generation_service.cpp
  prefix_miss.cpp
  reasoning_store.cpp
  request_events.cpp
  console_stats.cpp
  operational_log.cpp
  request_log.cpp
  metrics.cpp
  metrics_json.cpp
  plan_report.cpp
  http_server.cpp
  openai_responses_http.cpp
  serve_options.cpp
  stop_control.cpp
)
infernix_internal_includes(infernix_serve)
# The lane's serve-side headers live with the lane: plugins/image/serve holds the chat tool's schema and the
# one ImageModule declaration. serve/image_chat_hook.h includes the tool's header in BOTH configurations --
# the OFF twin answers the same renderer calls -- so every build of this library compiles the handlers
# against plugins/ on the include path, and the path belongs here rather than in the lane's own file, which
# an OFF build never reads.
target_include_directories(infernix_serve PUBLIC ${PROJECT_SOURCE_DIR}/plugins)
target_link_libraries(infernix_serve
  PUBLIC infernix_engine Threads::Threads infernix::json infernix::httplib
  PRIVATE infernix_product_config infernix_media_acquire infernix_media_decode infernix_media_pdf infernix_core
          infernix_product_logging infernix_keep_awake infernix_grammar infernix_text infernix_cuda_runtime)

# The image lane's own sources and the three libraries only it needs: src/serve/image_lane.sources.cmake.
# One line, appended, so this file carries no lane entry of its own. Gated by INFERNIX_IMAGE so a chat-only
# build (INFERNIX_IMAGE=OFF) configures and links the plain server with none of the lane compiled in.
if(INFERNIX_IMAGE)
  # The definition has exactly five readers left in the server's own sources, and they are the whole list:
  # serve_options.cpp's four sites on the --image-* option surface (arity, help text, parsing, validation --
  # each answered by src/serve/image_serve_options.h) and apps/serve/main.cpp's start_image_lane call. No
  # server file gates an image site any more: the /v1/images routes, the capabilities image block, the
  # /health image_jobs fields, the tool a chat request is offered and the picture rounds all reach the lane
  # through attach_image_module and the typed doors of serve/image_chat_hook.h, so an upstream merge that
  # touches a chat handler touches no #ifdef. Do not re-add one. The seam files that answer those calls are
  # image_chat_hook.cpp, image_serve_options.cpp and image_startup.cpp, compiled here; each is reached only
  # from a site inside one of the five gates, and the doors' OFF twin is image_chat_hook_null.cpp below.
  # PUBLIC so the infernix-serve app and the serve tests that link this library see the same gate.
  target_compile_definitions(infernix_serve PUBLIC INFERNIX_IMAGE=1)
  include("${CMAKE_CURRENT_SOURCE_DIR}/image_lane.sources.cmake")
else()
  # INFERNIX_IMAGE=OFF: the three protocol handlers, the three response renderers and serve/http_server.cpp
  # reach the lane only through serve/image_chat_hook.h, and name it only as an incomplete type -- a forward
  # declaration and one ImageModule* field. The lane's image_chat_hook.cpp, image_startup.cpp,
  # plugins/image/serve/image_module.cpp and the two image route handlers in openai_images_http.cpp are
  # compiled out with the lane, so the plain server links this null-object implementation of the same
  # interface: no #ifdef in any of the files above, and nothing on the link line for them to name.
  # What that build lacks, and what it answers a picture request with, is kept in one place: the header
  # comment of plugins/image/serve/image_module.h. docs/serving.md's --image-artifact row and its error
  # table carry the same OFF answer for the people who read the manual instead of the source.
  target_sources(infernix_serve PRIVATE image_chat_hook_null.cpp)
endif()

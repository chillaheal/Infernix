add_library(infernix_serve STATIC
  http_transport.cpp
  request_validation.cpp
  openai_chat_request.cpp
  openai_chat_response.cpp
  openai_chat_http.cpp
  decide.cpp
  decide_http.cpp
  openai_common.cpp
  openai_responses_request.cpp
  openai_responses_state.cpp
  openai_responses_response.cpp
  anthropic_messages_request.cpp
  anthropic_messages_response.cpp
  anthropic_messages_http.cpp
  anthropic_tool_search.cpp
  tool_search.cpp
  server_tools.cpp
  openai_responses_store.cpp
  translate.cpp
  generation_service.cpp
  prefix_miss.cpp
  reasoning_store.cpp
  request_events.cpp
  console_stats.cpp
  operational_log.cpp
  request_log.cpp
  metrics.cpp
  metrics_json.cpp
  http_server.cpp
  openai_responses_http.cpp
  serve_options.cpp
  stop_control.cpp
)
infernix_internal_includes(infernix_serve)
target_link_libraries(infernix_serve
  PUBLIC infernix_engine Threads::Threads infernix::json infernix::httplib
  PRIVATE infernix_product_config infernix_media_acquire infernix_media_decode infernix_product_logging
          infernix_grammar infernix_text infernix_cuda_runtime)

# The image lane's own sources and the three libraries only it needs: src/serve/image_lane.sources.cmake.
# One line, appended, so this file carries no lane entry of its own. Gated by INFERNIX_IMAGE so a chat-only
# build (INFERNIX_IMAGE=OFF) configures and links the plain server with none of the lane compiled in.
if(INFERNIX_IMAGE)
  # The chat serve files gate their image registration sites on this definition (the /v1/images routes,
  # the capabilities image block, the /health image_jobs metric, the --image-* options, main.cpp's lane
  # start); the lane's seam files (image_serve_options/image_capabilities/image_startup) answer the calls.
  # PUBLIC so the infernix-serve app and the serve tests that link this library see the same gate.
  target_compile_definitions(infernix_serve PUBLIC INFERNIX_IMAGE=1)
  include("${CMAKE_CURRENT_SOURCE_DIR}/image_lane.sources.cmake")
else()
  # INFERNIX_IMAGE=OFF: the three protocol handlers and the three response renderers reach the lane
  # through serve/image_chat_hook.h and HttpServer::run_image_job inline. The lane's image_chat_hook.cpp
  # and image_startup.cpp are compiled out with the lane, so the plain server links this null-object
  # implementation of the same interface, and the handler code stays untouched.
  target_sources(infernix_serve PRIVATE image_chat_hook_null.cpp)
endif()

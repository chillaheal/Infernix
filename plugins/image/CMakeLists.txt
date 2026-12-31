# The picture families: the code this fork owns outright, behind option(INFERNIX_IMAGE).
#
# One static library, added by src/CMakeLists.txt only when the image lane is on. Upstream never
# compiles it, an upstream merge never touches it, and the serving library reaches it through the
# family switch in include/infernix/image/family.h. A new family is a file in families/ plus one
# case in that switch: there is no registry, no discovery, and no name read at run time.
#
# The includes are PUBLIC because the serving code and the suites that link this library include
# infernix/image/family.h, whose value types (the DiT shape, the decoder topology, the resident
# inventory) are the seam's own records in include/infernix/image/family_facts.h, namespace
# infernix::image, so that a job's price and its device work read one artifact. The model layer
# includes that header, never the reverse: the include area may not include models, so the records
# live on the seam side and the model layer aliases them. The family's own headers stay private to
# this directory.
add_library(infernix_image_plugin STATIC
  families/qwen_image_2_1.cpp
  families/qwen_image_2_1_tower.cpp
)
# ${PROJECT_SOURCE_DIR}/plugins is on the PUBLIC list because the lane's serve-side headers are written
# against it: serve/image_chat_hook.h and the chat handlers include "image/serve/chat_image_tool.h", and
# the module the server attaches is "image/serve/image_module.h". Those two files -- the chat tool's schema
# and the one module -- live in serve/ beside this directory's families/ and are compiled into
# infernix_serve, through the two entries src/serve/image_lane.sources.cmake names with a ../../plugins
# prefix: both are the wire half of the serving library (the module's handlers call the route parser, the
# base64 helper and the request log that live there), so a target of our own that named them would need
# infernix_serve back. The include path is what lets the serving code reach them by their lane-relative
# name, and src/serve/CMakeLists.txt puts it on the plain server's path too, for the OFF twin.
target_include_directories(infernix_image_plugin
  PUBLIC ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src ${PROJECT_SOURCE_DIR}/plugins
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
# infernix_model_runtime is the Qwen3-VL tokenizer and the compiled chat template the family renders its
# prompt with (src/models/qwen3_5/frontend): rendering is the family's host work -- the serving layer
# names no tokenizer -- and the row count it produces is what the price and the joint ceiling read.
# infernix_grammar and infernix_text are the chat template's own dependencies: the compiled template the
# family renders with owns a grammar session (models/qwen3_5/frontend/output_session.h), whose header the
# frontend's public chain brings in, and the lane that used to compile this code -- infernix_serve -- links
# both for the same reason. spdlog::spdlog is the logger type the family's steps take from the lane (the
# step that reads an artifact says what it read, and the lane owns the sink).
target_link_libraries(infernix_image_plugin
  PUBLIC infernix_qwen_image infernix_qwen_image_runtime infernix_ops infernix_artifact infernix_model_runtime
  PRIVATE infernix_cuda_runtime infernix_grammar infernix_text spdlog::spdlog)
# The seam speaks std::expected, which this tree compiles per target at C++23 (the CUDA lane stays at
# C++20, whose standard library does not provide it).
target_compile_features(infernix_image_plugin PRIVATE cxx_std_23)

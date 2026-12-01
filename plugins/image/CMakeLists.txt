# The picture families: the code this fork owns outright, behind option(INFERNIX_IMAGE).
#
# One static library, added by src/CMakeLists.txt only when the image lane is on. Upstream never
# compiles it, an upstream merge never touches it, and the serving library reaches it through the
# family switch in include/infernix/image/family.h. A new family is a file in families/ plus one
# case in that switch: there is no registry, no discovery, and no name read at run time.
#
# The includes are PUBLIC because the serving code and the suites that link this library include
# infernix/image/family.h, whose value types name the model layer's own records (the DiT shape, the
# decoder topology, the resident inventory) so that a job's price and its device work read one
# artifact. The family's own headers stay private to this directory.
add_library(infernix_image_plugin STATIC
  families/qwen_image_2_1.cpp
)
target_include_directories(infernix_image_plugin
  PUBLIC ${PROJECT_SOURCE_DIR}/include ${PROJECT_SOURCE_DIR}/src
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(infernix_image_plugin
  PUBLIC infernix_qwen_image infernix_qwen_image_runtime infernix_ops infernix_artifact
  PRIVATE infernix_cuda_runtime)
# The seam speaks std::expected, which this tree compiles per target at C++23 (the CUDA lane stays at
# C++20, whose standard library does not provide it).
target_compile_features(infernix_image_plugin PRIVATE cxx_std_23)

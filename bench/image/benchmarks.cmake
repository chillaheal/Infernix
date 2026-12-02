# Bundle B fas 0: the production image route's stage baseline -- the interlude's paused window, the whole
# request, the device job inside it, and the DiT block uploads' share of the loop.
add_executable(infernix_image_stage_bench
  "${CMAKE_CURRENT_LIST_DIR}/image_stage_bench.cpp")
infernix_internal_includes(infernix_image_stage_bench)
target_include_directories(infernix_image_stage_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/third_party/spdlog/include)
# No model library is named: the bench builds no DiT, no VAE, no tower and no executor of its own --
# the family it serves carries them (infernix_image_plugin, which infernix_serve reaches through the
# one init_family call this file makes). CUDA::cudart stays, for the device count the SKIP check reads.
target_link_libraries(infernix_image_stage_bench PRIVATE
  infernix_serve infernix_product_logging CUDA::cudart)
# The family's steps return std::expected, which this tree compiles per target at C++23 (the default
# is C++20); the bench names those steps, so it is a C++23 target like the plugin and the service's
# own file.
target_compile_features(infernix_image_stage_bench PRIVATE cxx_std_23)

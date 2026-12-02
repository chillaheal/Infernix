target_sources(infernix_image_ops PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/vae_decoder.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/launch.cu"
)

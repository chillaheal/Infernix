# Components own targets and dependencies; source manifests remain explicit.
add_subdirectory(core)
add_subdirectory(artifact)
add_subdirectory(text)
add_subdirectory(media)
add_subdirectory(ops)
add_subdirectory(models)
add_subdirectory(runtime)

if(INFERNIX_BUILD_PRODUCT_SUPPORT)
  add_subdirectory(product)
  add_subdirectory(serve)
  add_subdirectory(launcher)
endif()

# The picture families live outside src/ so an upstream sync sees a vendored subtree, never a src/
# directory it owns. It is added after the libraries it links (models/ops/artifact) and only with the
# lane on: a chat-only build configures without plugins/ at all.
if(INFERNIX_IMAGE)
  add_subdirectory(${PROJECT_SOURCE_DIR}/plugins/image ${PROJECT_BINARY_DIR}/plugins/image)
endif()

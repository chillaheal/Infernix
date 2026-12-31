# The image lane's own test targets.
#
# These are the suites whose source files exist only in this fork (tests/test_image_*.cpp,
# tests/test_chat_image_tool.cpp, tests/test_openai_images_schema.cpp, tests/test_media_encode.cpp --
# none of them at upstream), so they are a pure re-add on a port and no upstream test file has to carry
# them. tests/cmake/ProductTests.cmake reaches this file with one include line, the same idiom upstream
# uses for its own split lists, and ${CMAKE_CURRENT_LIST_DIR} still means tests/cmake because this file
# lives beside it.
#
# The protocol suites that DO test image behaviour from the client side (the /v1/capabilities block, the
# injected tool, the image_tool_attempts field) are not here: they are cases added inside upstream's own
# test files, and docs/maintainer/image-integration-points.md carries them as anchors so a replay
# re-applies them and notices when upstream has moved one away.

# PNG encoder round trip through the engine's own decoder (opaque pixels byte-exact, multi-block
# stored DEFLATE, negative sizes).
infernix_add_test(infernix_media_encode_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_media_encode.cpp"
  LIBRARIES infernix_media_encode infernix_media_decode CPU)

infernix_add_test(infernix_image_job_store_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_image_job_store.cpp"
  LIBRARIES infernix_serve CPU)

# The protocol suite names the family's contract: the advertised limits it validates against are read
# from the shipped family's FamilyConstants (tests/test_openai_images_schema.cpp qwen_constants) and
# from a second contract of the same shape, so the suite speaks to the family target, whose header
# returns std::expected and is compiled per target at C++23 (the CUDA lane stays at C++20).
infernix_add_test(infernix_openai_images_schema_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_openai_images_schema.cpp"
  LIBRARIES infernix_serve infernix_image_plugin CPU)
target_compile_features(infernix_openai_images_schema_test PRIVATE cxx_std_23)

# Synchronous image route service: failure mapping -> ApiException surface and store terminals.
# Every service in it is built with the artifact's own decoder geometry (the request's topology member is
# a reference with no default), which the suite reads through the production reader over the committed copy
# of the checkpoint's vae/config.json -- so it needs the source dir and the reader, which returns
# std::expected (host-only, compiled per target at C++23; the CUDA lane stays at C++20).
# Every service in it is built over the shipped family's FamilyConstants (tests/test_image_generation_service.cpp
# qwen_constants): the contract is the service's first argument, and the joint-ceiling cases compute their
# prompt rows from it, so the suite speaks to the family target too.
infernix_add_test(infernix_image_generation_service_test
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_image_generation_service.cpp"
  LIBRARIES infernix_serve infernix_qwen_image infernix_artifact infernix_image_plugin infernix::json CPU)
target_compile_features(infernix_image_generation_service_test PRIVATE cxx_std_23)

# The prompt enhancer's answer contract and the refusal a client gets when no sidecar is running: the
# rules the shipped edit system prompt puts on its own answer, and the codes that keep a bad rewrite
# from reaching the pipeline as if it were the client's instruction.
# The enhancer is constructed over the family's prompt_enhancer_model, and the 503 quotes it, so the
# suite names the family target (whose header returns std::expected, compiled per target at C++23).
infernix_add_test(infernix_prompt_enhancer_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_prompt_enhancer.cpp"
  LIBRARIES infernix_serve infernix_image_plugin CPU)
target_compile_features(infernix_prompt_enhancer_test PRIVATE cxx_std_23)

# The image job's computed device-memory need: the number the serving layer refuses on before the LLM
# yields anything, qualified here against the certified route's measured peak. The ledger's decoder half
# has no constants of its own: the request carries the artifact's VaeTopology, which this suite reads
# through the PRODUCTION reader over the committed copy of the checkpoint's own vae/config.json
# (tests/models/qwen_image/vae_topology_fixture.h), so the target needs the source dir and the reader,
# which returns std::expected (host-only, compiled per target at C++23; the CUDA lane stays at C++20).
# infernix_serve is here because the ViT half of the ledger is a CLAIM ABOUT THE ROUTE: the suite proves
# the billed worst reference plane by running the real src/serve snap and the real
# prepare_reference_planes on encoded PNGs, so a change to the route's geometry moves this suite instead
# of agreeing with the mistake (tests/test_image_device_need.cpp). Host code only -- no CUDA enters here.
# The route this ledger bills against is the family's: the snap, the grid and the reference plane are
# enumerated over the shipped family's FamilyConstants, so the family target is linked here as well.
infernix_add_test(infernix_image_device_need_test
  NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_image_device_need.cpp"
  LIBRARIES infernix_serve infernix_qwen_image infernix_artifact infernix_image_plugin infernix::json CPU)
target_compile_features(infernix_image_device_need_test PRIVATE cxx_std_23)

# Server-executed chat image tool: injection gating, round feedback shape, caps and error surface,
# and the round loop's end contract of exactly one answer that carries every URL.
# The schema the model reads states the family's ceiling and the family's reference cap, and the parser the
# rounds run validates against the family's contract, so the suite names the family target (whose header
# returns std::expected, compiled per target at C++23; the CUDA lane stays at C++20).
infernix_add_test(infernix_chat_image_tool_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../test_chat_image_tool.cpp"
  LIBRARIES infernix_serve infernix_image_plugin CPU)
target_compile_features(infernix_chat_image_tool_test PRIVATE cxx_std_23)

# The family switch's public contract: the name the operator gives is the family that runs, an unknown
# name is refused, and the numbers /v1/capabilities advertises are the shipped ones. It speaks only
# include/infernix/image/family.h and the family target, so it is the suite that proves a family is
# selectable without any serve, artifact or device being present. The header returns std::expected,
# which this tree compiles per target at C++23 (the CUDA lane stays at C++20).
infernix_add_test(infernix_image_family_selection_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../image/test_image_family_selection.cpp"
  LIBRARIES infernix_image_plugin CPU)
target_compile_features(infernix_image_family_selection_test PRIVATE cxx_std_23)

# The lane's one attach point to the HTTP server, qualified as one object (plugins/image/serve/
# image_module.{h,cpp}): the three routes it registers, the documented 503 of a process with no pipeline,
# the busy fields /health carries, the model id /v1/models lists, the blocks /v1/capabilities publishes,
# the tool a chat request is offered, the rounds a picture answer wants, and the URL that answer has to
# quote. The configured lane drives a real ImageGenerationService over the fake family (the same seams the
# service suite uses, tests/image/fake_family.h), whose prepare refuses the canvas, so no card is asked for
# anything; the artifact's decoder geometry is read through the production reader, which returns
# std::expected -- host code, compiled per target at C++23, the CUDA lane staying at C++20.
infernix_add_test(infernix_image_module_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/../image/test_image_module.cpp"
  LIBRARIES infernix_serve infernix_qwen_image infernix_artifact infernix_image_plugin infernix::json CPU)
target_compile_features(infernix_image_module_test PRIVATE cxx_std_23)

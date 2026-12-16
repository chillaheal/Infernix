add_library(infernix_linear_test_support STATIC
  "${CMAKE_CURRENT_LIST_DIR}/linear_test_common.cpp")
infernix_test_includes(infernix_linear_test_support)
infernix_op_oracle_options(infernix_linear_test_support)
target_link_libraries(infernix_linear_test_support PUBLIC infernix_ops)

infernix_add_family_op_test(infernix_linear_q4_a16_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q4_a16.cpp"
  LIBRARIES infernix_linear_test_support)

infernix_add_family_op_test(infernix_linear_q5_a16_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q5_a16.cpp"
  LIBRARIES infernix_linear_test_support)

infernix_add_family_op_test(infernix_linear_q6_a16_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q6_a16.cpp"
  LIBRARIES infernix_linear_test_support)

infernix_add_family_op_test(infernix_linear_q8_a16_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_q8_a16.cpp"
  LIBRARIES infernix_linear_test_support)

infernix_add_family_op_test(infernix_linear_nvfp4_a16_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_a16.cpp"
  LIBRARIES infernix_linear_test_support)

# The column-invariant NVFP4 A16 slice ring tile (from 17 columns, 32 at K=17408): bit for bit the
# sliced-K tiles at the 27B MLP shapes, repeatable over dirty shared memory, and the FP64 oracle.
infernix_add_family_op_test(infernix_nvfp4_a16_slice_ring_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_a16_slice_ring.cpp" "${CMAKE_CURRENT_LIST_DIR}/../dirty_shared_memory.cu"
  LIBRARIES infernix_ops)
set_tests_properties(infernix_nvfp4_a16_slice_ring_test PROPERTIES SKIP_RETURN_CODE 77)

infernix_add_family_op_test(infernix_linear_nvfp4_a4_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_a4.cpp"
  LIBRARIES infernix_linear_test_support)

# NVFP4 weights with 8-bit activations (A8Only, `--a8-activations`): linear, SwiGLU and residual-add routes at the
# 27B's shapes against the FP64 oracle over the 8-bit codec, the split GDN and attention outputs against linear's.
infernix_add_family_op_test(infernix_linear_nvfp4_a8_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_a8.cpp"
  LIBRARIES infernix_linear_test_support)
set_tests_properties(infernix_linear_nvfp4_a8_test PROPERTIES SKIP_RETURN_CODE 77)

# ModelOpt's NVFP4 multiplier form (NVIDIA's NVFP4-QAD 27B): the output scales bit for bit, the 27B shapes on
# the A16 and A4 routes against the FP64 oracle, and the NVFP4 head's column invariance.
infernix_add_family_op_test(infernix_linear_nvfp4_mul_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_mul.cpp"
  LIBRARIES infernix_linear_test_support)
set_tests_properties(infernix_linear_nvfp4_mul_test PROPERTIES SKIP_RETURN_CODE 77)

# Back-to-back TMA staging race probe for both the plain Linear and fused LinearSwiGLU routes:
# distinct weights fired without inter-launch sync, each checked against an isolated reference.
infernix_add_family_op_test(infernix_nvfp4_tma_staging_race_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_nvfp4_tma_staging_race.cpp"
  LIBRARIES infernix_ops)

infernix_add_family_op_test(infernix_linear_fp8_a16_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_a16.cpp"
  LIBRARIES infernix_linear_test_support)

infernix_add_family_op_test(infernix_linear_fp8_a8_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_a8.cpp"
  LIBRARIES infernix_linear_test_support)

# Repeat determinism of fp8-a8-pair-block32 and fp8-a8-pair on recipe C's FP8 problems: thousands of
# identical calls on [2560,6144], every output bit compared on the device, eager and graph-replayed.
infernix_add_family_op_test(infernix_fp8_a8_pair_repeat_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_a8_pair_repeat.cu"
  LIBRARIES infernix_linear_test_support)

# MXFP8 (fp8_e4m3fn_g32_e8m0) with 16-bit activations: NVIDIA FP4-Local's Flash-Next shapes.
infernix_add_family_op_test(infernix_linear_mxfp8_a16_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mxfp8_a16.cpp" "${CMAKE_CURRENT_LIST_DIR}/../dirty_shared_memory.cu"
  LIBRARIES infernix_linear_test_support)

# f16-accumulate-prefill (FP16 Tensor Cores, FP16 chunk sums, FP32 carry) on the FP8 and MXFP8
# problems: FP64 oracle beside the exact route's error, encoder exactness, worst-case overflow,
# determinism, column invariance, seams, workspace and the MXFP8 GDN input rows.
infernix_add_family_op_test(infernix_linear_f16_accumulate_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_f16_accumulate.cpp"
  LIBRARIES infernix_linear_test_support)

# FP4-Local's MXFP8 shared expert on its own stream beside the offloaded routed experts, as the
# Qwen4 decode overlaps them: every output equals the serialized run's bits.
infernix_add_family_op_test(infernix_mxfp8_moe_overlap_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mxfp8_overlap.cu"
  LIBRARIES infernix_linear_test_support)

# Recipe C's FP8 shared expert on its own stream beside the offloaded routed experts, as the Qwen4
# decode overlaps them: every output equals the serialized run's bits.
infernix_add_family_op_test(infernix_fp8_moe_overlap_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_fp8_moe_overlap.cu"
  LIBRARIES infernix_linear_test_support)

# The TMA-staged FP8 A8 route on its own stream beside the offloaded routed experts: every output equals
# the serialized run's bits (the consumers' proxy fence; unfenced it fails here, the other TMA routes do not).
infernix_add_family_op_test(infernix_tma_moe_overlap_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tma_moe_overlap.cu"
  LIBRARIES infernix_linear_test_support)

infernix_add_family_op_test(infernix_linear_bf16_a16_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_bf16_a16.cpp"
  LIBRARIES infernix_linear_test_support)

# bf16_p12 (lossless 12-bit BF16): the packing's planes against a host decoder and the format's rule, and Linear
# over packed weights on every registered route against FP64.
infernix_add_family_op_test(infernix_linear_bf16_p12_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_bf16_p12.cpp"
  LIBRARIES infernix_linear_test_support)

# FP32 vocabulary-head logits through ops::linear: Q6, Q8, row-FP8 and BF16 heads on every route, against
# FP64 and the same call's BF16 output.
infernix_add_family_op_test(infernix_linear_fp32_head_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_fp32_head.cpp"
  LIBRARIES infernix_linear_test_support)

# Windows TMA launches read their descriptors in place from the kernel parameters; these run every TMA
# family's staged instantiations, the fallback where the parameter block is misaligned, against the same
# oracles, the staging race probe and the overlap probe.
infernix_add_family_op_test(infernix_tma_staging_test FAMILY linear NO_TEST
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tma_staging.cu")
if(WIN32)
  foreach(tma_test infernix_linear_fp8_a8_test infernix_linear_fp8_a16_test infernix_fp8_a8_pair_repeat_test
          infernix_linear_mxfp8_a16_test infernix_linear_f16_accumulate_test infernix_linear_nvfp4_a4_test
          infernix_nvfp4_tma_staging_race_test infernix_tma_moe_overlap_test infernix_linear_bf16_a16_test
          infernix_linear_bf16_p12_test)
    string(REGEX REPLACE "^infernix_(.*)_test$" "\\1" tma_member "${tma_test}")
    add_test(NAME ${tma_test}_staging COMMAND ${infernix_tma_staging_test_COMMAND} ${tma_member})
    set_tests_properties(${tma_test}_staging PROPERTIES SKIP_RETURN_CODE 77)
  endforeach()
endif()

# FP32 projections (router and lm_head logits), BF16 and q8_g32_fp16 weights, against FP64.
infernix_add_family_op_test(infernix_projection_fp32_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_projection_fp32.cpp"
  LIBRARIES infernix_linear_test_support)

infernix_add_family_op_test(infernix_resident_moe_test FAMILY linear
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_resident_moe.cpp"
  LIBRARIES infernix_linear_test_support)

# The ops::linear no-alias contract: `out` must not overlap `x`. The refusal is the PRODUCTION guard --
# validate_linear_semantics (the host range-overlap check inside ops::linear, which fires before
# dispatch_linear and before any CUDA call) -- and the suite calls the real op and requires
# std::invalid_argument for the in-place and the partial-overlap cases. It was the one suite in this
# directory with a source on disk and no registration: the manifest rows that credit it as registered
# (docs/maintainer/fork-only-files.md, the tests/ops/linear/test_linear_noalias.cpp row, and its
# generated-project line naming tests/infernix_linear_noalias_test.vcxproj) described a target that no
# build ever created -- measured before this line existed, ctest -N listed no infernix_linear_noalias_test
# and the vcxproj was absent. Registering it is what makes those rows true.
#
# Host-only by construction (it never launches a kernel), so it needs no cuda_available gate and it runs
# on a device-less host: tests/CMakeLists.txt gives it the plain host label. The mutation that proves it
# gates: relax the overlap check in the ops linear validation and the suite exits 1 with the named label.
#
# Registered with infernix_add_op_test (its own executable), NOT infernix_add_family_op_test: the source
# is a standalone suite with its own main(), while the family form compiles its sources into the shared
# infernix_ops_linear_test.exe, whose entries are INFERNIX_OP_TEST(name) functions (op_family.h:22
# defines the entry point in place of main) and which dispatches on the member name -- registering a
# main()-carrying source there produced an entry that ran the family exe with no dispatchable member and
# printed its usage line. infernix_add_op_test also grants the 77 skip code the convention asks for.
infernix_add_op_test(infernix_linear_noalias_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_linear_noalias.cpp"
  LIBRARIES infernix_linear_test_support)

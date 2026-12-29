# The image lane's own op suites.
#
# The four suites here qualify the DiT's kernels and the one ceiling the image routes share with them;
# their sources exist only in this fork (tests/ops/test_rope_c64.cu, test_attn_dit_joint.cu,
# test_dit_adaln.cu, test_image_joint_limits.cpp -- none of them at upstream), so on a port they are a
# pure re-add. tests/ops/tests.cmake reaches this file with one include line, the same idiom upstream
# already uses for linear/tests.cmake, and ${CMAKE_CURRENT_LIST_DIR} still means tests/ops because this
# file lives beside it. infernix_add_op_test / infernix_add_test / set_tests_properties are the parent
# directory's macros and are visible here.

# DiT complex 3-axis RoPE (use_real=false): synthetic BF16 q/k against a FP64 complex oracle over a
# real positional cis table. Skips (77) with no CUDA device.
infernix_add_op_test(infernix_rope_c64_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_rope_c64.cu"
  LIBRARIES infernix_ops infernix_image_ops)

# DiT joint block-causal attention against a FP64 masked-softmax oracle over random BF16 q/k/v.
# Skips (77) with no CUDA device.
infernix_add_op_test(infernix_attn_dit_joint_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_attn_dit_joint.cu"
  LIBRARIES infernix_ops infernix_image_ops)
set_tests_properties(infernix_attn_dit_joint_test PROPERTIES SKIP_RETURN_CODE 77)

# DiT AdaLN-Zero modulation (adaln_scale, adaln_gate_add) against a FP64 oracle over random BF16
# activations and a [M,2] modulation table. Skips (77) with no CUDA device.
infernix_add_op_test(infernix_dit_adaln_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_dit_adaln.cu"
  LIBRARIES infernix_ops infernix_image_ops)
set_tests_properties(infernix_dit_adaln_test PROPERTIES SKIP_RETURN_CODE 77)

# The VAE decoder wrappers' validation guards, in the order they run. Host-only for the same reason as
# the suite below: every case is a refusal, and each wrapper validates before it launches, so no CUDA
# device is needed and the suite must never skip. It is the only place the avg_down / dupup3d divisor
# guards can be checked at all -- their GPU twin (tests/models/qwen_image/test_vae_encode_ops.cu) returns
# 2 with no device, before its guard section.
infernix_add_test(infernix_vae_decoder_guards_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vae_decoder_guards.cpp"
  LIBRARIES infernix_ops infernix_image_ops)

# One joint-sequence ceiling, shared by the image ops, /v1/capabilities and the chat tool
# schema. Host-only: the ops' token check runs before any device work is enqueued, so the
# refusals need no CUDA device and the suite must never skip.
# The two serving places now quote the shipped family's FamilyConstants, so the suite names the family
# target too, whose header returns std::expected and is compiled per target at C++23 (the CUDA lane
# stays at C++20).
infernix_add_test(infernix_image_joint_limits_test CPU
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_image_joint_limits.cpp"
  LIBRARIES infernix_ops infernix_serve infernix_image_plugin)
target_compile_features(infernix_image_joint_limits_test PRIVATE cxx_std_23)

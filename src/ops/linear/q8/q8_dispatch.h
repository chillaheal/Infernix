#pragma once

#include "core/arena.h"
#include "core/weight.h"
#include "infernix/ops/linear.h"
#include "ops/linear/q8/q8_launch.h"

#include <cstdint>

namespace infernix::ops::detail {

Q8Launch select_q8_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearRoutes routes);
// Whether the problem registers a dedicated column-invariant route.
[[nodiscard]] bool q8_column_invariant_route(std::int32_t n, std::int32_t k) noexcept;
Q8Launch select_q8_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy,
                          LinearRoutes routes);
// The adapter instance of the route select_q8_launch takes (BF16 output), or null where that route has none: Qwen4-35B-A3B's
// [2048,4096] (its GDN and attention output projections) under A16Only at T <= 128.
[[nodiscard]] Q8LoraLaunch select_q8_lora_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy,
                                                 LinearRoutes routes) noexcept;

// The exact Q8 routes, LinearRoutes::Q8SlicedK's where a problem registers it, and
// LinearRoutes::F16Accumulate on a registered problem at prefill widths (q8_f16acc.h), whose encoded
// activation needs `workspace`.
void q8_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                 LinearRoutes routes, WorkspaceArena* workspace, cudaStream_t stream);

} // namespace infernix::ops::detail

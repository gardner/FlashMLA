#pragma once

#include <optional>
#include <tuple>

#include <ATen/Tensor.h>

namespace sm121 {

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>>
dense_attn_decode(
    const at::Tensor& q,
    const at::Tensor& kcache,
    int head_size_v,
    const at::Tensor& seqlens_k,
    const at::Tensor& block_table,
    float softmax_scale,
    bool is_causal,
    std::optional<at::Tensor>& tile_scheduler_metadata,
    std::optional<at::Tensor>& num_splits);

}  // namespace sm121

#pragma once

#include <ATen/Tensor.h>

#include <optional>
#include <vector>

namespace sm121 {

std::vector<at::Tensor> sparse_attn_prefill(
    const at::Tensor& q,
    const at::Tensor& kv,
    const at::Tensor& indices,
    float sm_scale,
    int d_v,
    const std::optional<at::Tensor>& attn_sink,
    const std::optional<at::Tensor>& topk_length);

}  // namespace sm121

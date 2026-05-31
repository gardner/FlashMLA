#include "interface.h"

#include <cstdint>
#include <vector>

#include <ATen/Functions.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace sm121 {
namespace {

__device__ __forceinline__ float load_bf16(const __nv_bfloat16* base, int64_t offset) {
  return __bfloat162float(base[offset]);
}

__device__ __forceinline__ __nv_bfloat16 store_bf16(float value) {
  return __float2bfloat16_rn(value);
}

__device__ __forceinline__ float logaddexpf_sm121(float a, float b) {
  float m = fmaxf(a, b);
  if (isinf(m)) {
    return m;
  }
  return logf(expf(a - m) + expf(b - m)) + m;
}

__device__ float sparse_prefill_logit(
    const __nv_bfloat16* q,
    const __nv_bfloat16* kv,
    int q_idx,
    int h_idx,
    int kv_idx,
    int kv_head,
    int d,
    int64_t q_stride_s,
    int64_t q_stride_h,
    int64_t kv_stride_s,
    int64_t kv_stride_h,
    float sm_scale) {
  float acc = 0.0f;
  for (int dim = 0; dim < d; ++dim) {
    float q_value = load_bf16(q, q_idx * q_stride_s + h_idx * q_stride_h + dim);
    float kv_value = load_bf16(kv, kv_idx * kv_stride_s + kv_head * kv_stride_h + dim);
    acc += q_value * kv_value;
  }
  return acc * sm_scale;
}

__global__ void sparse_prefill_sm121_kernel(
    const __nv_bfloat16* q,
    const __nv_bfloat16* kv,
    const int* indices,
    const float* attn_sink,
    const int* topk_length,
    __nv_bfloat16* out,
    float* max_logits,
    float* lse,
    int s_q,
    int s_kv,
    int h_q,
    int h_kv,
    int d_qk,
    int d_v,
    int topk,
    int64_t q_stride_s,
    int64_t q_stride_h,
    int64_t kv_stride_s,
    int64_t kv_stride_h,
    int64_t indices_stride_s,
    int64_t indices_stride_h,
    int64_t out_stride_s,
    int64_t out_stride_h,
    float sm_scale) {
  static constexpr int kBlockThreads = 256;
  __shared__ float shared[kBlockThreads];

  int linear = blockIdx.x;
  int h_idx = linear % h_q;
  int q_idx = linear / h_q;
  if (q_idx >= s_q) {
    return;
  }

  int kv_head = h_idx / (h_q / h_kv);
  int valid_topk = topk_length == nullptr ? topk : topk_length[q_idx];
  valid_topk = max(0, min(valid_topk, topk));

  float thread_max = -INFINITY;
  for (int topk_idx = threadIdx.x; topk_idx < topk; topk_idx += blockDim.x) {
    if (topk_idx < valid_topk) {
      int kv_idx = indices[q_idx * indices_stride_s + kv_head * indices_stride_h + topk_idx];
      if (kv_idx >= 0 && kv_idx < s_kv) {
        float logit = sparse_prefill_logit(
            q, kv, q_idx, h_idx, kv_idx, kv_head, d_qk,
            q_stride_s, q_stride_h, kv_stride_s, kv_stride_h, sm_scale);
        thread_max = fmaxf(thread_max, logit);
      }
    }
  }

  shared[threadIdx.x] = thread_max;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
    if (threadIdx.x < offset) {
      shared[threadIdx.x] = fmaxf(shared[threadIdx.x], shared[threadIdx.x + offset]);
    }
    __syncthreads();
  }
  float max_logit = shared[0];
  bool no_attendable_keys = isinf(max_logit) && max_logit < 0.0f;

  float thread_sum = 0.0f;
  if (!no_attendable_keys) {
    for (int topk_idx = threadIdx.x; topk_idx < topk; topk_idx += blockDim.x) {
      if (topk_idx < valid_topk) {
        int kv_idx = indices[q_idx * indices_stride_s + kv_head * indices_stride_h + topk_idx];
        if (kv_idx >= 0 && kv_idx < s_kv) {
          float logit = sparse_prefill_logit(
              q, kv, q_idx, h_idx, kv_idx, kv_head, d_qk,
              q_stride_s, q_stride_h, kv_stride_s, kv_stride_h, sm_scale);
          thread_sum += expf(logit - max_logit);
        }
      }
    }
  }

  shared[threadIdx.x] = thread_sum;
  __syncthreads();
  for (int offset = blockDim.x / 2; offset > 0; offset /= 2) {
    if (threadIdx.x < offset) {
      shared[threadIdx.x] += shared[threadIdx.x + offset];
    }
    __syncthreads();
  }

  float orig_lse = no_attendable_keys ? INFINITY : logf(shared[0]) + max_logit;
  float lse_for_o = no_attendable_keys ? INFINITY : orig_lse;
  if (attn_sink != nullptr) {
    lse_for_o = no_attendable_keys ? attn_sink[h_idx] : logaddexpf_sm121(orig_lse, attn_sink[h_idx]);
  }

  if (threadIdx.x == 0) {
    max_logits[q_idx * h_q + h_idx] = max_logit;
    lse[q_idx * h_q + h_idx] = orig_lse;
  }

  for (int out_dim = threadIdx.x; out_dim < d_v; out_dim += blockDim.x) {
    float acc = 0.0f;
    if (!no_attendable_keys && !isinf(lse_for_o)) {
      for (int topk_idx = 0; topk_idx < valid_topk; ++topk_idx) {
        int kv_idx = indices[q_idx * indices_stride_s + kv_head * indices_stride_h + topk_idx];
        if (kv_idx >= 0 && kv_idx < s_kv) {
          float logit = sparse_prefill_logit(
              q, kv, q_idx, h_idx, kv_idx, kv_head, d_qk,
              q_stride_s, q_stride_h, kv_stride_s, kv_stride_h, sm_scale);
          float weight = expf(logit - lse_for_o);
          float v_value = load_bf16(kv, kv_idx * kv_stride_s + kv_head * kv_stride_h + out_dim);
          acc += weight * v_value;
        }
      }
    }
    out[q_idx * out_stride_s + h_idx * out_stride_h + out_dim] = store_bf16(acc);
  }
}

void check_inputs(
    const at::Tensor& q,
    const at::Tensor& kv,
    const at::Tensor& indices,
    int d_v,
    const std::optional<at::Tensor>& attn_sink,
    const std::optional<at::Tensor>& topk_length) {
  TORCH_CHECK(q.is_cuda(), "q must be CUDA");
  TORCH_CHECK(kv.is_cuda(), "kv must be CUDA");
  TORCH_CHECK(indices.is_cuda(), "indices must be CUDA");
  if (attn_sink.has_value()) {
    TORCH_CHECK(attn_sink->is_cuda(), "attn_sink must be CUDA");
  }
  if (topk_length.has_value()) {
    TORCH_CHECK(topk_length->is_cuda(), "topk_length must be CUDA");
  }

  TORCH_CHECK(q.dim() == 3, "q must have shape [s_q, h_q, d]");
  TORCH_CHECK(kv.dim() == 3, "kv must have shape [s_kv, h_kv, d]");
  TORCH_CHECK(indices.dim() == 3, "indices must have shape [s_q, h_kv, topk]");
  TORCH_CHECK(q.scalar_type() == at::ScalarType::BFloat16, "SM121 sparse prefill supports BF16 q only");
  TORCH_CHECK(kv.scalar_type() == at::ScalarType::BFloat16, "SM121 sparse prefill supports BF16 kv only");
  TORCH_CHECK(indices.scalar_type() == at::ScalarType::Int, "indices must be int32");
  TORCH_CHECK(!attn_sink.has_value() || attn_sink->scalar_type() == at::ScalarType::Float, "attn_sink must be float32");
  TORCH_CHECK(!topk_length.has_value() || topk_length->scalar_type() == at::ScalarType::Int, "topk_length must be int32");

  TORCH_CHECK(q.size(0) == indices.size(0), "q and indices s_q mismatch");
  TORCH_CHECK(kv.size(1) == indices.size(1), "kv and indices h_kv mismatch");
  TORCH_CHECK(q.size(2) == kv.size(2), "q and kv d mismatch");
  TORCH_CHECK(q.size(1) % kv.size(1) == 0, "h_q must be divisible by h_kv");
  TORCH_CHECK(d_v > 0 && d_v <= kv.size(2), "d_v must fit within kv head dimension");
  TORCH_CHECK(q.stride(-1) == 1, "q must have contiguous last dimension");
  TORCH_CHECK(kv.stride(-1) == 1, "kv must have contiguous last dimension");
  TORCH_CHECK(indices.stride(-1) == 1, "indices must have contiguous last dimension");
  TORCH_CHECK(!attn_sink.has_value() || (attn_sink->dim() == 1 && attn_sink->size(0) == q.size(1) && attn_sink->is_contiguous()), "attn_sink must be contiguous [h_q]");
  TORCH_CHECK(!topk_length.has_value() || (topk_length->dim() == 1 && topk_length->size(0) == q.size(0) && topk_length->is_contiguous()), "topk_length must be contiguous [s_q]");
}

}  // namespace

std::vector<at::Tensor> sparse_attn_prefill(
    const at::Tensor& q,
    const at::Tensor& kv,
    const at::Tensor& indices,
    float sm_scale,
    int d_v,
    const std::optional<at::Tensor>& attn_sink,
    const std::optional<at::Tensor>& topk_length) {
  const c10::cuda::OptionalCUDAGuard device_guard(q.device());
  check_inputs(q, kv, indices, d_v, attn_sink, topk_length);

  cudaDeviceProp prop{};
  cudaError_t prop_err = cudaGetDeviceProperties(&prop, q.get_device());
  TORCH_CHECK(prop_err == cudaSuccess, "cudaGetDeviceProperties failed: ", cudaGetErrorString(prop_err));
  TORCH_CHECK(prop.major == 12 && prop.minor == 1, "SM121 sparse prefill called on non-SM121 device");

  at::Tensor out = at::empty({q.size(0), q.size(1), d_v}, q.options());
  at::Tensor max_logits = at::empty({q.size(0), q.size(1)}, q.options().dtype(at::kFloat));
  at::Tensor lse = at::empty({q.size(0), q.size(1)}, q.options().dtype(at::kFloat));

  static constexpr int kBlockThreads = 256;
  dim3 block(kBlockThreads);
  dim3 grid(q.size(0) * q.size(1));
  sparse_prefill_sm121_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr()),
      indices.data_ptr<int>(),
      attn_sink.has_value() ? attn_sink->data_ptr<float>() : nullptr,
      topk_length.has_value() ? topk_length->data_ptr<int>() : nullptr,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      max_logits.data_ptr<float>(),
      lse.data_ptr<float>(),
      q.size(0),
      kv.size(0),
      q.size(1),
      kv.size(1),
      q.size(2),
      d_v,
      indices.size(2),
      q.stride(0),
      q.stride(1),
      kv.stride(0),
      kv.stride(1),
      indices.stride(0),
      indices.stride(1),
      out.stride(0),
      out.stride(1),
      sm_scale);
  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "SM121 sparse prefill launch failed: ", cudaGetErrorString(err));

  return {out, max_logits, lse};
}

}  // namespace sm121

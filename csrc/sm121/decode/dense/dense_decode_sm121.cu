#include "interface.h"

#include <cstdint>

#include <ATen/Functions.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace sm121 {
namespace {

template <typename T>
__device__ __forceinline__ float scalar_to_float(T value);

template <>
__device__ __forceinline__ float scalar_to_float<__nv_bfloat16>(__nv_bfloat16 value) {
  return __bfloat162float(value);
}

template <>
__device__ __forceinline__ float scalar_to_float<__half>(__half value) {
  return __half2float(value);
}

template <typename T>
__device__ __forceinline__ T float_to_scalar(float value);

template <>
__device__ __forceinline__ __nv_bfloat16 float_to_scalar<__nv_bfloat16>(float value) {
  return __float2bfloat16_rn(value);
}

template <>
__device__ __forceinline__ __half float_to_scalar<__half>(float value) {
  return __float2half_rn(value);
}

template <typename T>
__device__ float dense_decode_logit(
    const T* q,
    const T* kcache,
    const int* block_table,
    int b,
    int sq,
    int hq,
    int kv_pos,
    int kv_head,
    int d,
    int page_block_size,
    int64_t q_stride_b,
    int64_t q_stride_s,
    int64_t q_stride_h,
    int64_t k_stride_block,
    int64_t k_stride_page,
    int64_t k_stride_h,
    int64_t block_table_stride_b,
    float softmax_scale) {
  int cache_block = kv_pos / page_block_size;
  int cache_offset = kv_pos - cache_block * page_block_size;
  int physical_block = block_table[b * block_table_stride_b + cache_block];
  float acc = 0.0f;
  for (int dim = 0; dim < d; ++dim) {
    float q_value = scalar_to_float(q[b * q_stride_b + sq * q_stride_s + hq * q_stride_h + dim]);
    float k_value = scalar_to_float(kcache[physical_block * k_stride_block + cache_offset * k_stride_page + kv_head * k_stride_h + dim]);
    acc += q_value * k_value;
  }
  return acc * softmax_scale;
}

template <typename T>
__global__ void dense_decode_sm121_kernel(
    const T* q,
    const T* kcache,
    T* out,
    float* lse,
    const int* seqlens_k,
    const int* block_table,
    int bsz,
    int sq_len,
    int hq,
    int hkv,
    int d,
    int d_v,
    int page_block_size,
    int64_t q_stride_b,
    int64_t q_stride_s,
    int64_t q_stride_h,
    int64_t k_stride_block,
    int64_t k_stride_page,
    int64_t k_stride_h,
    int64_t out_stride_b,
    int64_t out_stride_s,
    int64_t out_stride_h,
    int64_t lse_stride_b,
    int64_t lse_stride_h,
    int64_t block_table_stride_b,
    float softmax_scale,
    bool causal) {
  static constexpr int kBlockThreads = 256;
  __shared__ float shared[kBlockThreads];

  int linear = blockIdx.x;
  int hq_idx = linear % hq;
  int sq_idx = (linear / hq) % sq_len;
  int b = linear / (sq_len * hq);
  if (b >= bsz) {
    return;
  }

  int kv_head = hq_idx / (hq / hkv);
  int seqlen_k = seqlens_k[b];

  float thread_max = -INFINITY;
  for (int kv_pos = threadIdx.x; kv_pos < seqlen_k; kv_pos += blockDim.x) {
    bool causal_allowed = !causal || (kv_pos <= sq_idx + seqlen_k - sq_len);
    if (causal_allowed) {
      float logit = dense_decode_logit(
          q, kcache, block_table,
          b, sq_idx, hq_idx, kv_pos, kv_head, d, page_block_size,
          q_stride_b, q_stride_s, q_stride_h,
          k_stride_block, k_stride_page, k_stride_h,
          block_table_stride_b,
          softmax_scale);
      thread_max = fmaxf(thread_max, logit);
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
    for (int kv_pos = threadIdx.x; kv_pos < seqlen_k; kv_pos += blockDim.x) {
      bool causal_allowed = !causal || (kv_pos <= sq_idx + seqlen_k - sq_len);
      if (causal_allowed) {
        float logit = dense_decode_logit(
            q, kcache, block_table,
            b, sq_idx, hq_idx, kv_pos, kv_head, d, page_block_size,
            q_stride_b, q_stride_s, q_stride_h,
            k_stride_block, k_stride_page, k_stride_h,
            block_table_stride_b,
            softmax_scale);
        thread_sum += expf(logit - max_logit);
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
  float sum_exp = shared[0];
  float lse_value = no_attendable_keys ? INFINITY : logf(sum_exp) + max_logit;

  if (threadIdx.x == 0) {
    lse[b * lse_stride_b + hq_idx * lse_stride_h + sq_idx] = lse_value;
  }

  for (int out_dim = threadIdx.x; out_dim < d_v; out_dim += blockDim.x) {
    float acc = 0.0f;
    if (!no_attendable_keys) {
      for (int kv_pos = 0; kv_pos < seqlen_k; ++kv_pos) {
        bool causal_allowed = !causal || (kv_pos <= sq_idx + seqlen_k - sq_len);
        if (causal_allowed) {
          int cache_block = kv_pos / page_block_size;
          int cache_offset = kv_pos - cache_block * page_block_size;
          int physical_block = block_table[b * block_table_stride_b + cache_block];
          float logit = dense_decode_logit(
              q, kcache, block_table,
              b, sq_idx, hq_idx, kv_pos, kv_head, d, page_block_size,
              q_stride_b, q_stride_s, q_stride_h,
              k_stride_block, k_stride_page, k_stride_h,
              block_table_stride_b,
              softmax_scale);
          float weight = expf(logit - lse_value);
          float v_value = scalar_to_float(kcache[physical_block * k_stride_block + cache_offset * k_stride_page + kv_head * k_stride_h + out_dim]);
          acc += weight * v_value;
        }
      }
    }
    out[b * out_stride_b + sq_idx * out_stride_s + hq_idx * out_stride_h + out_dim] = float_to_scalar<T>(acc);
  }
}

template <typename T>
void launch_dense_decode(
    const at::Tensor& q,
    const at::Tensor& kcache,
    const at::Tensor& seqlens_k,
    const at::Tensor& block_table,
    at::Tensor& out,
    at::Tensor& lse,
    float softmax_scale,
    bool causal) {
  static constexpr int kBlockThreads = 256;
  dim3 block(kBlockThreads);
  dim3 grid(q.size(0) * q.size(1) * q.size(2));
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  dense_decode_sm121_kernel<T><<<grid, block, 0, stream>>>(
      reinterpret_cast<const T*>(q.data_ptr()),
      reinterpret_cast<const T*>(kcache.data_ptr()),
      reinterpret_cast<T*>(out.data_ptr()),
      lse.data_ptr<float>(),
      seqlens_k.data_ptr<int>(),
      block_table.data_ptr<int>(),
      q.size(0),
      q.size(1),
      q.size(2),
      kcache.size(2),
      q.size(3),
      out.size(3),
      kcache.size(1),
      q.stride(0),
      q.stride(1),
      q.stride(2),
      kcache.stride(0),
      kcache.stride(1),
      kcache.stride(2),
      out.stride(0),
      out.stride(1),
      out.stride(2),
      lse.stride(0),
      lse.stride(1),
      block_table.stride(0),
      softmax_scale,
      causal);
  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "SM121 dense decode launch failed: ", cudaGetErrorString(err));
}

void check_inputs(
    const at::Tensor& q,
    const at::Tensor& kcache,
    int head_size_v,
    const at::Tensor& seqlens_k,
    const at::Tensor& block_table) {
  TORCH_CHECK(q.is_cuda(), "q must be CUDA");
  TORCH_CHECK(kcache.is_cuda(), "kcache must be CUDA");
  TORCH_CHECK(seqlens_k.is_cuda(), "seqlens_k must be CUDA");
  TORCH_CHECK(block_table.is_cuda(), "block_table must be CUDA");

  TORCH_CHECK(q.dim() == 4, "q must have shape [batch, seqlen_q, h_q, d]");
  TORCH_CHECK(kcache.dim() == 4, "kcache must have shape [num_blocks, page_block_size, h_k, d]");
  TORCH_CHECK(seqlens_k.dim() == 1, "seqlens_k must be 1D");
  TORCH_CHECK(block_table.dim() == 2, "block_table must be 2D");
  TORCH_CHECK(q.scalar_type() == at::ScalarType::BFloat16 || q.scalar_type() == at::ScalarType::Half, "SM121 dense decode supports BF16 and FP16");
  TORCH_CHECK(kcache.scalar_type() == q.scalar_type(), "kcache dtype must match q dtype");
  TORCH_CHECK(seqlens_k.scalar_type() == at::ScalarType::Int, "seqlens_k must be int32");
  TORCH_CHECK(block_table.scalar_type() == at::ScalarType::Int, "block_table must be int32");

  TORCH_CHECK(q.stride(-1) == 1, "q must have contiguous last dimension");
  TORCH_CHECK(kcache.stride(-1) == 1, "kcache must have contiguous last dimension");
  TORCH_CHECK(block_table.stride(-1) == 1, "block_table must have contiguous last dimension");
  TORCH_CHECK(seqlens_k.is_contiguous(), "seqlens_k must be contiguous");

  TORCH_CHECK(q.size(0) == seqlens_k.size(0), "q batch and seqlens_k size mismatch");
  TORCH_CHECK(q.size(0) == block_table.size(0), "q batch and block_table batch mismatch");
  TORCH_CHECK(q.size(3) == kcache.size(3), "q and kcache head dimensions must match");
  TORCH_CHECK(q.size(2) % kcache.size(2) == 0, "h_q must be divisible by h_k");
  TORCH_CHECK(head_size_v > 0 && head_size_v <= kcache.size(3), "head_size_v must fit within kcache head dimension");
  TORCH_CHECK(kcache.size(1) > 0, "page_block_size must be positive");
}

}  // namespace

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
    std::optional<at::Tensor>& num_splits) {
  (void)tile_scheduler_metadata;
  (void)num_splits;

  const c10::cuda::OptionalCUDAGuard device_guard(q.device());
  check_inputs(q, kcache, head_size_v, seqlens_k, block_table);

  cudaDeviceProp prop{};
  cudaError_t prop_err = cudaGetDeviceProperties(&prop, q.get_device());
  TORCH_CHECK(prop_err == cudaSuccess, "cudaGetDeviceProperties failed: ", cudaGetErrorString(prop_err));
  TORCH_CHECK(prop.major == 12 && prop.minor == 1, "SM121 dense decode called on non-SM121 device");

  bool causal = q.size(1) == 1 ? false : is_causal;
  at::Tensor out = at::empty({q.size(0), q.size(1), q.size(2), head_size_v}, q.options());
  at::Tensor lse = at::empty({q.size(0), q.size(2), q.size(1)}, q.options().dtype(at::kFloat));

  if (q.scalar_type() == at::ScalarType::BFloat16) {
    launch_dense_decode<__nv_bfloat16>(q, kcache, seqlens_k, block_table, out, lse, softmax_scale, causal);
  } else if (q.scalar_type() == at::ScalarType::Half) {
    launch_dense_decode<__half>(q, kcache, seqlens_k, block_table, out, lse, softmax_scale, causal);
  } else {
    TORCH_CHECK(false, "Unsupported dtype for SM121 dense decode");
  }

  return {out, lse, std::nullopt, std::nullopt};
}

}  // namespace sm121

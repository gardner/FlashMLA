#include "interface.h"

#include <cstdint>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

enum class MaskMode : int {
  kResidual = 0,
  kCausal = 1,
};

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
__device__ __forceinline__ T load_scalar(const T* base, int64_t offset) {
  return base[offset];
}

template <typename T>
__device__ float dense_prefill_logit(
    const T* q,
    const T* k,
    int64_t q_idx,
    int64_t h_idx,
    int64_t k_idx,
    int64_t kv_head,
    int d,
    int64_t q_stride_0,
    int64_t q_stride_1,
    int64_t q_stride_2,
    int64_t k_stride_0,
    int64_t k_stride_1,
    int64_t k_stride_2,
    float softmax_scale) {
  float acc = 0.0f;
  for (int dim = 0; dim < d; ++dim) {
    float q_value = scalar_to_float(load_scalar(q, q_idx * q_stride_0 + h_idx * q_stride_1 + dim * q_stride_2));
    float k_value = scalar_to_float(load_scalar(k, k_idx * k_stride_0 + kv_head * k_stride_1 + dim * k_stride_2));
    acc += q_value * k_value;
  }
  return acc * softmax_scale;
}

template <typename T>
__global__ void dense_prefill_sm121_fwd_kernel(
    const T* q,
    const T* k,
    const T* v,
    T* o,
    float* lse,
    const int* cumulative_seqlen_q,
    const int* cumulative_seqlen_kv,
    int batch_size,
    int total_q,
    int h_q,
    int h_kv,
    int d,
    int d_v,
    int64_t q_stride_0,
    int64_t q_stride_1,
    int64_t q_stride_2,
    int64_t k_stride_0,
    int64_t k_stride_1,
    int64_t k_stride_2,
    int64_t v_stride_0,
    int64_t v_stride_1,
    int64_t v_stride_2,
    int64_t o_stride_0,
    int64_t o_stride_1,
    int64_t o_stride_2,
    int64_t lse_stride_0,
    int64_t lse_stride_1,
    float softmax_scale,
    bool causal) {
  static constexpr int kBlockThreads = 256;
  __shared__ float shared[kBlockThreads];

  int linear_idx = blockIdx.x;
  int q_idx = linear_idx / h_q;
  int h_idx = linear_idx - q_idx * h_q;
  if (q_idx >= total_q) {
    return;
  }

  int batch_idx = 0;
  while (batch_idx + 1 < batch_size && q_idx >= cumulative_seqlen_q[batch_idx + 1]) {
    ++batch_idx;
  }

  int q_start = cumulative_seqlen_q[batch_idx];
  int q_end = cumulative_seqlen_q[batch_idx + 1];
  int k_start = cumulative_seqlen_kv[batch_idx];
  int k_end = cumulative_seqlen_kv[batch_idx + 1];
  int q_len = q_end - q_start;
  int k_len = k_end - k_start;
  int q_local = q_idx - q_start;
  int kv_head = h_idx / (h_q / h_kv);

  float thread_max = -INFINITY;
  for (int k_local = threadIdx.x; k_local < k_len; k_local += blockDim.x) {
    bool causal_allowed = !causal || (k_local <= q_local + k_len - q_len);
    if (causal_allowed) {
      float logit = dense_prefill_logit(
          q, k, q_idx, h_idx, k_start + k_local, kv_head, d,
          q_stride_0, q_stride_1, q_stride_2,
          k_stride_0, k_stride_1, k_stride_2,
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
    for (int k_local = threadIdx.x; k_local < k_len; k_local += blockDim.x) {
      bool causal_allowed = !causal || (k_local <= q_local + k_len - q_len);
      if (causal_allowed) {
        float logit = dense_prefill_logit(
            q, k, q_idx, h_idx, k_start + k_local, kv_head, d,
            q_stride_0, q_stride_1, q_stride_2,
            k_stride_0, k_stride_1, k_stride_2,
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
    lse[q_idx * lse_stride_0 + h_idx * lse_stride_1] = lse_value;
  }

  for (int out_dim = threadIdx.x; out_dim < d_v; out_dim += blockDim.x) {
    float acc = 0.0f;
    if (!no_attendable_keys) {
      for (int k_local = 0; k_local < k_len; ++k_local) {
        bool causal_allowed = !causal || (k_local <= q_local + k_len - q_len);
        if (causal_allowed) {
          float logit = dense_prefill_logit(
              q, k, q_idx, h_idx, k_start + k_local, kv_head, d,
              q_stride_0, q_stride_1, q_stride_2,
              k_stride_0, k_stride_1, k_stride_2,
              softmax_scale);
          float weight = expf(logit - lse_value);
          float v_value = scalar_to_float(load_scalar(v, (k_start + k_local) * v_stride_0 + kv_head * v_stride_1 + out_dim * v_stride_2));
          acc += weight * v_value;
        }
      }
    }
    o[q_idx * o_stride_0 + h_idx * o_stride_1 + out_dim * o_stride_2] = float_to_scalar<T>(acc);
  }
}

template <typename T>
void launch_dense_prefill_sm121_fwd(
    at::Tensor q,
    at::Tensor k,
    at::Tensor v,
    at::Tensor cumulative_seqlen_q,
    at::Tensor cumulative_seqlen_kv,
    at::Tensor o,
    at::Tensor lse,
    float softmax_scale,
    bool causal) {
  int total_q = q.size(0);
  int h_q = q.size(1);
  int h_kv = k.size(1);
  int d = q.size(2);
  int d_v = v.size(2);
  int batch_size = cumulative_seqlen_q.size(0) - 1;

  if (total_q == 0 || h_q == 0) {
    return;
  }

  static constexpr int kBlockThreads = 256;
  dim3 block(kBlockThreads);
  dim3 grid(total_q * h_q);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  dense_prefill_sm121_fwd_kernel<T><<<grid, block, 0, stream>>>(
      reinterpret_cast<const T*>(q.data_ptr()),
      reinterpret_cast<const T*>(k.data_ptr()),
      reinterpret_cast<const T*>(v.data_ptr()),
      reinterpret_cast<T*>(o.data_ptr()),
      lse.data_ptr<float>(),
      cumulative_seqlen_q.data_ptr<int>(),
      cumulative_seqlen_kv.data_ptr<int>(),
      batch_size,
      total_q,
      h_q,
      h_kv,
      d,
      d_v,
      q.stride(0),
      q.stride(1),
      q.stride(2),
      k.stride(0),
      k.stride(1),
      k.stride(2),
      v.stride(0),
      v.stride(1),
      v.stride(2),
      o.stride(0),
      o.stride(1),
      o.stride(2),
      lse.stride(0),
      lse.stride(1),
      softmax_scale,
      causal);
  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "SM121 dense prefill launch failed: ", cudaGetErrorString(err));
}

__device__ __forceinline__ bool dense_prefill_causal_allowed(bool causal, int q_local, int k_local, int q_len, int k_len) {
  return !causal || (k_local <= q_local + k_len - q_len);
}

template <typename T>
__device__ float dense_prefill_odot(
    const T* d_o,
    const T* o,
    int q_idx,
    int h_idx,
    int d_v,
    int64_t do_stride_0,
    int64_t do_stride_1,
    int64_t do_stride_2,
    int64_t o_stride_0,
    int64_t o_stride_1,
    int64_t o_stride_2) {
  float acc = 0.0f;
  for (int dim = 0; dim < d_v; ++dim) {
    float do_value = scalar_to_float(load_scalar(d_o, q_idx * do_stride_0 + h_idx * do_stride_1 + dim * do_stride_2));
    float o_value = scalar_to_float(load_scalar(o, q_idx * o_stride_0 + h_idx * o_stride_1 + dim * o_stride_2));
    acc += do_value * o_value;
  }
  return acc;
}

template <typename T>
__device__ float dense_prefill_dout_dot_v(
    const T* d_o,
    const T* v,
    int q_idx,
    int h_idx,
    int k_idx,
    int kv_head,
    int d_v,
    int64_t do_stride_0,
    int64_t do_stride_1,
    int64_t do_stride_2,
    int64_t v_stride_0,
    int64_t v_stride_1,
    int64_t v_stride_2) {
  float acc = 0.0f;
  for (int dim = 0; dim < d_v; ++dim) {
    float do_value = scalar_to_float(load_scalar(d_o, q_idx * do_stride_0 + h_idx * do_stride_1 + dim * do_stride_2));
    float v_value = scalar_to_float(load_scalar(v, k_idx * v_stride_0 + kv_head * v_stride_1 + dim * v_stride_2));
    acc += do_value * v_value;
  }
  return acc;
}

__device__ int find_batch_for_index(const int* cumulative_seqlen, int batch_size, int idx) {
  int batch_idx = 0;
  while (batch_idx + 1 < batch_size && idx >= cumulative_seqlen[batch_idx + 1]) {
    ++batch_idx;
  }
  return batch_idx;
}

template <typename T>
__global__ void dense_prefill_sm121_bwd_dq_kernel(
    const T* d_o,
    const T* q,
    const T* k,
    const T* v,
    const T* o,
    const float* lse,
    T* dq,
    const int* cumulative_seqlen_q,
    const int* cumulative_seqlen_kv,
    int batch_size,
    int total_q,
    int h_q,
    int h_kv,
    int d,
    int d_v,
    int64_t do_stride_0,
    int64_t do_stride_1,
    int64_t do_stride_2,
    int64_t q_stride_0,
    int64_t q_stride_1,
    int64_t q_stride_2,
    int64_t k_stride_0,
    int64_t k_stride_1,
    int64_t k_stride_2,
    int64_t v_stride_0,
    int64_t v_stride_1,
    int64_t v_stride_2,
    int64_t o_stride_0,
    int64_t o_stride_1,
    int64_t o_stride_2,
    int64_t lse_stride_0,
    int64_t lse_stride_1,
    int64_t dq_stride_0,
    int64_t dq_stride_1,
    int64_t dq_stride_2,
    float softmax_scale,
    bool causal) {
  int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total = static_cast<int64_t>(total_q) * h_q * d;
  if (linear >= total) {
    return;
  }

  int dim = linear % d;
  int h_idx = (linear / d) % h_q;
  int q_idx = linear / (d * h_q);
  int batch_idx = find_batch_for_index(cumulative_seqlen_q, batch_size, q_idx);
  int q_start = cumulative_seqlen_q[batch_idx];
  int q_end = cumulative_seqlen_q[batch_idx + 1];
  int k_start = cumulative_seqlen_kv[batch_idx];
  int k_end = cumulative_seqlen_kv[batch_idx + 1];
  int q_len = q_end - q_start;
  int k_len = k_end - k_start;
  int q_local = q_idx - q_start;
  int kv_head = h_idx / (h_q / h_kv);
  float lse_value = lse[q_idx * lse_stride_0 + h_idx * lse_stride_1];

  float acc = 0.0f;
  if (isfinite(lse_value)) {
    float odot = dense_prefill_odot(
        d_o, o, q_idx, h_idx, d_v,
        do_stride_0, do_stride_1, do_stride_2,
        o_stride_0, o_stride_1, o_stride_2);
    for (int k_local = 0; k_local < k_len; ++k_local) {
      if (dense_prefill_causal_allowed(causal, q_local, k_local, q_len, k_len)) {
        int k_idx = k_start + k_local;
        float logit = dense_prefill_logit(
            q, k, q_idx, h_idx, k_idx, kv_head, d,
            q_stride_0, q_stride_1, q_stride_2,
            k_stride_0, k_stride_1, k_stride_2,
            softmax_scale);
        float prob = expf(logit - lse_value);
        float dprob = dense_prefill_dout_dot_v(
            d_o, v, q_idx, h_idx, k_idx, kv_head, d_v,
            do_stride_0, do_stride_1, do_stride_2,
            v_stride_0, v_stride_1, v_stride_2);
        float ds = prob * (dprob - odot);
        float k_value = scalar_to_float(load_scalar(k, k_idx * k_stride_0 + kv_head * k_stride_1 + dim * k_stride_2));
        acc += ds * k_value;
      }
    }
  }
  dq[q_idx * dq_stride_0 + h_idx * dq_stride_1 + dim * dq_stride_2] = float_to_scalar<T>(acc * softmax_scale);
}

template <typename T>
__global__ void dense_prefill_sm121_bwd_dk_kernel(
    const T* d_o,
    const T* q,
    const T* k,
    const T* v,
    const T* o,
    const float* lse,
    T* dk,
    const int* cumulative_seqlen_q,
    const int* cumulative_seqlen_kv,
    int batch_size,
    int total_k,
    int h_q,
    int h_kv,
    int d,
    int d_v,
    int64_t do_stride_0,
    int64_t do_stride_1,
    int64_t do_stride_2,
    int64_t q_stride_0,
    int64_t q_stride_1,
    int64_t q_stride_2,
    int64_t k_stride_0,
    int64_t k_stride_1,
    int64_t k_stride_2,
    int64_t v_stride_0,
    int64_t v_stride_1,
    int64_t v_stride_2,
    int64_t o_stride_0,
    int64_t o_stride_1,
    int64_t o_stride_2,
    int64_t lse_stride_0,
    int64_t lse_stride_1,
    int64_t dk_stride_0,
    int64_t dk_stride_1,
    int64_t dk_stride_2,
    float softmax_scale,
    bool causal) {
  int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total = static_cast<int64_t>(total_k) * h_kv * d;
  if (linear >= total) {
    return;
  }

  int dim = linear % d;
  int kv_head = (linear / d) % h_kv;
  int k_idx = linear / (d * h_kv);
  int batch_idx = find_batch_for_index(cumulative_seqlen_kv, batch_size, k_idx);
  int q_start = cumulative_seqlen_q[batch_idx];
  int q_end = cumulative_seqlen_q[batch_idx + 1];
  int k_start = cumulative_seqlen_kv[batch_idx];
  int k_end = cumulative_seqlen_kv[batch_idx + 1];
  int q_len = q_end - q_start;
  int k_len = k_end - k_start;
  int k_local = k_idx - k_start;
  int heads_per_kv = h_q / h_kv;
  int h_begin = kv_head * heads_per_kv;
  int h_end = h_begin + heads_per_kv;

  float acc = 0.0f;
  for (int q_local = 0; q_local < q_len; ++q_local) {
    if (!dense_prefill_causal_allowed(causal, q_local, k_local, q_len, k_len)) {
      continue;
    }
    int q_idx = q_start + q_local;
    for (int h_idx = h_begin; h_idx < h_end; ++h_idx) {
      float lse_value = lse[q_idx * lse_stride_0 + h_idx * lse_stride_1];
      if (isfinite(lse_value)) {
        float logit = dense_prefill_logit(
            q, k, q_idx, h_idx, k_idx, kv_head, d,
            q_stride_0, q_stride_1, q_stride_2,
            k_stride_0, k_stride_1, k_stride_2,
            softmax_scale);
        float prob = expf(logit - lse_value);
        float odot = dense_prefill_odot(
            d_o, o, q_idx, h_idx, d_v,
            do_stride_0, do_stride_1, do_stride_2,
            o_stride_0, o_stride_1, o_stride_2);
        float dprob = dense_prefill_dout_dot_v(
            d_o, v, q_idx, h_idx, k_idx, kv_head, d_v,
            do_stride_0, do_stride_1, do_stride_2,
            v_stride_0, v_stride_1, v_stride_2);
        float ds = prob * (dprob - odot);
        float q_value = scalar_to_float(load_scalar(q, q_idx * q_stride_0 + h_idx * q_stride_1 + dim * q_stride_2));
        acc += ds * q_value;
      }
    }
  }
  dk[k_idx * dk_stride_0 + kv_head * dk_stride_1 + dim * dk_stride_2] = float_to_scalar<T>(acc * softmax_scale);
}

template <typename T>
__global__ void dense_prefill_sm121_bwd_dv_kernel(
    const T* d_o,
    const T* q,
    const T* k,
    const float* lse,
    T* dv,
    const int* cumulative_seqlen_q,
    const int* cumulative_seqlen_kv,
    int batch_size,
    int total_k,
    int h_q,
    int h_kv,
    int d,
    int d_v,
    int64_t do_stride_0,
    int64_t do_stride_1,
    int64_t do_stride_2,
    int64_t q_stride_0,
    int64_t q_stride_1,
    int64_t q_stride_2,
    int64_t k_stride_0,
    int64_t k_stride_1,
    int64_t k_stride_2,
    int64_t lse_stride_0,
    int64_t lse_stride_1,
    int64_t dv_stride_0,
    int64_t dv_stride_1,
    int64_t dv_stride_2,
    float softmax_scale,
    bool causal) {
  int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total = static_cast<int64_t>(total_k) * h_kv * d_v;
  if (linear >= total) {
    return;
  }

  int dim = linear % d_v;
  int kv_head = (linear / d_v) % h_kv;
  int k_idx = linear / (d_v * h_kv);
  int batch_idx = find_batch_for_index(cumulative_seqlen_kv, batch_size, k_idx);
  int q_start = cumulative_seqlen_q[batch_idx];
  int q_end = cumulative_seqlen_q[batch_idx + 1];
  int k_start = cumulative_seqlen_kv[batch_idx];
  int k_end = cumulative_seqlen_kv[batch_idx + 1];
  int q_len = q_end - q_start;
  int k_len = k_end - k_start;
  int k_local = k_idx - k_start;
  int heads_per_kv = h_q / h_kv;
  int h_begin = kv_head * heads_per_kv;
  int h_end = h_begin + heads_per_kv;

  float acc = 0.0f;
  for (int q_local = 0; q_local < q_len; ++q_local) {
    if (!dense_prefill_causal_allowed(causal, q_local, k_local, q_len, k_len)) {
      continue;
    }
    int q_idx = q_start + q_local;
    for (int h_idx = h_begin; h_idx < h_end; ++h_idx) {
      float lse_value = lse[q_idx * lse_stride_0 + h_idx * lse_stride_1];
      if (isfinite(lse_value)) {
        float logit = dense_prefill_logit(
            q, k, q_idx, h_idx, k_idx, kv_head, d,
            q_stride_0, q_stride_1, q_stride_2,
            k_stride_0, k_stride_1, k_stride_2,
            softmax_scale);
        float prob = expf(logit - lse_value);
        float do_value = scalar_to_float(load_scalar(d_o, q_idx * do_stride_0 + h_idx * do_stride_1 + dim * do_stride_2));
        acc += prob * do_value;
      }
    }
  }
  dv[k_idx * dv_stride_0 + kv_head * dv_stride_1 + dim * dv_stride_2] = float_to_scalar<T>(acc);
}

template <typename T>
void launch_dense_prefill_sm121_bwd(
    at::Tensor d_o,
    at::Tensor q,
    at::Tensor k,
    at::Tensor v,
    at::Tensor o,
    at::Tensor lse,
    at::Tensor cumulative_seqlen_q,
    at::Tensor cumulative_seqlen_kv,
    at::Tensor dq,
    at::Tensor dk,
    at::Tensor dv,
    float softmax_scale,
    bool causal) {
  int total_q = q.size(0);
  int total_k = k.size(0);
  int h_q = q.size(1);
  int h_kv = k.size(1);
  int d = q.size(2);
  int d_v = v.size(2);
  int batch_size = cumulative_seqlen_q.size(0) - 1;

  static constexpr int kBlockThreads = 256;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

  int64_t dq_total = static_cast<int64_t>(total_q) * h_q * d;
  dense_prefill_sm121_bwd_dq_kernel<T><<<static_cast<unsigned int>((dq_total + kBlockThreads - 1) / kBlockThreads), kBlockThreads, 0, stream>>>(
      reinterpret_cast<const T*>(d_o.data_ptr()),
      reinterpret_cast<const T*>(q.data_ptr()),
      reinterpret_cast<const T*>(k.data_ptr()),
      reinterpret_cast<const T*>(v.data_ptr()),
      reinterpret_cast<const T*>(o.data_ptr()),
      lse.data_ptr<float>(),
      reinterpret_cast<T*>(dq.data_ptr()),
      cumulative_seqlen_q.data_ptr<int>(),
      cumulative_seqlen_kv.data_ptr<int>(),
      batch_size, total_q, h_q, h_kv, d, d_v,
      d_o.stride(0), d_o.stride(1), d_o.stride(2),
      q.stride(0), q.stride(1), q.stride(2),
      k.stride(0), k.stride(1), k.stride(2),
      v.stride(0), v.stride(1), v.stride(2),
      o.stride(0), o.stride(1), o.stride(2),
      lse.stride(0), lse.stride(1),
      dq.stride(0), dq.stride(1), dq.stride(2),
      softmax_scale, causal);
  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "SM121 dense prefill dQ launch failed: ", cudaGetErrorString(err));

  int64_t dk_total = static_cast<int64_t>(total_k) * h_kv * d;
  dense_prefill_sm121_bwd_dk_kernel<T><<<static_cast<unsigned int>((dk_total + kBlockThreads - 1) / kBlockThreads), kBlockThreads, 0, stream>>>(
      reinterpret_cast<const T*>(d_o.data_ptr()),
      reinterpret_cast<const T*>(q.data_ptr()),
      reinterpret_cast<const T*>(k.data_ptr()),
      reinterpret_cast<const T*>(v.data_ptr()),
      reinterpret_cast<const T*>(o.data_ptr()),
      lse.data_ptr<float>(),
      reinterpret_cast<T*>(dk.data_ptr()),
      cumulative_seqlen_q.data_ptr<int>(),
      cumulative_seqlen_kv.data_ptr<int>(),
      batch_size, total_k, h_q, h_kv, d, d_v,
      d_o.stride(0), d_o.stride(1), d_o.stride(2),
      q.stride(0), q.stride(1), q.stride(2),
      k.stride(0), k.stride(1), k.stride(2),
      v.stride(0), v.stride(1), v.stride(2),
      o.stride(0), o.stride(1), o.stride(2),
      lse.stride(0), lse.stride(1),
      dk.stride(0), dk.stride(1), dk.stride(2),
      softmax_scale, causal);
  err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "SM121 dense prefill dK launch failed: ", cudaGetErrorString(err));

  int64_t dv_total = static_cast<int64_t>(total_k) * h_kv * d_v;
  dense_prefill_sm121_bwd_dv_kernel<T><<<static_cast<unsigned int>((dv_total + kBlockThreads - 1) / kBlockThreads), kBlockThreads, 0, stream>>>(
      reinterpret_cast<const T*>(d_o.data_ptr()),
      reinterpret_cast<const T*>(q.data_ptr()),
      reinterpret_cast<const T*>(k.data_ptr()),
      lse.data_ptr<float>(),
      reinterpret_cast<T*>(dv.data_ptr()),
      cumulative_seqlen_q.data_ptr<int>(),
      cumulative_seqlen_kv.data_ptr<int>(),
      batch_size, total_k, h_q, h_kv, d, d_v,
      d_o.stride(0), d_o.stride(1), d_o.stride(2),
      q.stride(0), q.stride(1), q.stride(2),
      k.stride(0), k.stride(1), k.stride(2),
      lse.stride(0), lse.stride(1),
      dv.stride(0), dv.stride(1), dv.stride(2),
      softmax_scale, causal);
  err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "SM121 dense prefill dV launch failed: ", cudaGetErrorString(err));
}

void check_dense_prefill_inputs(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& cumulative_seqlen_q,
    const at::Tensor& cumulative_seqlen_kv,
    const at::Tensor& o,
    const at::Tensor& lse,
    int mask_mode_code) {
  TORCH_CHECK(q.is_cuda(), "q must be CUDA");
  TORCH_CHECK(k.is_cuda(), "k must be CUDA");
  TORCH_CHECK(v.is_cuda(), "v must be CUDA");
  TORCH_CHECK(cumulative_seqlen_q.is_cuda(), "cumulative_seqlen_q must be CUDA");
  TORCH_CHECK(cumulative_seqlen_kv.is_cuda(), "cumulative_seqlen_kv must be CUDA");
  TORCH_CHECK(o.is_cuda(), "o must be CUDA");
  TORCH_CHECK(lse.is_cuda(), "lse must be CUDA");

  TORCH_CHECK(q.dim() == 3, "q must have shape [total_q, h_q, d]");
  TORCH_CHECK(k.dim() == 3, "k must have shape [total_k, h_kv, d]");
  TORCH_CHECK(v.dim() == 3, "v must have shape [total_k, h_kv, d_v]");
  TORCH_CHECK(o.dim() == 3, "o must have shape [total_q, h_q, d_v]");
  TORCH_CHECK(lse.dim() == 2, "lse must have shape [total_q, h_q]");
  TORCH_CHECK(cumulative_seqlen_q.dim() == 1, "cumulative_seqlen_q must be 1D");
  TORCH_CHECK(cumulative_seqlen_kv.dim() == 1, "cumulative_seqlen_kv must be 1D");
  TORCH_CHECK(cumulative_seqlen_q.size(0) == cumulative_seqlen_kv.size(0), "cumulative seqlen tensors must have the same length");

  TORCH_CHECK(q.scalar_type() == at::ScalarType::BFloat16 || q.scalar_type() == at::ScalarType::Half, "SM121 dense prefill supports BF16 and FP16");
  TORCH_CHECK(k.scalar_type() == q.scalar_type(), "k dtype must match q dtype");
  TORCH_CHECK(v.scalar_type() == q.scalar_type(), "v dtype must match q dtype");
  TORCH_CHECK(o.scalar_type() == q.scalar_type(), "o dtype must match q dtype");
  TORCH_CHECK(lse.scalar_type() == at::ScalarType::Float, "lse must be float32");
  TORCH_CHECK(cumulative_seqlen_q.scalar_type() == at::ScalarType::Int, "cumulative_seqlen_q must be int32");
  TORCH_CHECK(cumulative_seqlen_kv.scalar_type() == at::ScalarType::Int, "cumulative_seqlen_kv must be int32");

  TORCH_CHECK(q.size(0) == o.size(0), "q and o total_q mismatch");
  TORCH_CHECK(q.size(1) == o.size(1), "q and o h_q mismatch");
  TORCH_CHECK(v.size(2) == o.size(2), "v and o d_v mismatch");
  TORCH_CHECK(q.size(2) == k.size(2), "q and k head dimensions must match");
  TORCH_CHECK(k.size(0) == v.size(0), "k and v total_k mismatch");
  TORCH_CHECK(k.size(1) == v.size(1), "k and v h_kv mismatch");
  TORCH_CHECK(q.size(1) % k.size(1) == 0, "h_q must be divisible by h_kv");
  TORCH_CHECK(lse.size(0) == q.size(0), "lse total_q mismatch");
  TORCH_CHECK(lse.size(1) == q.size(1), "lse h_q mismatch");
  TORCH_CHECK(mask_mode_code == static_cast<int>(MaskMode::kResidual) || mask_mode_code == static_cast<int>(MaskMode::kCausal), "Unsupported mask mode for SM121 dense prefill");
}

void check_dense_prefill_bwd_inputs(
    const at::Tensor& d_o,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& o,
    const at::Tensor& lse,
    const at::Tensor& cumulative_seqlen_q,
    const at::Tensor& cumulative_seqlen_kv,
    const at::Tensor& dq,
    const at::Tensor& dk,
    const at::Tensor& dv,
    int mask_mode_code) {
  check_dense_prefill_inputs(q, k, v, cumulative_seqlen_q, cumulative_seqlen_kv, o, lse, mask_mode_code);
  TORCH_CHECK(d_o.is_cuda(), "d_o must be CUDA");
  TORCH_CHECK(dq.is_cuda(), "dq must be CUDA");
  TORCH_CHECK(dk.is_cuda(), "dk must be CUDA");
  TORCH_CHECK(dv.is_cuda(), "dv must be CUDA");

  TORCH_CHECK(d_o.dim() == 3, "d_o must have shape [total_q, h_q, d_v]");
  TORCH_CHECK(dq.dim() == 3, "dq must have shape [total_q, h_q, d]");
  TORCH_CHECK(dk.dim() == 3, "dk must have shape [total_k, h_kv, d]");
  TORCH_CHECK(dv.dim() == 3, "dv must have shape [total_k, h_kv, d_v]");

  TORCH_CHECK(d_o.scalar_type() == q.scalar_type(), "d_o dtype must match q dtype");
  TORCH_CHECK(dq.scalar_type() == q.scalar_type(), "dq dtype must match q dtype");
  TORCH_CHECK(dk.scalar_type() == q.scalar_type(), "dk dtype must match q dtype");
  TORCH_CHECK(dv.scalar_type() == q.scalar_type(), "dv dtype must match q dtype");

  TORCH_CHECK(d_o.size(0) == q.size(0), "d_o total_q mismatch");
  TORCH_CHECK(d_o.size(1) == q.size(1), "d_o h_q mismatch");
  TORCH_CHECK(d_o.size(2) == v.size(2), "d_o d_v mismatch");
  TORCH_CHECK(dq.size(0) == q.size(0) && dq.size(1) == q.size(1) && dq.size(2) == q.size(2), "dq shape must match q");
  TORCH_CHECK(dk.size(0) == k.size(0) && dk.size(1) == k.size(1) && dk.size(2) == k.size(2), "dk shape must match k");
  TORCH_CHECK(dv.size(0) == v.size(0) && dv.size(1) == v.size(1) && dv.size(2) == v.size(2), "dv shape must match v");
}

}  // namespace

void FMHACutlassSM121FwdRun(at::Tensor workspace_buffer, at::Tensor q, at::Tensor k,
                            at::Tensor v, at::Tensor cumulative_seqlen_q,
                            at::Tensor cumulative_seqlen_kv, at::Tensor o, at::Tensor lse,
                            int mask_mode_code, float softmax_scale, int max_seqlen_q,
                            int max_seqlen_kv, bool is_varlen) {
  (void)workspace_buffer;
  (void)max_seqlen_q;
  (void)max_seqlen_kv;
  (void)is_varlen;

  const c10::cuda::OptionalCUDAGuard device_guard(q.device());
  cudaDeviceProp prop{};
  cudaError_t prop_err = cudaGetDeviceProperties(&prop, q.get_device());
  TORCH_CHECK(prop_err == cudaSuccess, "cudaGetDeviceProperties failed: ", cudaGetErrorString(prop_err));
  TORCH_CHECK(prop.major == 12 && prop.minor == 1, "SM121 dense prefill called on non-SM121 device");

  check_dense_prefill_inputs(q, k, v, cumulative_seqlen_q, cumulative_seqlen_kv, o, lse, mask_mode_code);
  bool causal = mask_mode_code == static_cast<int>(MaskMode::kCausal);

  if (q.scalar_type() == at::ScalarType::BFloat16) {
    launch_dense_prefill_sm121_fwd<__nv_bfloat16>(q, k, v, cumulative_seqlen_q, cumulative_seqlen_kv, o, lse, softmax_scale, causal);
  } else if (q.scalar_type() == at::ScalarType::Half) {
    launch_dense_prefill_sm121_fwd<__half>(q, k, v, cumulative_seqlen_q, cumulative_seqlen_kv, o, lse, softmax_scale, causal);
  } else {
    TORCH_CHECK(false, "Unsupported dtype for SM121 dense prefill");
  }
}

void FMHACutlassSM121BwdRun(at::Tensor workspace_buffer, at::Tensor d_o, at::Tensor q, at::Tensor k,
                            at::Tensor v, at::Tensor o, at::Tensor lse,
                            at::Tensor cumulative_seqlen_q, at::Tensor cumulative_seqlen_kv,
                            at::Tensor dq, at::Tensor dk, at::Tensor dv,
                            int mask_mode_code, float softmax_scale, int max_seqlen_q,
                            int max_seqlen_kv, bool is_varlen) {
  (void)workspace_buffer;
  (void)max_seqlen_q;
  (void)max_seqlen_kv;
  (void)is_varlen;

  const c10::cuda::OptionalCUDAGuard device_guard(q.device());
  cudaDeviceProp prop{};
  cudaError_t prop_err = cudaGetDeviceProperties(&prop, q.get_device());
  TORCH_CHECK(prop_err == cudaSuccess, "cudaGetDeviceProperties failed: ", cudaGetErrorString(prop_err));
  TORCH_CHECK(prop.major == 12 && prop.minor == 1, "SM121 dense prefill backward called on non-SM121 device");

  check_dense_prefill_bwd_inputs(
      d_o, q, k, v, o, lse, cumulative_seqlen_q, cumulative_seqlen_kv,
      dq, dk, dv, mask_mode_code);
  bool causal = mask_mode_code == static_cast<int>(MaskMode::kCausal);

  if (q.scalar_type() == at::ScalarType::BFloat16) {
    launch_dense_prefill_sm121_bwd<__nv_bfloat16>(
        d_o, q, k, v, o, lse, cumulative_seqlen_q, cumulative_seqlen_kv,
        dq, dk, dv, softmax_scale, causal);
  } else if (q.scalar_type() == at::ScalarType::Half) {
    launch_dense_prefill_sm121_bwd<__half>(
        d_o, q, k, v, o, lse, cumulative_seqlen_q, cumulative_seqlen_kv,
        dq, dk, dv, softmax_scale, causal);
  } else {
    TORCH_CHECK(false, "Unsupported dtype for SM121 dense prefill backward");
  }
}

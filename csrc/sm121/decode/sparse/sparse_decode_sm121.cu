#include "interface.h"

#include <cstdint>
#include <optional>
#include <tuple>

#include <ATen/Functions.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Exception.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace sm121 {
namespace {

struct DecodeScope {
  const uint8_t* kv;
  const int* indices;
  const int* topk_length;
  int num_blocks;
  int page_block_size;
  int topk;
  int64_t stride_kv_block;
  int64_t stride_kv_row;
  int64_t stride_indices_b;
  int64_t stride_indices_s;
};

__device__ __forceinline__ float load_bf16(const uint8_t* ptr) {
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(ptr));
}

__device__ __forceinline__ float load_fp8_e4m3(const uint8_t* ptr) {
  return static_cast<float>(*reinterpret_cast<const __nv_fp8_e4m3*>(ptr));
}

__device__ __forceinline__ float load_fp8_e8m0(const uint8_t* ptr) {
  // CUDA's scalar __nv_fp8_e8m0 conversion is not consistently usable in
  // device code. PyTorch's float8_e8m0fnu stores powers of two as an unbiased
  // byte exponent with 127 mapping to 1.0.
  return ldexpf(1.0f, static_cast<int>(*ptr) - 127);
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

__device__ float load_dequant_kv(
    const uint8_t* kv,
    int token_index,
    int dim,
    int num_blocks,
    int page_block_size,
    int64_t stride_block,
    int64_t stride_row,
    bool model1) {
  int block_idx = token_index / page_block_size;
  int row_idx = token_index - block_idx * page_block_size;
  if (block_idx < 0 || block_idx >= num_blocks || row_idx < 0 || row_idx >= page_block_size) {
    return 0.0f;
  }

  const uint8_t* block_base = kv + block_idx * stride_block;
  if (!model1) {
    const uint8_t* row_base = block_base + row_idx * stride_row;
    static constexpr int kNope = 512;
    static constexpr int kScaleBytes = 4 * static_cast<int>(sizeof(float));
    if (dim < kNope) {
      float value = load_fp8_e4m3(row_base + dim);
      float scale = reinterpret_cast<const float*>(row_base + kNope)[dim / 128];
      return value * scale;
    }
    return load_bf16(row_base + kNope + kScaleBytes + (dim - kNope) * static_cast<int>(sizeof(__nv_bfloat16)));
  }

  static constexpr int kModel1Nope = 448;
  static constexpr int kModel1RopeBytes = 64 * static_cast<int>(sizeof(__nv_bfloat16));
  static constexpr int kModel1TokenBytes = kModel1Nope + kModel1RopeBytes;
  static constexpr int kModel1ScalesPerToken = 8;
  const uint8_t* row_base = block_base + row_idx * kModel1TokenBytes;
  if (dim < kModel1Nope) {
    float value = load_fp8_e4m3(row_base + dim);
    const uint8_t* scale_base = block_base + page_block_size * kModel1TokenBytes;
    float scale = load_fp8_e8m0(scale_base + row_idx * kModel1ScalesPerToken + dim / 64);
    return value * scale;
  }
  return load_bf16(row_base + kModel1Nope + (dim - kModel1Nope) * static_cast<int>(sizeof(__nv_bfloat16)));
}

__device__ __forceinline__ bool valid_scope_token(
    const DecodeScope& scope,
    int b,
    int s,
    int topk_idx,
    int& token_index) {
  if (topk_idx >= scope.topk) {
    return false;
  }
  int valid_topk = scope.topk_length == nullptr ? scope.topk : scope.topk_length[b];
  valid_topk = max(0, min(valid_topk, scope.topk));
  if (topk_idx >= valid_topk) {
    return false;
  }
  token_index = scope.indices[b * scope.stride_indices_b + s * scope.stride_indices_s + topk_idx];
  if (token_index < 0) {
    return false;
  }
  int block_idx = token_index / scope.page_block_size;
  return block_idx >= 0 && block_idx < scope.num_blocks;
}

__device__ float sparse_decode_logit(
    const __nv_bfloat16* q,
    const DecodeScope& scope,
    int token_index,
    int b,
    int s,
    int h,
    int d,
    int64_t q_stride_b,
    int64_t q_stride_s,
    int64_t q_stride_h,
    bool model1,
    float sm_scale) {
  float acc = 0.0f;
  for (int dim = 0; dim < d; ++dim) {
    float q_value = __bfloat162float(q[b * q_stride_b + s * q_stride_s + h * q_stride_h + dim]);
    float kv_value = load_dequant_kv(
        scope.kv, token_index, dim, scope.num_blocks, scope.page_block_size,
        scope.stride_kv_block, scope.stride_kv_row, model1);
    acc += q_value * kv_value;
  }
  return acc * sm_scale;
}

__global__ void sparse_decode_sm121_kernel(
    const __nv_bfloat16* q,
    DecodeScope scope0,
    DecodeScope scope1,
    bool have_scope1,
    const float* attn_sink,
    __nv_bfloat16* out,
    float* lse,
    int bsz,
    int s_q,
    int h_q,
    int d_qk,
    int d_v,
    int64_t q_stride_b,
    int64_t q_stride_s,
    int64_t q_stride_h,
    int64_t out_stride_b,
    int64_t out_stride_s,
    int64_t out_stride_h,
    int64_t lse_stride_b,
    int64_t lse_stride_h,
    bool model1,
    float sm_scale) {
  static constexpr int kBlockThreads = 256;
  __shared__ float shared[kBlockThreads];

  int linear = blockIdx.x;
  int h = linear % h_q;
  int s = (linear / h_q) % s_q;
  int b = linear / (s_q * h_q);
  if (b >= bsz) {
    return;
  }

  auto update_max = [&](const DecodeScope& scope, float& thread_max) {
    for (int topk_idx = threadIdx.x; topk_idx < scope.topk; topk_idx += blockDim.x) {
      int token_index = -1;
      if (valid_scope_token(scope, b, s, topk_idx, token_index)) {
        float logit = sparse_decode_logit(
            q, scope, token_index, b, s, h, d_qk,
            q_stride_b, q_stride_s, q_stride_h, model1, sm_scale);
        thread_max = fmaxf(thread_max, logit);
      }
    }
  };

  float thread_max = -INFINITY;
  update_max(scope0, thread_max);
  if (have_scope1) {
    update_max(scope1, thread_max);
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

  auto update_sum = [&](const DecodeScope& scope, float& thread_sum) {
    for (int topk_idx = threadIdx.x; topk_idx < scope.topk; topk_idx += blockDim.x) {
      int token_index = -1;
      if (valid_scope_token(scope, b, s, topk_idx, token_index)) {
        float logit = sparse_decode_logit(
            q, scope, token_index, b, s, h, d_qk,
            q_stride_b, q_stride_s, q_stride_h, model1, sm_scale);
        thread_sum += expf(logit - max_logit);
      }
    }
  };

  float thread_sum = 0.0f;
  if (!no_attendable_keys) {
    update_sum(scope0, thread_sum);
    if (have_scope1) {
      update_sum(scope1, thread_sum);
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
    lse_for_o = no_attendable_keys ? attn_sink[h] : logaddexpf_sm121(orig_lse, attn_sink[h]);
  }

  if (threadIdx.x == 0) {
    lse[b * lse_stride_b + h * lse_stride_h + s] = orig_lse;
  }

  auto update_out = [&](const DecodeScope& scope, int out_dim, float& acc) {
    for (int topk_idx = 0; topk_idx < scope.topk; ++topk_idx) {
      int token_index = -1;
      if (valid_scope_token(scope, b, s, topk_idx, token_index)) {
        float logit = sparse_decode_logit(
            q, scope, token_index, b, s, h, d_qk,
            q_stride_b, q_stride_s, q_stride_h, model1, sm_scale);
        float weight = expf(logit - lse_for_o);
        float v_value = load_dequant_kv(
            scope.kv, token_index, out_dim, scope.num_blocks, scope.page_block_size,
            scope.stride_kv_block, scope.stride_kv_row, model1);
        acc += weight * v_value;
      }
    }
  };

  for (int out_dim = threadIdx.x; out_dim < d_v; out_dim += blockDim.x) {
    float acc = 0.0f;
    if (!no_attendable_keys && !isinf(lse_for_o)) {
      update_out(scope0, out_dim, acc);
      if (have_scope1) {
        update_out(scope1, out_dim, acc);
      }
    }
    out[b * out_stride_b + s * out_stride_s + h * out_stride_h + out_dim] = store_bf16(acc);
  }
}

DecodeScope make_scope(
    const at::Tensor& kv,
    const at::Tensor& indices,
    const std::optional<at::Tensor>& topk_length) {
  return {
      reinterpret_cast<const uint8_t*>(kv.data_ptr()),
      indices.data_ptr<int>(),
      topk_length.has_value() ? topk_length->data_ptr<int>() : nullptr,
      static_cast<int>(kv.size(0)),
      static_cast<int>(kv.size(1)),
      static_cast<int>(indices.size(2)),
      kv.stride(0),
      kv.stride(1),
      indices.stride(0),
      indices.stride(1),
  };
}

bool is_fp8_byte_dtype(at::ScalarType dtype) {
  return dtype == at::ScalarType::Float8_e4m3fn ||
         dtype == at::ScalarType::Char ||
         dtype == at::ScalarType::Byte;
}

int bytes_per_token(int d_qk) {
  if (d_qk == 576) {
    return 512 + 4 * static_cast<int>(sizeof(float)) + 64 * static_cast<int>(sizeof(__nv_bfloat16));
  }
  if (d_qk == 512) {
    return 448 + 64 * static_cast<int>(sizeof(__nv_bfloat16)) + 8;
  }
  TORCH_CHECK(false, "Unsupported sparse decode head dimension: ", d_qk);
}

void check_scope(
    const at::Tensor& kv,
    const at::Tensor& indices,
    const std::optional<at::Tensor>& topk_length,
    int b,
    int s_q,
    int d_qk,
    const char* name) {
  TORCH_CHECK(kv.is_cuda(), name, " kv must be CUDA");
  TORCH_CHECK(indices.is_cuda(), name, " indices must be CUDA");
  TORCH_CHECK(!topk_length.has_value() || topk_length->is_cuda(), name, " topk_length must be CUDA");
  TORCH_CHECK(kv.dim() == 4, name, " kv must have shape [num_blocks, page_block_size, h_k, bytes_per_token]");
  TORCH_CHECK(indices.dim() == 3, name, " indices must have shape [b, s_q, topk]");
  TORCH_CHECK(kv.size(2) == 1, name, " kv h_k must be 1");
  TORCH_CHECK(kv.size(3) == bytes_per_token(d_qk), name, " kv bytes_per_token mismatch");
  TORCH_CHECK(indices.size(0) == b && indices.size(1) == s_q, name, " indices shape mismatch");
  TORCH_CHECK(indices.size(2) > 0, name, " topk must be positive");
  TORCH_CHECK(is_fp8_byte_dtype(kv.scalar_type()), name, " kv must be float8_e4m3fn/int8/uint8");
  TORCH_CHECK(indices.scalar_type() == at::ScalarType::Int, name, " indices must be int32");
  TORCH_CHECK(!topk_length.has_value() || (topk_length->dim() == 1 && topk_length->size(0) == b), name, " topk_length must have shape [b]");
  TORCH_CHECK(!topk_length.has_value() || topk_length->scalar_type() == at::ScalarType::Int, name, " topk_length must be int32");
  TORCH_CHECK(kv.stride(-1) == 1, name, " kv must have contiguous last dimension");
  TORCH_CHECK(indices.stride(-1) == 1, name, " indices must have contiguous last dimension");
  TORCH_CHECK(!topk_length.has_value() || topk_length->is_contiguous(), name, " topk_length must be contiguous");
  TORCH_CHECK(kv.stride(1) == kv.size(3), name, " each KV token must be contiguous");
}

void check_inputs(
    const at::Tensor& q,
    const at::Tensor& kv,
    const at::Tensor& indices,
    const std::optional<at::Tensor>& topk_length,
    const std::optional<at::Tensor>& attn_sink,
    const std::optional<at::Tensor>& extra_kv,
    const std::optional<at::Tensor>& extra_indices,
    const std::optional<at::Tensor>& extra_topk_length,
    int d_v) {
  TORCH_CHECK(q.is_cuda(), "q must be CUDA");
  TORCH_CHECK(q.dim() == 4, "q must have shape [b, s_q, h_q, d_qk]");
  TORCH_CHECK(q.scalar_type() == at::ScalarType::BFloat16, "SM121 sparse decode supports BF16 q");
  TORCH_CHECK(q.stride(-1) == 1, "q must have contiguous last dimension");
  TORCH_CHECK(q.size(0) > 0 && q.size(1) > 0 && q.size(2) > 0, "q dimensions must be positive");
  TORCH_CHECK(q.size(3) == 512 || q.size(3) == 576, "q head dimension must be 512 or 576");
  TORCH_CHECK(d_v == 512, "SM121 sparse decode supports d_v == 512");
  TORCH_CHECK(!attn_sink.has_value() || (attn_sink->is_cuda() && attn_sink->dim() == 1 && attn_sink->size(0) == q.size(2)), "attn_sink must be CUDA [h_q]");
  TORCH_CHECK(!attn_sink.has_value() || (attn_sink->scalar_type() == at::ScalarType::Float && attn_sink->is_contiguous()), "attn_sink must be contiguous float32");
  check_scope(kv, indices, topk_length, q.size(0), q.size(1), q.size(3), "primary");
  if (extra_kv.has_value()) {
    TORCH_CHECK(extra_indices.has_value(), "extra_indices must be provided with extra_kv");
    check_scope(*extra_kv, *extra_indices, extra_topk_length, q.size(0), q.size(1), q.size(3), "extra");
  } else {
    TORCH_CHECK(!extra_indices.has_value(), "extra_indices must not be provided without extra_kv");
    TORCH_CHECK(!extra_topk_length.has_value(), "extra_topk_length must not be provided without extra_kv");
  }
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, std::optional<at::Tensor>>
sparse_attn_decode(
    const at::Tensor& q,
    const at::Tensor& kv,
    const at::Tensor& indices,
    const std::optional<at::Tensor>& topk_length,
    const std::optional<at::Tensor>& attn_sink,
    std::optional<at::Tensor>& tile_scheduler_metadata,
    std::optional<at::Tensor>& num_splits,
    const std::optional<at::Tensor>& extra_kv,
    const std::optional<at::Tensor>& extra_indices,
    const std::optional<at::Tensor>& extra_topk_length,
    int d_v,
    float sm_scale) {
  (void)tile_scheduler_metadata;
  (void)num_splits;

  const c10::cuda::OptionalCUDAGuard device_guard(q.device());
  check_inputs(q, kv, indices, topk_length, attn_sink, extra_kv, extra_indices, extra_topk_length, d_v);

  cudaDeviceProp prop{};
  cudaError_t prop_err = cudaGetDeviceProperties(&prop, q.get_device());
  TORCH_CHECK(prop_err == cudaSuccess, "cudaGetDeviceProperties failed: ", cudaGetErrorString(prop_err));
  TORCH_CHECK(prop.major == 12 && prop.minor == 1, "SM121 sparse decode called on non-SM121 device");

  at::Tensor out = at::empty({q.size(0), q.size(1), q.size(2), d_v}, q.options());
  at::Tensor lse = at::empty({q.size(0), q.size(2), q.size(1)}, q.options().dtype(at::kFloat));

  DecodeScope scope0 = make_scope(kv, indices, topk_length);
  DecodeScope scope1{};
  bool have_scope1 = extra_kv.has_value();
  if (have_scope1) {
    scope1 = make_scope(*extra_kv, *extra_indices, extra_topk_length);
  }

  static constexpr int kBlockThreads = 256;
  dim3 block(kBlockThreads);
  dim3 grid(q.size(0) * q.size(1) * q.size(2));
  sparse_decode_sm121_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream().stream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
      scope0,
      scope1,
      have_scope1,
      attn_sink.has_value() ? attn_sink->data_ptr<float>() : nullptr,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      lse.data_ptr<float>(),
      q.size(0),
      q.size(1),
      q.size(2),
      q.size(3),
      d_v,
      q.stride(0),
      q.stride(1),
      q.stride(2),
      out.stride(0),
      out.stride(1),
      out.stride(2),
      lse.stride(0),
      lse.stride(1),
      q.size(3) == 512,
      sm_scale);
  cudaError_t err = cudaGetLastError();
  TORCH_CHECK(err == cudaSuccess, "SM121 sparse decode launch failed: ", cudaGetErrorString(err));

  return {out, lse, std::nullopt, std::nullopt};
}

}  // namespace sm121

#pragma once

#include "common.h"

#include "sm100/prefill/dense/interface.h"
#include "sm121/prefill/dense/interface.h"

static void dense_prefill_fwd_interface(
    at::Tensor workspace_buffer,
    at::Tensor q,
    at::Tensor k,
    at::Tensor v,
    at::Tensor cumulative_seqlen_q,
    at::Tensor cumulative_seqlen_kv,
    at::Tensor o,
    at::Tensor lse,
    int mask_mode_code,
    float softmax_scale,
    int max_seqlen_q,
    int max_seqlen_kv,
    bool is_varlen
) {
    const c10::cuda::OptionalCUDAGuard device_guard(q.device());
    Arch arch;
    if (arch.is_sm121a()) {
        return FMHACutlassSM121FwdRun(
            workspace_buffer, q, k, v,
            cumulative_seqlen_q, cumulative_seqlen_kv,
            o, lse,
            mask_mode_code, softmax_scale, max_seqlen_q, max_seqlen_kv, is_varlen
        );
    }

    return FMHACutlassSM100FwdRun(
        workspace_buffer, q, k, v,
        cumulative_seqlen_q, cumulative_seqlen_kv,
        o, lse,
        mask_mode_code, softmax_scale, max_seqlen_q, max_seqlen_kv, is_varlen
    );
}

static void dense_prefill_bwd_interface(
    at::Tensor workspace_buffer,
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
    int mask_mode_code,
    float softmax_scale,
    int max_seqlen_q,
    int max_seqlen_kv,
    bool is_varlen
) {
    const c10::cuda::OptionalCUDAGuard device_guard(q.device());
    Arch arch;
    if (arch.is_sm121a()) {
        return FMHACutlassSM121BwdRun(
            workspace_buffer, d_o, q, k, v, o, lse,
            cumulative_seqlen_q, cumulative_seqlen_kv,
            dq, dk, dv,
            mask_mode_code, softmax_scale, max_seqlen_q, max_seqlen_kv, is_varlen
        );
    }

    TORCH_CHECK(
        q.size(1) == k.size(1),
        "SM100 dense prefill backward doesn't support GQA now. num_qo_heads: ",
        q.size(1),
        ", num_kv_heads: ",
        k.size(1),
        "."
    );
    return FMHACutlassSM100BwdRun(
        workspace_buffer, d_o, q, k, v, o, lse,
        cumulative_seqlen_q, cumulative_seqlen_kv,
        dq, dk, dv,
        mask_mode_code, softmax_scale, max_seqlen_q, max_seqlen_kv, is_varlen
    );
}

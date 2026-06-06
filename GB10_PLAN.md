# GB10 FlashMLA Plan

## 2026-05-31: SM121A build validation

- Branch: `gb10/flashmla-sm121a-build`
- Base: `gb10-release-discipline` at `c52ce0a`
- GitHub search:
  - Upstream `DeepSeek-AI/FlashMLA`: no matching Issues or PRs for `sm121`,
    `sm_121`, `GB10`, `DGX Spark`, `sm120`, `sm_120`, `Blackwell`, `NVFP4`,
    `MXFP4`, `FP4`, `CUDA 13`, or `aarch64`.
  - Fork `gardner/FlashMLA`: no matching Issues or PRs for the same terms.
- Current hypothesis:
  - The release-discipline branch selects `FLASH_MLA_CUDA_ARCHS=121a`, but the
    actual CUDA sources and runtime gates may still assume SM90A or SM100F.
  - First validation target is a CUDA 13 native wheel build with only SM121A
    images.
  - If SM90/SM100 assumptions block compilation, keep the failure loud and port
    only the kernel family needed for the failing path.
- Build findings:
  - The first native build failed because CUDA 13's CCCL headers were not on the
    extension include path (`cuda/std/utility` was missing). No `apt-get`
    package was needed: `cuda-cccl-13-0` was already installed and the target
    headers exist under `/usr/local/cuda-13.0/targets/sbsa-linux/include/cccl`.
  - Adding CUDA 13 CCCL include discovery to `setup.py` unblocked host
    compilation.
  - Widening the SM100 device guards to compile real SM100 kernels for SM121A
    failed in `ptxas`: `tcgen05.fence`, `tcgen05.commit`, `tcgen05.mma.ws`,
    `.cta_group::1`, and `.kind::f16` are not supported for `.target sm_121a`.
    SM121A needs native kernels; the SM100 tcgen05 paths cannot be reused as-is.
  - Native SM121A coverage now exists for the public FlashMLA paths exercised by
    the GB10 harness: dense prefill forward/backward, dense decode, sparse
    prefill, and sparse decode.
  - The SM121A kernels are correctness-first CUDA implementations under
    `csrc/sm121`. Performance tuning and replacement with warp-specialized
    kernels remain future work.
  - MODEL1 sparse decode uses a block-structured FP8 cache layout: token
    NoPE/RoPE rows are packed separately from the per-token E8M0 scale records.
    The SM121A loader handles that layout directly instead of treating MODEL1 as
    a simple 584-byte row-strided record.
- Validation log:
  - `uv run --with pytest pytest tests/test_gb10_release_discipline.py`: pass.
  - Host CUDA tools: `nvcc`/`ptxas` 13.0.88.
  - `FLASH_MLA_CUDA_ARCHS=121a MAX_JOBS=2 NVCC_THREADS=2 uv run --python 3.12 --with setuptools --with wheel --with ninja --with numpy --with packaging --with torch --extra-index-url https://download.pytorch.org/whl/nightly/cu130 python setup.py bdist_wheel --dist-dir=dist`: pass.
  - Produced `dist/flash_mla-1.0.0+c52ce0a-cp312-cp312-linux_aarch64.whl`.
  - `cuobjdump --list-elf` on the wheel extension reports only `sm_121a`.
  - Root harness `uv run main.py inspect-wheels FlashMLA/dist/*.whl`: pass,
    `flash_mla/cuda.cpython-312-aarch64-linux-gnu.so [sm_121a] ok`.
  - Exact-wheel import smoke from `/tmp` with PyTorch
    `2.13.0.dev20260530+cu130`: pass, device `NVIDIA GB10 (12, 1)`.
  - Exact-wheel dense prefill forward correctness smoke: pass for BF16 GQA
    non-causal, BF16 causal with 128-wide heads, and FP16 GQA causal cases.
  - Exact-wheel dense decode correctness smoke: pass for BF16 GQA non-causal
    and FP16 causal cases through `flash_mla_with_kvcache`.
  - Exact-wheel dense prefill backward correctness smoke: pass against a PyTorch
    autograd reference, including GQA backward with `h_q != h_kv` for causal
    and non-causal cases.
  - Exact-wheel sparse prefill correctness smoke: pass for BF16 Q/KV with
    invalid indices, `topk_length`, `attn_sink`, and grouped query heads.
  - Exact-wheel sparse decode correctness smoke: pass for V32 FP8 sparse cache
    and MODEL1 FP8 sparse cache with an extra KV scope.
  - Sparse-prefill performance smoke now uses CUDA-event timing and enforces a
    small GB10 TFLOPS floor after the benchmark harness was fixed to use a
    writable Triton cache and normalize negative seeds.
  - For dirty local rebuilds with the same `1.0.0+c52ce0a` version, smoke tests
    should extract the exact wheel or clear the uv cache to avoid reusing a
    previous cached install.

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def read(path: str) -> str:
    return (ROOT / path).read_text()


def test_setup_exposes_explicit_sm121a_arch_selection():
    setup_py = read("setup.py")

    assert "FLASH_MLA_CUDA_ARCHS" in setup_py
    assert "compute_121a" in setup_py
    assert "sm_121a" in setup_py
    assert '"121a": ("compute_121a", "sm_121a", (13, 0))' in setup_py


def test_gb10_release_workflow_builds_native_sm121a_wheel():
    workflow = read(".github/workflows/gb10-release.yml")

    assert "gb10-flashmla-v*" in workflow
    assert 'FLASH_MLA_CUDA_ARCHS: "121a"' in workflow
    assert "torch-wheel-url" in workflow
    assert "cuobjdump" in workflow
    assert "gh release upload" in workflow


def test_setup_discovers_cuda_13_cccl_headers():
    setup_py = read("setup.py")

    assert "get_cuda_cccl_include_dirs" in setup_py
    assert 'cuda_home / "include" / "cccl"' in setup_py
    assert '(cuda_home / "targets").glob("*/include/cccl")' in setup_py


def test_sm121a_does_not_enable_sm100_tcgen05_device_guards():
    guarded_files = [
        "csrc/kerutils/include/kerutils/device/common.h",
        "csrc/sm100/prefill/sparse/fwd/head64/phase1.cuh",
        "csrc/sm100/prefill/sparse/fwd/head128/phase1.cuh",
    ]

    for path in guarded_files:
        text = read(path)
        assert "__CUDA_ARCH__ < 1200" in text, path


def test_sm121a_arch_helper_exists():
    assert "is_sm121a" in read("csrc/api/common.h")


def test_sm121a_dense_prefill_forward_has_native_dispatch():
    setup_py = read("setup.py")
    dense_fwd = read("csrc/api/dense_fwd.h")
    api_cpp = read("csrc/api/api.cpp")

    assert "csrc/sm121/prefill/dense/fmha_dense_prefill_sm121.cu" in setup_py
    assert '#include "sm121/prefill/dense/interface.h"' in dense_fwd
    assert "dense_prefill_fwd_interface" in dense_fwd
    assert "FMHACutlassSM121FwdRun" in dense_fwd
    assert 'm.def("dense_prefill_fwd", &dense_prefill_fwd_interface)' in api_cpp


def test_sm121a_dense_decode_has_native_dispatch():
    setup_py = read("setup.py")
    dense_decode = read("csrc/api/dense_decode.h")

    assert "csrc/sm121/decode/dense/dense_decode_sm121.cu" in setup_py
    assert '#include "sm121/decode/dense/interface.h"' in dense_decode
    assert "sm121::dense_attn_decode" in dense_decode


def test_sm121a_sparse_prefill_has_native_dispatch():
    setup_py = read("setup.py")
    sparse_fwd = read("csrc/api/sparse_fwd.h")

    assert "csrc/sm121/prefill/sparse/sparse_prefill_sm121.cu" in setup_py
    assert '#include "sm121/prefill/sparse/interface.h"' in sparse_fwd
    assert "sm121::sparse_attn_prefill" in sparse_fwd


def test_sm121a_sparse_decode_has_native_dispatch():
    setup_py = read("setup.py")
    sparse_decode = read("csrc/api/sparse_decode.h")

    assert "csrc/sm121/decode/sparse/sparse_decode_sm121.cu" in setup_py
    assert '#include "sm121/decode/sparse/interface.h"' in sparse_decode
    assert "sm121::sparse_attn_decode" in sparse_decode


def test_sm121a_dense_prefill_backward_has_native_dispatch():
    dense_fwd = read("csrc/api/dense_fwd.h")
    sm121_interface = read("csrc/sm121/prefill/dense/interface.h")

    assert "FMHACutlassSM121BwdRun" in dense_fwd
    assert "FMHACutlassSM121BwdRun" in sm121_interface


def test_sm121a_dense_prefill_backward_allows_gqa_before_sm100_fallback():
    dense_fwd = read("csrc/api/dense_fwd.h")
    interface_py = read("flash_mla/flash_mla_interface.py")

    assert "SM100 bwd doesn't support GQA" not in interface_py
    assert "q.size(1) == k.size(1)" in dense_fwd
    assert dense_fwd.index("FMHACutlassSM121BwdRun") < dense_fwd.index("SM100 dense prefill backward")

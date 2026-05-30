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

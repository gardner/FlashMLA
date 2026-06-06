import tempfile
from pathlib import Path

from kernelkit import bench


def test_ensure_triton_cache_dir_uses_writable_tmp(monkeypatch) -> None:
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    tempfile.tempdir = None

    bench._ensure_triton_cache_dir()

    cache_dir = Path(tempfile.gettempdir()) / "triton-cache"
    assert Path(bench.os.environ["TRITON_CACHE_DIR"]) == cache_dir
    assert cache_dir.exists()

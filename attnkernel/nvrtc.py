"""Compile attention.cu for NVIDIA GPUs at runtime with NVRTC. Compiling needs no GPU."""
import ctypes
import functools
import glob
import site
from pathlib import Path

from .spec import Spec

SOURCE = Path(__file__).parent / "attention.cu"


def _find(*patterns):
    """First match. Patterns go from the copies that ship with the PyTorch wheels to a system install."""
    roots = [*site.getsitepackages(), site.getusersitepackages()]
    for pattern in patterns:
        for root in [""] if pattern.startswith("/") else [f"{r}/" for r in roots]:
            found = sorted(glob.glob(root + pattern), reverse=True)
            if found:
                return found[0]
    return None


@functools.lru_cache(maxsize=1)
def _nvrtc() -> ctypes.CDLL:
    return ctypes.CDLL(_find("nvidia/cu1*/lib/libnvrtc.so*", "nvidia/cuda_nvrtc/lib/libnvrtc.so.[0-9]*",
                             "/usr/local/cuda/lib64/libnvrtc.so*") or "libnvrtc.so")


@functools.lru_cache(maxsize=1)
def _include_dir() -> str:
    header = _find("nvidia/cu1*/include/cuda_fp16.h", "nvidia/cuda_runtime/include/cuda_fp16.h",
                   "/usr/local/cuda/include/cuda_fp16.h", "triton/backends/nvidia/include/cuda_fp16.h")
    if header is None:
        raise RuntimeError("cuda_fp16.h not found. Install the CUDA toolkit or a CUDA build of PyTorch.")
    return str(Path(header).parent)

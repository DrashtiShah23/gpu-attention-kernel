"""Launch the NVRTC compiled kernel on a GPU through the CUDA driver API.

NOT YET RUN: this project was started on a machine without a GPU. Run tests/test_gpu.py first.
"""
import ctypes
import functools

import torch

from .nvrtc import compile_ptx
from .plan import choose
from .spec import Spec, check_heads, check_layout


@functools.lru_cache(maxsize=1)
def _driver():
    torch.cuda.init()
    torch.zeros(1, device="cuda")  # makes PyTorch's context current on this thread
    return ctypes.CDLL("libcuda.so.1")


def _check(code, what):
    if code != 0:
        raise RuntimeError(f"{what} failed with CUDA error {code}")


@functools.lru_cache(maxsize=None)
def _functions(spec: Spec, device: int):
    cu, module = _driver(), ctypes.c_void_p()
    major, minor = torch.cuda.get_device_capability(device)
    ptx = compile_ptx(spec, f"compute_{major}{minor}").encode()
    _check(cu.cuModuleLoadData(ctypes.byref(module), ptx), "cuModuleLoadData")
    found = {}
    for name in ("fused_attention", "merge_splits"):
        found[name] = ctypes.c_void_p()
        _check(cu.cuModuleGetFunction(ctypes.byref(found[name]), module, name.encode()), "cuModuleGetFunction")
    return found

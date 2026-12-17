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


def _stream(device):
    """Work on PyTorch's current stream runs in order with the operators around it."""
    return ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)


def _launch(fn, grid, threads, args, stream):
    """args: tensors (or None for a null pointer), ints, and floats, in the kernel's parameter order."""
    raw = [ctypes.c_float(a) if isinstance(a, float) else ctypes.c_int(a) if isinstance(a, int)
           else ctypes.c_uint64(0 if a is None else a.data_ptr()) for a in args]
    argv = (ctypes.c_void_p * len(raw))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in raw])
    _check(_driver().cuLaunchKernel(fn, *grid, threads, 1, 1, 0, stream, argv, None), "cuLaunchKernel")

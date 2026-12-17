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


def attention(q, k, v, *, causal=False, q_len=None, k_len=None, pages=None, tq=None, tk=None, splits=None,
              threads=None):
    """Same contract as host.attention, on CUDA tensors. Returns the output only."""
    q, k, v = (t.contiguous() for t in (q, k, v))
    b, h, nq, d = q.shape
    kvh, (nk, page) = check_heads(q, k), check_layout(q, k, k_len, pages)
    out = torch.empty_like(q)
    ql = torch.full((b,), nq, dtype=torch.int32, device=q.device) if q_len is None else q_len.int().to(q.device)
    kl = torch.full((b,), nk, dtype=torch.int32, device=q.device) if k_len is None else k_len.int().to(q.device)
    table = torch.zeros(b, 1, dtype=torch.int32) if pages is None else pages.int().contiguous()
    table = table.to(q.device)
    p = choose(nq, nk, d, tq, tk, splits, threads)
    spec = Spec(q.dtype, d, causal, p.tq, p.tk, page)
    fns, tiles = _functions(spec, q.device.index or 0), -(-nq // p.tq)
    stream = _stream(q.device)
    state = None
    if p.splits > 1:
        state = torch.empty(b * h * tiles * p.splits * p.tq * (d + 2), dtype=torch.float32, device=q.device)
    _launch(fns["fused_attention"], (tiles, p.splits, b * h), p.threads,
            [q, k, v, out, ql, kl, table, table.shape[1], state, h, kvh, nq, nk, d ** -0.5], stream)
    if p.splits > 1:
        _launch(fns["merge_splits"], (tiles, 1, b * h), p.threads, [state, out, p.splits, nq], stream)
    return out

"""Compile attention.cu with g++ through the host emulator and call it on CPU tensors."""
import ctypes
import functools
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import torch

from .plan import choose
from .spec import Spec, check_heads, check_layout

HERE = Path(__file__).parent
CACHE = Path(os.environ.get("ATTNKERNEL_CACHE", Path(tempfile.gettempdir()) / "attnkernel"))


@functools.lru_cache(maxsize=None)
def _library(spec: Spec) -> ctypes.CDLL:
    sources = b"".join((HERE / f).read_bytes() for f in ("attention.cu", "host_cuda.h", "host_entry.cpp"))
    key = hashlib.sha256(sources + repr(spec).encode()).hexdigest()[:16]
    so = CACHE / f"{key}.so"
    if not so.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        subprocess.run(["g++", "-std=c++17", "-O2", "-march=native", "-w", "-shared", "-fPIC", *spec.defines(),
                        str(HERE / "host_entry.cpp"), "-o", str(so)], check=True)
    return ctypes.CDLL(str(so))


def _ptr(t):
    return ctypes.c_void_p(t.data_ptr())


def attention(q, k, v, *, causal=False, q_len=None, k_len=None, pages=None, tq=None, tk=None, splits=None, threads=None,
              fused=True):
    """q: [batch, heads, len, head_dim]. k, v: [batch, kv_heads, len, head_dim].

    With `pages` ([batch, max_pages] page numbers), k and v are pools of [pages, kv_heads, page_size,
    head_dim] instead, and k_len is required.

    Returns (output, (bytes read, bytes written)).
    """
    q, k, v = (t.contiguous() for t in (q, k, v))
    b, h, nq, d = q.shape
    kvh, (nk, page) = check_heads(q, k), check_layout(q, k, k_len, pages)
    p = choose(nq, nk, d, tq, tk, splits, threads)
    lib = _library(Spec(q.dtype, d, causal, p.tq, p.tk, page))
    out = torch.empty_like(q)
    traffic = (ctypes.c_uint64 * 2)()
    scale = ctypes.c_float(d ** -0.5)
    if fused:
        ql = torch.full((b,), nq, dtype=torch.int32) if q_len is None else q_len.int()
        kl = torch.full((b,), nk, dtype=torch.int32) if k_len is None else k_len.int()
        table = torch.zeros(b, 1, dtype=torch.int32) if pages is None else pages.int().contiguous()
        lib.run_fused(_ptr(q), _ptr(k), _ptr(v), _ptr(out), _ptr(ql), _ptr(kl), _ptr(table),
                      table.shape[1], b, h, kvh, nq, nk, scale, p.splits, p.threads, traffic)
    else:
        if causal or page or kvh != h or q_len is not None or k_len is not None:
            raise ValueError("the unfused baseline has no masks, pages, or grouped queries")
        lib.run_unfused(_ptr(q), _ptr(k), _ptr(v), _ptr(out), b, h, nq, nk, scale, p.threads, traffic)
    return out, (traffic[0], traffic[1])

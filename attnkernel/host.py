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

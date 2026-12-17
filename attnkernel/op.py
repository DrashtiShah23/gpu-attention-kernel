"""The kernel as a PyTorch custom operator: attnkernel::attention.

Registering it, rather than calling the launcher directly, gives torch.compile the output shape and
lets one call site run the host emulator for CPU tensors and the CUDA kernel for GPU tensors.
"""
from typing import Optional

import torch
from torch import Tensor

from . import cuda, host


@torch.library.custom_op("attnkernel::attention", mutates_args=(), device_types="cpu")
def attention(q: Tensor, k: Tensor, v: Tensor, k_len: Optional[Tensor] = None, pages: Optional[Tensor] = None,
              causal: bool = False) -> Tensor:
    return host.attention(q, k, v, k_len=k_len, pages=pages, causal=causal)[0]


@attention.register_kernel("cuda")
def _cuda(q, k, v, k_len=None, pages=None, causal=False):
    return cuda.attention(q, k, v, k_len=k_len, pages=pages, causal=causal)


@attention.register_fake
def _fake(q, k, v, k_len=None, pages=None, causal=False):
    return torch.empty_like(q)

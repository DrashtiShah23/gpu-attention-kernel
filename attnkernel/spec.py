"""A kernel specialization: every value that is fixed when a kernel is compiled."""
from dataclasses import dataclass

import torch

DTYPES = {torch.float32: "float", torch.float16: "half_t", torch.bfloat16: "bf16_t"}


def check_heads(q, k) -> int:
    """Validate grouped query shapes and return the number of key and value heads."""
    heads, kv_heads = q.shape[1], k.shape[1]
    if heads % kv_heads:
        raise ValueError(f"{heads} query heads cannot share {kv_heads} key heads evenly")
    return kv_heads


def check_layout(q, k, k_len, pages):
    """Return (longest key length, page size). Page size is 0 for contiguous keys and values."""
    if pages is None:
        return k.shape[2], 0
    if k_len is None:
        raise ValueError("paged attention needs k_len")
    if pages.shape[0] != q.shape[0] or int(k_len.max()) > pages.shape[1] * k.shape[2]:
        raise ValueError("the page table does not cover every key")
    return int(k_len.max()), k.shape[2]

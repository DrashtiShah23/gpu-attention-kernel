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


@dataclass(frozen=True)
class Spec:
    dtype: torch.dtype
    head_dim: int
    causal: bool = False
    tq: int = 32  # queries per block
    tk: int = 16  # keys per shared memory tile
    page: int = 0  # token positions per cache page, 0 for contiguous keys and values

    def defines(self) -> list[str]:
        return [f"-DELEM={DTYPES[self.dtype]}", f"-DHD={self.head_dim}", f"-DTQ={self.tq}",
                f"-DTK={self.tk}", f"-DCAUSAL={int(self.causal)}", f"-DWARP_ROWS={int(self.warp_rows)}",
                f"-DPAGE={self.page}"]

    @property
    def warp_rows(self) -> bool:
        """Reduce each score row with a whole warp when there are too few rows to keep a block busy."""
        return self.tq < 32

    def shared_bytes(self) -> int:
        """Shared memory the fused kernel needs per block. GPUs allow 48 KB without extra setup."""
        floats = 2 * self.tq * self.head_dim + self.tk * self.head_dim + self.tq * self.tk + 3 * self.tq
        return 4 * floats + (8 * self.tk if self.page else 0)

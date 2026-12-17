"""Latency against PyTorch's FlashAttention backend on an NVIDIA GPU. Writes a Markdown table."""
import argparse
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from attnkernel import cuda, triton_kernel


def flash(q, k, v, causal):
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


def ms(fn, reps=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps * 1e3


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_gpu.md")
    a = ap.parse_args()
    lines = [f"{torch.cuda.get_device_name()}, PyTorch {torch.__version__}, FP16, batch 4, 8 heads, milliseconds", "",
             "| Phase | Keys | Head dim | FlashAttention | CUDA | CUDA, one split | Triton |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for nq, nk, d in [(n, n, d) for n in (256, 1024, 4096) for d in (64, 128)] + [(1, n, 64) for n in (512, 2048, 8192)]:
        causal = nq > 1
        q = torch.randn(4, 8, nq, d, device="cuda", dtype=torch.float16)
        k, v = (torch.randn(4, 8, nk, d, device="cuda", dtype=torch.float16) for _ in range(2))
        row = [ms(lambda: flash(q, k, v, causal)), ms(lambda: cuda.attention(q, k, v, causal=causal)),
               ms(lambda: cuda.attention(q, k, v, causal=causal, splits=1)), ms(lambda: triton_kernel.attention(q, k, v, causal=causal))]
        lines.append(f"| {'prefill' if causal else 'decode'} | {nk} | {d} | " + " | ".join(f"{x:.3f}" for x in row) + " |")
        print(lines[-1])
    open(a.out, "w").write("\n".join(lines) + "\n")

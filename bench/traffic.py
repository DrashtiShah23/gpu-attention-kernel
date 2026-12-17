"""Global memory traffic of the fused kernel against the unfused three kernel baseline.

The counts come from instrumented loads and stores while the real kernel source runs in the host
emulator. They describe the algorithm, not a GPU: no latency or cache behavior is implied.
"""
import torch

from attnkernel import host
from attnkernel.spec import Spec

MB = 1 << 20


def measure(n, d, tq, tk, causal=False, fused=True):
    g = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(1, 1, n, d, generator=g).half() for _ in range(3))
    _, t = host.attention(q, k, v, causal=causal, tq=tq, tk=tk, fused=fused)
    return sum(t) / MB


if __name__ == "__main__":
    print("FP16, one head, head dim 64, 64 x 16 tiles")
    print(f"{'seq len':>8} {'unfused MB':>11} {'fused MB':>9} {'saved':>6} {'fused causal MB':>16}")
    for n in (256, 512, 1024, 2048):
        a, b = measure(n, 64, 64, 16, fused=False), measure(n, 64, 64, 16)
        print(f"{n:>8} {a:>11.2f} {b:>9.2f} {1 - b / a:>6.0%} {measure(n, 64, 64, 16, causal=True):>16.2f}")
    print("\nQuery tile sweep, sequence length 1024, head dim 64")
    print(f"{'TQ':>4} {'TK':>4} {'shared KB':>10} {'fused MB':>9}")
    for tq in (8, 16, 32, 64):
        for tk in (16, 32):
            kb = Spec(torch.float16, 64, False, tq, tk).shared_bytes() / 1024
            print(f"{tq:>4} {tk:>4} {kb:>10.1f} {measure(1024, 64, tq, tk):>9.2f}")

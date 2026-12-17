"""Where each version of the algorithm sits under a GPU's roofline.

Arithmetic intensity is floating point work divided by global memory traffic. Traffic is counted while
the kernel runs in the host emulator. The peak numbers are arguments, so use your own GPU's data sheet;
the defaults are round numbers for illustration. The result is an upper bound, not a measurement.
"""
import argparse

from traffic import MB, measure


def flops(n, d):
    """Q K^T and P V, each n x n x d multiply and add pairs, plus about 8 operations per softmax entry."""
    return 4 * n * n * d + 8 * n * n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--peak-tflops", type=float, default=50.0)
    ap.add_argument("--bandwidth-tbs", type=float, default=3.0)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--head-dim", type=int, default=64)
    a = ap.parse_args()
    balance = a.peak_tflops / a.bandwidth_tbs
    work = flops(a.seq_len, a.head_dim)
    print(f"machine balance {balance:.1f} FLOP/byte")
    print(f"{'':<16}{'FLOP/byte':>10}{'bound TFLOP/s':>15}  limited by")
    rows = [("unfused", dict(tq=64, tk=16, fused=False))] + [(f"fused TQ={t}", dict(tq=t, tk=16)) for t in (8, 16, 32, 64)]
    for name, kw in rows:
        x = work / (measure(a.seq_len, a.head_dim, **kw) * MB)
        print(f"{name:<16}{x:>10.1f}{min(a.peak_tflops, x * a.bandwidth_tbs):>15.1f}  {'memory' if x < balance else 'compute'}")

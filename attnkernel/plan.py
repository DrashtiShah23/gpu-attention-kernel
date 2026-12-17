"""Choose tile sizes, block size, and split count from the shapes of a call.

Prefill and decode want opposite things. With many queries, large query tiles share each pass over the
keys. With one query there is nothing to share, so the work is divided over the keys instead. The
thresholds come from shared memory limits and the traffic sweep in bench/traffic.py. They are starting
points: bench/gpu_tune.py searches around them on a real GPU.
"""
from dataclasses import dataclass, replace

KEYS_PER_SPLIT = 512
MAX_SPLITS = 16


@dataclass(frozen=True)
class Launch:
    tq: int        # queries per block
    tk: int        # keys per tile
    splits: int    # blocks that share the keys of one query tile
    threads: int   # threads per block


def _pow2(n: int) -> int:
    return 1 << max(0, n - 1).bit_length()


def plan(nq: int, nk: int, head_dim: int) -> Launch:
    if nq <= 4:
        splits = min(MAX_SPLITS, max(1, -(-nk // KEYS_PER_SPLIT)))
        return Launch(tq=_pow2(nq), tk=64, splits=splits, threads=128)
    largest = 64 if head_dim <= 64 else 32  # keeps a block under 48 KB of shared memory
    return Launch(tq=min(largest, _pow2(nq)), tk=16, splits=1, threads=128)


def choose(nq, nk, head_dim, tq=None, tk=None, splits=None, threads=None) -> Launch:
    """The planned launch, with any value the caller set explicitly."""
    given = {k: v for k, v in dict(tq=tq, tk=tk, splits=splits, threads=threads).items() if v is not None}
    return replace(plan(nq, nk, head_dim), **given)

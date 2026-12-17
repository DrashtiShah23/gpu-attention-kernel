"""Search launch settings on a GPU and compare the best with the planner's choice. Not run yet."""
import itertools

import torch

from attnkernel import cuda
from attnkernel.plan import plan
from attnkernel.spec import Spec
from gpu_latency import ms

if __name__ == "__main__":
    print(torch.cuda.get_device_name())
    for nq, nk, d in ((1, 512, 64), (1, 4096, 64), (1, 4096, 128), (512, 512, 64), (2048, 2048, 64), (2048, 2048, 128)):
        q = torch.randn(4, 8, nq, d, device="cuda", dtype=torch.float16)
        k, v = (torch.randn(4, 8, nk, d, device="cuda", dtype=torch.float16) for _ in range(2))
        tqs, splits = ([1], [1, 2, 4, 8, 16]) if nq == 1 else ([16, 32, 64], [1])
        results = {}
        for tq, tk, s, threads in itertools.product(tqs, [16, 32, 64], splits, [64, 128, 256]):
            if Spec(q.dtype, d, tq=tq, tk=tk).shared_bytes() <= 48 * 1024:
                kw = dict(tq=tq, tk=tk, splits=s, threads=threads)
                results[tuple(kw.items())] = ms(lambda: cuda.attention(q, k, v, **kw), reps=20)
        best = min(results, key=results.get)
        print(f"nq={nq} nk={nk} d={d}: planned {ms(lambda: cuda.attention(q, k, v)):.3f} ms {plan(nq, nk, d)}")
        print(f"{'':>8}best {results[best]:.3f} ms {dict(best)}")

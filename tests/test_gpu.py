"""Hardware tests. Skipped without a GPU."""
import itertools

import pytest
import torch

from test_host import SHAPES, TOL, inputs, paged, reference

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs an NVIDIA GPU")


@pytest.mark.parametrize("splits", [1, 4])
@pytest.mark.parametrize("dtype", list(TOL))
def test_paged_decode(dtype, splits):
    from attnkernel import cuda

    q, _, _ = inputs(3, 4, 1, 1, 64, dtype)
    _, k, v = inputs(3, 2, 1, 300, 64, dtype, seed=5)
    kl = torch.tensor([300, 2, 129])
    pk, pv, table = paged(k, v, kl, 16)
    out = cuda.attention(q.cuda(), pk.cuda(), pv.cuda(), k_len=kl, pages=table, splits=splits).cpu()
    assert (out.double() - reference(q, k, v, k_len=kl)).abs().max() <= TOL[dtype]


@pytest.mark.parametrize("backend", ["cuda", "triton_kernel"])
@pytest.mark.parametrize("shape,d,dtype,causal", itertools.product(SHAPES, [32, 64, 128], list(TOL), [False, True]))
def test_matches_pytorch(backend, shape, d, dtype, causal):
    mod = __import__(f"attnkernel.{backend}", fromlist=["attention"])
    b, h, nq, nk = shape
    q, k, v = inputs(b, h, nq, nk, d, dtype)
    k, v = k[:, : max(1, h // 2)], v[:, : max(1, h // 2)]  # grouped queries where the head count allows
    if h % k.shape[1]:
        k, v = k[:, :1], v[:, :1]
    out = mod.attention(q.cuda(), k.cuda(), v.cuda(), causal=causal).cpu()
    # The Triton version also rounds each probability to the input dtype, so it gets more room.
    slack = 4 if backend == "triton_kernel" else 1
    assert (out.double() - reference(q, k, v, causal)).abs().max() <= slack * TOL[dtype]

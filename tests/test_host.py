"""Run attention.cu through the host emulator and compare it with PyTorch."""
import itertools

import pytest
import torch
import torch.nn.functional as F

from attnkernel import host

# Absolute tolerance on outputs of order 1. FP16 and BF16 results are rounded once, on the final store.
TOL = {torch.float32: 2e-6, torch.float16: 2e-3, torch.bfloat16: 1.6e-2}


def inputs(b, h, nq, nk, d, dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(b, h, n, d, generator=g).to(dtype) for n in (nq, nk, nk))


def reference(q, k, v, causal=False, q_len=None, k_len=None):
    b, h, nq, _ = q.shape
    nk = k.shape[2]
    k, v = (t.repeat_interleave(h // t.shape[1], 1) for t in (k, v))
    mask = torch.ones(b, 1, nq, nk, dtype=torch.bool)
    if causal:
        mask &= torch.ones(nq, nk, dtype=torch.bool).tril()
    if k_len is not None:
        mask &= (torch.arange(nk)[None] < k_len[:, None])[:, None, None]
    out = F.scaled_dot_product_attention(q.double(), k.double(), v.double(), attn_mask=mask)
    if q_len is not None:
        out = out * (torch.arange(nq)[None] < q_len[:, None])[:, None, :, None]
    return out


SHAPES = [(1, 1, 1, 1), (2, 3, 31, 33), (1, 4, 64, 64), (2, 2, 100, 57), (1, 2, 129, 200)]
CASES = list(itertools.product(SHAPES, [32, 64, 128], [torch.float32, torch.float16, torch.bfloat16], [False, True]))


@pytest.mark.parametrize("shape,d,dtype,causal", CASES)
def test_matches_pytorch(shape, d, dtype, causal):
    b, h, nq, nk = shape
    q, k, v = inputs(b, h, nq, nk, d, dtype)
    out, _ = host.attention(q, k, v, causal=causal)
    assert (out.double() - reference(q, k, v, causal)).abs().max() <= TOL[dtype]


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", list(TOL))
def test_variable_lengths(dtype, causal):
    q, k, v = inputs(4, 2, 70, 90, 64, dtype, seed=1)
    ql, kl = torch.tensor([70, 1, 33, 64]), torch.tensor([90, 5, 64, 31])
    out, _ = host.attention(q, k, v, causal=causal, q_len=ql, k_len=kl)
    assert (out.double() - reference(q, k, v, causal, ql, kl)).abs().max() <= TOL[dtype]


@pytest.mark.parametrize("kv_heads", [1, 2, 4])
def test_grouped_queries(kv_heads):
    q, _, _ = inputs(2, 8, 40, 1, 64, torch.float32)
    _, k, v = inputs(2, kv_heads, 1, 50, 64, torch.float32, seed=2)
    out, _ = host.attention(q, k, v, causal=True)
    assert (out.double() - reference(q, k, v, True)).abs().max() <= 2e-6


def paged(k, v, k_len, page, seed=0):
    """Scatter contiguous keys and values over randomly numbered pages of a shared pool."""
    b, h, n, d = k.shape
    per = -(-n // page)
    order = torch.randperm(b * per + 3, generator=torch.Generator().manual_seed(seed))[: b * per].view(b, per)
    pools = []
    for t in (k, v):
        pool = torch.full((b * per + 3, h, page, d), float("nan"), dtype=t.dtype)
        for i in range(b):
            for p in range(per):
                chunk = t[i, :, p * page : min((p + 1) * page, int(k_len[i]))]
                pool[order[i, p], :, : chunk.shape[1]] = chunk
        pools.append(pool)
    return (*pools, order.int())


@pytest.mark.parametrize("page", [4, 16, 64])
@pytest.mark.parametrize("dtype", list(TOL))
def test_paged_cache_layout(dtype, page):
    """Unused slots hold NaN, so reading a wrong slot cannot go unnoticed."""
    q, _, _ = inputs(3, 4, 20, 1, 64, dtype)
    _, k, v = inputs(3, 2, 1, 75, 64, dtype, seed=4)
    kl = torch.tensor([75, 9, 64])
    pk, pv, table = paged(k, v, kl, page)
    out, _ = host.attention(q, pk, pv, k_len=kl, pages=table)
    assert (out.double() - reference(q, k, v, k_len=kl)).abs().max() <= TOL[dtype]


def test_paged_layout_checks_its_inputs():
    q, k, v = inputs(1, 1, 2, 8, 32, torch.float32)
    table = torch.zeros(1, 1, dtype=torch.int32)
    with pytest.raises(ValueError):
        host.attention(q, k, v, pages=table)
    with pytest.raises(ValueError):
        host.attention(q, k, v, pages=table, k_len=torch.tensor([9]))


@pytest.mark.parametrize("splits", [2, 3, 8])
@pytest.mark.parametrize("dtype", list(TOL))
def test_split_k_decode(dtype, splits):
    """One query per request over a paged cache, including a cache shorter than the number of splits."""
    q, _, _ = inputs(3, 4, 1, 1, 64, dtype)
    _, k, v = inputs(3, 2, 1, 300, 64, dtype, seed=5)
    kl = torch.tensor([300, 2, 129])
    pk, pv, table = paged(k, v, kl, 16)
    out, _ = host.attention(q, pk, pv, k_len=kl, pages=table, tq=1, tk=64, splits=splits, threads=128)
    assert (out.double() - reference(q, k, v, k_len=kl)).abs().max() <= TOL[dtype]


def test_split_k_with_many_queries():
    q, k, v = inputs(2, 2, 70, 90, 32, torch.float32)
    ql = torch.tensor([70, 11])
    out, _ = host.attention(q, k, v, causal=True, q_len=ql, splits=3)
    assert (out.double() - reference(q, k, v, True, ql)).abs().max() <= 2e-6


def test_uneven_head_groups_are_rejected():
    q, k, v = inputs(1, 6, 4, 4, 32, torch.float32)
    with pytest.raises(ValueError):
        host.attention(q, k[:, :4], v[:, :4])


@pytest.mark.parametrize("tq,tk,threads", [(16, 64, 32), (64, 16, 128), (8, 8, 64), (1, 64, 128), (4, 128, 64), (32, 8, 7)])
def test_tile_and_block_sizes_do_not_change_the_result(tq, tk, threads):
    q, k, v = inputs(1, 2, 77, 91, 64, torch.float32)
    out, _ = host.attention(q, k, v, causal=True, tq=tq, tk=tk, threads=threads)
    assert (out.double() - reference(q, k, v, True)).abs().max() <= 2e-6


def test_large_scores_do_not_overflow():
    q, k, v = inputs(1, 1, 40, 40, 32, torch.float32)
    out, _ = host.attention(q * 60, k * 60, v)
    assert torch.isfinite(out).all()
    assert (out.double() - reference(q * 60, k * 60, v)).abs().max() <= 1e-4


def test_unfused_baseline_is_correct_and_moves_more_memory():
    q, k, v = inputs(1, 2, 128, 128, 64, torch.float32)
    slow, t_slow = host.attention(q, k, v, fused=False)
    fast, t_fast = host.attention(q, k, v)
    assert (slow - fast).abs().max() <= 2e-6
    assert sum(t_fast) < sum(t_slow)

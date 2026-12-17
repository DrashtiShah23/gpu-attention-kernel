import torch

from attnkernel.op import attention
from test_host import inputs, paged, reference


def test_compiles_without_graph_breaks():
    q, k, v = inputs(1, 2, 20, 20, 32, torch.float32)
    f = torch.compile(lambda q, k, v: attention(q, k, v, causal=True) * 2, backend="aot_eager", fullgraph=True)
    assert (f(q, k, v) / 2 - reference(q, k, v, True)).abs().max() <= 2e-6


def test_paged_decode_through_the_operator():
    q, _, _ = inputs(2, 4, 1, 1, 64, torch.float16)
    _, k, v = inputs(2, 4, 1, 600, 64, torch.float16, seed=3)
    kl = torch.tensor([600, 77])
    pk, pv, table = paged(k, v, kl, 16)
    out = attention(q, pk, pv, kl, table)
    assert (out.double() - reference(q, k, v, k_len=kl)).abs().max() <= 2e-3

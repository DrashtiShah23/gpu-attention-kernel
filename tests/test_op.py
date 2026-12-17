import torch

from attnkernel.op import attention
from test_host import inputs, paged, reference


def test_compiles_without_graph_breaks():
    q, k, v = inputs(1, 2, 20, 20, 32, torch.float32)
    f = torch.compile(lambda q, k, v: attention(q, k, v, causal=True) * 2, backend="aot_eager", fullgraph=True)
    assert (f(q, k, v) / 2 - reference(q, k, v, True)).abs().max() <= 2e-6

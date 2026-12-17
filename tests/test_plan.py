import pytest
import torch

from attnkernel import cuda
from attnkernel.nvrtc import compile_ptx
from attnkernel.plan import choose, plan
from attnkernel.spec import Spec


@pytest.mark.parametrize("head_dim", [32, 64, 96, 128])
@pytest.mark.parametrize("nq", [1, 2, 5, 33, 4096])
@pytest.mark.parametrize("page", [0, 16])
def test_every_plan_fits_in_shared_memory(nq, head_dim, page):
    p = plan(nq, 4096, head_dim)
    assert Spec(torch.float16, head_dim, tq=p.tq, tk=p.tk, page=page).shared_bytes() <= 48 * 1024


def test_decode_splits_the_keys_and_prefill_does_not():
    assert plan(1, 300, 64).splits == 1
    assert plan(1, 4096, 64).splits == 8
    assert plan(1, 100_000, 64).splits == 16
    assert plan(4096, 4096, 64).splits == 1


def test_explicit_values_win():
    p = choose(1, 4096, 64, splits=2)
    assert (p.tq, p.tk, p.splits) == (1, 64, 2)

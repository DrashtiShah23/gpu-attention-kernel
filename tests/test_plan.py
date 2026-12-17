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


SIZES = {".u64": 8, ".u32": 4, ".f32": 4}


@pytest.mark.parametrize("nq", [1, 100])
def test_launch_arguments_match_the_compiled_kernels(nq, monkeypatch):
    """Record a launch without a GPU and compare every argument with the PTX signature."""
    calls, specs = [], []
    monkeypatch.setattr(cuda, "_functions", lambda spec, device: specs.append(spec) or {n: n for n in ("fused_attention", "merge_splits")})
    monkeypatch.setattr(cuda, "_stream", lambda device: None)
    monkeypatch.setattr(cuda, "_launch", lambda fn, grid, threads, args, stream: calls.append((fn, grid, args)))
    x = torch.zeros(2, 4, nq, 64)
    kv = torch.zeros(2, 2, 2048, 64)
    cuda.attention(x, kv, kv)
    assert [c[0] for c in calls] == (["fused_attention", "merge_splits"] if nq == 1 else ["fused_attention"])
    ptx = compile_ptx(specs[0])
    for name, grid, args in calls:
        header = ptx.split(f".entry {name}(")[1].split(")")[0]
        want = [line.split()[1] for line in header.strip().splitlines()]
        got = [".f32" if isinstance(a, float) else ".u32" if isinstance(a, int) else ".u64" for a in args]
        assert got == want
        assert all(g > 0 for g in grid)

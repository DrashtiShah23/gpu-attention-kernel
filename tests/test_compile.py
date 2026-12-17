"""Every specialization must compile for a GPU target. No GPU needed."""
import itertools

import pytest
import torch

from attnkernel.nvrtc import compile_ptx
from attnkernel.plan import plan
from attnkernel.spec import Spec

DTYPES = [torch.float32, torch.float16, torch.bfloat16]
CASES = list(itertools.product(DTYPES, [32, 64, 128], [False, True]))


@pytest.mark.parametrize("dtype,d,causal", CASES)
def test_cuda_compiles(dtype, d, causal):
    launch = plan(1024, 1024, d)
    spec = Spec(dtype, d, causal, launch.tq, launch.tk)
    assert spec.shared_bytes() <= 48 * 1024
    ptx = compile_ptx(spec)
    for kernel in ("fused_attention", "merge_splits", "unfused_scores", "unfused_softmax", "unfused_output"):
        assert f".entry {kernel}" in ptx


@pytest.mark.parametrize("tq", [1, 16, 32])
@pytest.mark.parametrize("page", [0, 16])
def test_cuda_layouts_compile(tq, page):
    assert "fused_attention" in compile_ptx(Spec(torch.bfloat16, 64, True, tq=tq, page=page))


@pytest.mark.parametrize("dtype,d,causal", CASES)
def test_triton_compiles(dtype, d, causal):
    asm = pytest.importorskip("attnkernel.triton_kernel").compile_offline(dtype, d, causal)
    assert "fused_attention" in asm["ptx"] and len(asm["cubin"]) > 0
    uses_tensor_cores = "wgmma" in asm["ptx"] or "mma.sync" in asm["ptx"]
    assert uses_tensor_cores == (dtype != torch.float32)

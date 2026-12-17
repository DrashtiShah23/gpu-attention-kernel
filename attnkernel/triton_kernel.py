"""The same fused attention algorithm written in Triton."""
import functools

import torch
import triton
import triton.language as tl

from .plan import choose
from .spec import check_heads

NAMES = {torch.float32: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}


@triton.jit
def fused_attention(Q, K, V, OUT, q_len, k_len, heads, kv_heads, max_q, max_k, scale,
                    HD: tl.constexpr, TQ: tl.constexpr, TK: tl.constexpr, CAUSAL: tl.constexpr):
    q0 = tl.program_id(0) * TQ
    bh = tl.program_id(1)
    batch = bh // heads
    kv = batch * kv_heads + (bh % heads) // (heads // kv_heads)
    nq = tl.load(q_len + batch)
    nk = tl.load(k_len + batch)

    rows = q0 + tl.arange(0, TQ)
    cols = tl.arange(0, TK)
    dims = tl.arange(0, HD)
    base_q = (bh * max_q + rows)[:, None] * HD + dims[None, :]
    q = tl.load(Q + base_q, mask=(rows < nq)[:, None], other=0.0)

    m = tl.full([TQ], float("-inf"), tl.float32)
    l = tl.zeros([TQ], tl.float32)
    acc = tl.zeros([TQ, HD], tl.float32)

    end = nk
    if CAUSAL:
        end = tl.minimum(nk, q0 + TQ)
    for k0 in tl.range(0, end, TK):
        ks = k0 + cols
        offs = (kv * max_k + ks)[:, None] * HD + dims[None, :]
        k = tl.load(K + offs, mask=(ks < nk)[:, None], other=0.0)
        # FP16 and BF16 products run on tensor cores and accumulate in FP32. For FP32 inputs Triton would
        # also use tensor cores, but by rounding to TF32 first; "ieee" keeps full precision instead.
        s = tl.dot(q, tl.trans(k), out_dtype=tl.float32, input_precision="ieee") * scale
        visible = (ks < nk)[None, :]
        if CAUSAL:
            visible = visible & (ks[None, :] <= rows[:, None])
        s = tl.where(visible, s, float("-inf"))

        new_m = tl.maximum(m, tl.max(s, 1))
        safe_m = tl.where(new_m == float("-inf"), 0.0, new_m)
        a = tl.exp(m - safe_m)
        p = tl.exp(s - safe_m[:, None])
        l = a * l + tl.sum(p, 1)
        v = tl.load(V + offs, mask=(ks < nk)[:, None], other=0.0)
        acc = acc * a[:, None] + tl.dot(p.to(V.dtype.element_ty), v, out_dtype=tl.float32, input_precision="ieee")
        m = new_m

    out = tl.where(((rows < nq) & (l > 0))[:, None], acc / tl.where(l > 0, l, 1.0)[:, None], 0.0)
    tl.store(OUT + base_q, out.to(OUT.dtype.element_ty), mask=(rows < max_q)[:, None])


@functools.lru_cache(maxsize=None)
def compile_offline(dtype, head_dim, causal, tq=64, tk=16, arch=90):
    """Compile to PTX and a cubin for a given GPU architecture. Needs no GPU."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler.compiler import ASTSource, compile as triton_compile

    ptr = "*" + NAMES[dtype]
    signature = {"Q": ptr, "K": ptr, "V": ptr, "OUT": ptr, "q_len": "*i32", "k_len": "*i32", "heads": "i32", "kv_heads": "i32",
                 "max_q": "i32", "max_k": "i32", "scale": "fp32", "HD": "constexpr", "TQ": "constexpr",
                 "TK": "constexpr", "CAUSAL": "constexpr"}
    src = ASTSource(fn=fused_attention, signature=signature,
                    constexprs={"HD": head_dim, "TQ": tq, "TK": tk, "CAUSAL": causal})
    return triton_compile(src, target=GPUTarget("cuda", arch, 32)).asm


def attention(q, k, v, *, causal=False, q_len=None, k_len=None, tq=None, tk=None):
    """Run on CUDA tensors. NOT YET RUN on hardware; see tests/test_gpu.py."""
    q, k, v = (t.contiguous() for t in (q, k, v))
    b, h, nq, d = q.shape
    kvh, nk = check_heads(q, k), k.shape[2]
    out = torch.empty_like(q)
    ql = torch.full((b,), nq, dtype=torch.int32, device=q.device) if q_len is None else q_len.int().to(q.device)
    kl = torch.full((b,), nk, dtype=torch.int32, device=q.device) if k_len is None else k_len.int().to(q.device)
    p = choose(nq, nk, d, tq, tk)
    grid = (-(-nq // p.tq), b * h)
    fused_attention[grid](q, k, v, out, ql, kl, h, kvh, nq, nk, d ** -0.5, HD=d, TQ=p.tq, TK=p.tk, CAUSAL=causal)
    return out

# GPU Attention Kernel for LLM Inference

Fused multi-head attention in CUDA C++ and Triton, covering both halves of LLM inference:

- **Prefill:** large query tiles and online softmax, so the full score matrix is never written to GPU memory. This is the idea behind FlashAttention.
- **Decode:** a single query over a paged KV cache, with the keys split over many blocks.

```python
from attnkernel.op import attention

y = attention(q, k, v, causal=True)            # q: [batch, heads, len, dim], k and v may have fewer heads
y = attention(q1, k_pool, v_pool, k_len, pages)  # one query per request, read straight from cache pages
```

It is a PyTorch custom operator, so it works under `torch.compile`. CUDA tensors run the kernel on the GPU. CPU tensors run the same kernel source in an emulator. [llm-inference-serving-engine](https://github.com/DrashtiShah23/llm-inference-serving-engine) uses it to decode without copying its cache.

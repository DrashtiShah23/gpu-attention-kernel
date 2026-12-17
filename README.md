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

## What is tested

| What | State |
| --- | --- |
| CUDA kernel against PyTorch: shapes, masks, grouped queries, pages, split keys, FP32, FP16, BF16 | Tested on CPU in the emulator |
| CUDA and Triton versions compile for `sm_90`; FP16 and BF16 Triton code uses tensor cores | Tested |
| Launch arguments match the compiled PTX signature | Tested |
| Correctness and latency on a GPU | **Not run yet.** `notebooks/gpu_validation.ipynb` does it in Colab |

## Run it

```
pip install -e ".[triton,test]"     # plus g++ 13 or newer for the emulator
python -m pytest
python bench/traffic.py
python bench/roofline.py
```

## How the kernel works

`attnkernel/attention.cu`. One block handles `TQ` queries of one head. For each tile of `TK` keys:

1. Load the key tile into shared memory and compute a `TQ x TK` score tile there.
2. Per query, update the running maximum `m` and running sum `l`, and turn scores into `exp(s - m)`.
3. Reuse the key buffer for the value tile, rescale the running output by `exp(m_old - m_new)`, and add the new terms.

At the end the output is divided by `l`. Rescaling by the change in the maximum keeps every exponent at or below zero, so nothing overflows.

- **Causal mask:** key tiles past the last query of a block are skipped, not just masked.
- **Short tiles:** with few queries, one thread per row would leave most threads idle. Each row is spread over a warp instead and reduced with shuffles.
- **Split keys:** decoding has one query, so one block per head would leave a GPU nearly empty. The keys are divided over several blocks. Each writes its unnormalized state `(m, l, o)`, and a second kernel merges them with the same rescaling rule.
- **Paged keys and values:** a page table maps each row to a cache page. Row addresses are resolved once per tile into shared memory.
- **Specialization:** dtype, head dimension, tile sizes, page size, and masking are compile time constants. NVRTC compiles each combination once.
- **Precision:** FP16 and BF16 inputs accumulate in FP32. FP32 inputs stay in full precision in Triton, because its default would round them to TF32.

`attnkernel/plan.py` picks tile sizes, block size, and the number of splits from the shapes, within 48 KB of shared memory per block. The thresholds are starting points. `bench/gpu_tune.py` searches around them on a real GPU.

## The emulator

`attnkernel/host_cuda.h` runs a CUDA kernel on a CPU. Each thread of a block is a fiber that stops at barriers: the whole block for `__syncthreads()`, one warp for a shuffle. If threads wait for something that cannot happen, the run aborts with a message. Global loads and stores are counted. It checks results, indexing, and barriers. It says nothing about speed.

## Results

Global memory traffic counted in the emulator, FP16, one head, head dimension 64, `64 x 16` tiles. The unfused baseline runs scores, softmax, and output as three kernels with the same tiles.

| Sequence length | Unfused | Fused | Saved |
| --- | --- | --- | --- |
| 256 | 0.94 MB | 0.31 MB | 67% |
| 512 | 3.62 MB | 1.12 MB | 69% |
| 1024 | 14.25 MB | 4.25 MB | 70% |
| 2048 | 56.50 MB | 16.50 MB | 71% |

Query tile size matters most, because each block rereads all keys and values: 32.25 MB at `TQ = 8` against 4.25 MB at `TQ = 64`. The roofline view says the same: 62 FLOP per byte at `TQ = 64`, 8 at `TQ = 8`.

Splitting 4096 keys over 8 blocks adds 1% more traffic for the extra states.

Largest error against PyTorch in FP64 over 90 shape, dtype, and mask cases: 1.2e-6 (FP32), 9.7e-4 (FP16), 7.8e-3 (BF16).

## Next

1. Run the notebook on a GPU, then tune the planner from its results.
2. Profile with Nsight Compute.
3. Add a query offset to the causal mask, so prompt chunks can use cache pages too.

// Fused multi-head attention with online softmax.
//
// One block handles one tile of TQ queries for one (batch, head). It streams the keys and values in
// tiles of TK rows, keeps the current tiles in shared memory, and folds each key tile into a running
// softmax. The TQ x TK score tile is the only part of the score matrix that ever exists, and it never
// leaves shared memory.
//
// Online softmax, per query row, with running maximum m, running sum l, running output o:
//     m' = max(m, max_j s_j)
//     a  = exp(m - m')
//     l' = a * l + sum_j exp(s_j - m')
//     o' = a * o + sum_j exp(s_j - m') * v_j
// and the final answer is o / l.
//
// Compile time parameters: ELEM (float, half, bfloat16), HD (head dim), TQ, TK (tile sizes), CAUSAL,
// WARP_ROWS (how a row of scores is reduced, see reduce_rows), PAGE (0 for contiguous keys and values,
// otherwise the number of token positions in a cache page).
// The same file is compiled by NVRTC for GPUs and by g++ through host_cuda.h for testing.
#ifndef ELEM
#define ELEM float
#endif

#ifndef HOST_EMULATION
#include <cuda_fp16.h>
#include <cuda_bf16.h>
typedef __half half_t;
typedef __nv_bfloat16 bf16_t;
#define COUNT_READ(n)
#define COUNT_WRITE(n)
#endif

#define NEG_INF (-3.402823466e+38f)

static __device__ __forceinline__ float ld(const ELEM* p) { COUNT_READ(sizeof(ELEM)); return (float)(*p); }
static __device__ __forceinline__ void st(ELEM* p, float v) { COUNT_WRITE(sizeof(ELEM)); *p = (ELEM)v; }
static __device__ __forceinline__ float ld_f32(const float* p) { COUNT_READ(4); return *p; }
static __device__ __forceinline__ void st_f32(float* p, float v) { COUNT_WRITE(4); *p = v; }

// Tree reductions over the 32 threads of a warp, in five shuffles. Only lane 0 holds the full result.
static __device__ __forceinline__ float warp_max(float v) {
  for (int d = 16; d; d /= 2) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, d));
  return v;
}
static __device__ __forceinline__ float warp_sum(float v) {
  for (int d = 16; d; d /= 2) v += __shfl_down_sync(0xffffffffu, v, d);
  return v;
}

// Folds a tile of scores into the running maximum and sum of each row, and replaces the scores with
// exp(s - m). With many rows, one thread per row keeps the block busy. With few rows most threads would
// idle, so each row is spread over a warp instead.
static __device__ __forceinline__ void reduce_rows(float* sp, float* sm, float* sl, float* sa) {
#if WARP_ROWS
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
  for (int r = warp; r < TQ; r += warps) {
    float m = lane == 0 ? sm[r] : NEG_INF;
    for (int c = lane; c < TK; c += 32) m = fmaxf(m, sp[r * TK + c]);
    m = warp_max(m);
    m = __shfl_sync(0xffffffffu, m, 0);  // every lane needs the row maximum
    if (lane == 0) {
      sa[r] = sm[r] == NEG_INF ? 0.f : expf(sm[r] - m);
      sm[r] = m;
    }
    float l = 0.f;
    for (int c = lane; c < TK; c += 32) {
      const float s = sp[r * TK + c];
      const float p = s == NEG_INF ? 0.f : expf(s - m);
      sp[r * TK + c] = p;
      l += p;
    }
    l = warp_sum(l);
    if (lane == 0) sl[r] = sa[r] * sl[r] + l;
  }
#else
  for (int r = threadIdx.x; r < TQ; r += blockDim.x) {
    float m = sm[r];
    for (int c = 0; c < TK; ++c) m = fmaxf(m, sp[r * TK + c]);
    const float a = sm[r] == NEG_INF ? 0.f : expf(sm[r] - m);
    float l = a * sl[r];
    for (int c = 0; c < TK; ++c) {
      const float s = sp[r * TK + c];
      const float p = s == NEG_INF ? 0.f : expf(s - m);
      sp[r * TK + c] = p;
      l += p;
    }
    sm[r] = m; sl[r] = l; sa[r] = a;
  }
#endif
}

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

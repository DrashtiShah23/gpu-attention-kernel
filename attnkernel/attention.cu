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

// q, out: [batch, heads, len, HD]. k, v: [batch, kv_heads, len, HD]. All contiguous.
// With grouped queries, heads / kv_heads neighbouring query heads share one key and value head.
// With PAGE > 0, k and v are pools of [pages, kv_heads, PAGE, HD], and row i of a batch element lives in
// page pages[batch, i / PAGE]. A serving engine can then run attention on its cache without copying it.
// q_len, k_len: valid lengths per batch element. Rows past q_len are written as zero.
//
// Split-K: decoding has a single query, so one block per head would leave the GPU almost empty. With
// grid.y = S, the keys are divided over S blocks. Each block writes its unnormalized softmax state (m, l,
// o for TQ rows) to `partial`, and merge_splits combines the S states with the same rescaling rule.
extern "C" __global__ void fused_attention(const ELEM* q, const ELEM* k, const ELEM* v, ELEM* out,
                                           const int* q_len, const int* k_len,
                                           const int* pages, int max_pages, float* partial,
                                           int heads, int kv_heads, int max_q, int max_k, float scale) {
  __shared__ float sq[TQ * HD];   // query tile
  __shared__ float sk[TK * HD];   // key tile, then reused for the value tile
  __shared__ float sp[TQ * TK];   // score tile, then probabilities relative to the running maximum
  __shared__ float so[TQ * HD];   // running output
  __shared__ float sm[TQ], sl[TQ], sa[TQ];  // running max, running sum, rescale factor
#if PAGE
  __shared__ size_t srow[TK];     // where each row of the current tile starts in the pool
#endif

  const int tid = threadIdx.x, nt = blockDim.x;
  const int batch = blockIdx.z / heads, head = blockIdx.z % heads;
  const int q0 = blockIdx.x * TQ;
  const int nq_valid = q_len[batch], nk_valid = k_len[batch];
  const size_t bh = (size_t)(batch * heads + head);
  const ELEM* qb = q + (bh * max_q + q0) * HD;
  const int kv_head = head / (heads / kv_heads);
#if PAGE
  const int* table = pages + (size_t)batch * max_pages;
#define TILE_ELEMENT(base, k0, i) ((base) + srow[(i) / HD] + (i) % HD)
#else
  const size_t kv_base = (size_t)(batch * kv_heads + kv_head) * max_k * HD;
#define TILE_ELEMENT(base, k0, i) ((base) + kv_base + (size_t)(k0) * HD + (i))
#endif
  ELEM* ob = out + (bh * max_q + q0) * HD;

  int nq = nq_valid - q0;
  nq = nq < 0 ? 0 : (nq > TQ ? TQ : nq);

  for (int i = tid; i < TQ * HD; i += nt) {
    sq[i] = i < nq * HD ? ld(qb + i) * scale : 0.f;
    so[i] = 0.f;
  }
  for (int r = tid; r < TQ; r += nt) { sm[r] = NEG_INF; sl[r] = 0.f; sa[r] = 0.f; }
  __syncthreads();

  // With a causal mask, no query in this tile can see a key past its own last row.
  int k_end = nk_valid;
#if CAUSAL
  if (k_end > q0 + nq) k_end = q0 + nq;
#endif
  if (nq == 0) k_end = 0;

  const int tiles = (k_end + TK - 1) / TK;
  const int first = tiles * blockIdx.y / gridDim.y, last = tiles * (blockIdx.y + 1) / gridDim.y;

  for (int k0 = first * TK; k0 < k_end && k0 < last * TK; k0 += TK) {
    int nk = k_end - k0;
    nk = nk > TK ? TK : nk;

#if PAGE
    for (int c = tid; c < nk; c += nt) {
      const int row = k0 + c;
      COUNT_READ(sizeof(int));
      srow[c] = (((size_t)table[row / PAGE] * kv_heads + kv_head) * PAGE + row % PAGE) * HD;
    }
    __syncthreads();
#endif
    for (int i = tid; i < nk * HD; i += nt) sk[i] = ld(TILE_ELEMENT(k, k0, i));
    __syncthreads();

    for (int s = tid; s < TQ * TK; s += nt) {
      const int r = s / TK, c = s % TK;
      float dot = NEG_INF;
      bool visible = r < nq && c < nk;
#if CAUSAL
      visible = visible && (k0 + c <= q0 + r);
#endif
      if (visible) {
        dot = 0.f;
        for (int d = 0; d < HD; ++d) dot += sq[r * HD + d] * sk[c * HD + d];
      }
      sp[s] = dot;
    }
    __syncthreads();

    reduce_rows(sp, sm, sl, sa);
    // The key tile is no longer needed, so its buffer holds the value tile from here.
    __syncthreads();
    for (int i = tid; i < nk * HD; i += nt) sk[i] = ld(TILE_ELEMENT(v, k0, i));
    __syncthreads();

    for (int i = tid; i < nq * HD; i += nt) {
      const int r = i / HD, d = i % HD;
      float acc = sa[r] * so[i];
      for (int c = 0; c < nk; ++c) acc += sp[r * TK + c] * sk[c * HD + d];
      so[i] = acc;
    }
    __syncthreads();
  }

  if (gridDim.y > 1) {
    float* p = partial + ((bh * gridDim.x + blockIdx.x) * gridDim.y + blockIdx.y) * (TQ * (HD + 2));
    for (int r = tid; r < TQ; r += nt) { st_f32(p + r, sm[r]); st_f32(p + TQ + r, sl[r]); }
    for (int i = tid; i < TQ * HD; i += nt) st_f32(p + 2 * TQ + i, so[i]);
    return;
  }

  const int rows = max_q - q0 < TQ ? max_q - q0 : TQ;
  for (int i = tid; i < rows * HD; i += nt) {
    const int r = i / HD;
    st(ob + i, (r < nq && sl[r] > 0.f) ? so[i] / sl[r] : 0.f);
  }
}

extern "C" __global__ void merge_splits(const float* partial, ELEM* out, int splits, int max_q) {
  const size_t bh = blockIdx.z;
  const int q0 = blockIdx.x * TQ, rows = max_q - q0 < TQ ? max_q - q0 : TQ;
  const int stride = TQ * (HD + 2);
  const float* p = partial + (bh * gridDim.x + blockIdx.x) * splits * stride;
  for (int i = threadIdx.x; i < rows * HD; i += blockDim.x) {
    const int r = i / HD;
    float m = NEG_INF, l = 0.f, o = 0.f;
    for (int s = 0; s < splits; ++s) m = fmaxf(m, ld_f32(p + s * stride + r));
    for (int s = 0; s < splits; ++s) {
      const float ms = ld_f32(p + s * stride + r);
      const float a = ms == NEG_INF ? 0.f : expf(ms - m);
      l += a * ld_f32(p + s * stride + TQ + r);
      o += a * ld_f32(p + s * stride + 2 * TQ + i);
    }
    st(out + (bh * max_q + q0) * HD + i, l > 0.f ? o / l : 0.f);
  }
}

// Unfused baseline: the usual three steps as three kernels, with the score matrix in global memory.
// It uses the same tiling for the matrix multiplies, so the only difference is the fusion.
extern "C" __global__ void unfused_scores(const ELEM* q, const ELEM* k, ELEM* scores, int heads, int max_q,
                                          int max_k, float scale) {
  __shared__ float sq[TQ * HD];
  __shared__ float sk[TK * HD];
  const int tid = threadIdx.x, nt = blockDim.x, q0 = blockIdx.x * TQ;
  const size_t bh = blockIdx.z;
  const int nq = max_q - q0 < TQ ? max_q - q0 : TQ;
  for (int i = tid; i < nq * HD; i += nt) sq[i] = ld(q + (bh * max_q + q0) * HD + i) * scale;
  __syncthreads();
  for (int k0 = 0; k0 < max_k; k0 += TK) {
    const int nk = max_k - k0 < TK ? max_k - k0 : TK;
    for (int i = tid; i < nk * HD; i += nt) sk[i] = ld(k + (bh * max_k + k0) * HD + i);
    __syncthreads();
    for (int s = tid; s < nq * nk; s += nt) {
      const int r = s / nk, c = s % nk;
      float dot = 0.f;
      for (int d = 0; d < HD; ++d) dot += sq[r * HD + d] * sk[c * HD + d];
      st(scores + (bh * max_q + q0 + r) * max_k + k0 + c, dot);
    }
    __syncthreads();
  }
}

extern "C" __global__ void unfused_softmax(ELEM* scores, int max_q, int max_k) {
  // One thread per row.
  const size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= (size_t)max_q) return;
  ELEM* s = scores + ((size_t)blockIdx.z * max_q + row) * max_k;
  // One pass finds the maximum and the sum together, the second writes the probabilities.
  float m = NEG_INF, l = 0.f;
  for (int c = 0; c < max_k; ++c) {
    const float x = ld(s + c);
    if (x > m) { l *= expf(m - x); m = x; }
    l += expf(x - m);
  }
  for (int c = 0; c < max_k; ++c) st(s + c, expf(ld(s + c) - m) / l);
}

extern "C" __global__ void unfused_output(const ELEM* scores, const ELEM* v, ELEM* out, int max_q, int max_k) {
  __shared__ float sv[TK * HD];
  __shared__ float so[TQ * HD];
  __shared__ float sp[TQ * TK];
  const int tid = threadIdx.x, nt = blockDim.x, q0 = blockIdx.x * TQ;
  const size_t bh = blockIdx.z;
  const int nq = max_q - q0 < TQ ? max_q - q0 : TQ;
  for (int i = tid; i < TQ * HD; i += nt) so[i] = 0.f;
  __syncthreads();
  for (int k0 = 0; k0 < max_k; k0 += TK) {
    const int nk = max_k - k0 < TK ? max_k - k0 : TK;
    for (int i = tid; i < nk * HD; i += nt) sv[i] = ld(v + (bh * max_k + k0) * HD + i);
    for (int s = tid; s < nq * nk; s += nt)
      sp[s] = ld(scores + (bh * max_q + q0 + s / nk) * max_k + k0 + s % nk);
    __syncthreads();
    for (int i = tid; i < nq * HD; i += nt) {
      const int r = i / HD, d = i % HD;
      for (int c = 0; c < nk; ++c) so[i] += sp[r * nk + c] * sv[c * HD + d];
    }
    __syncthreads();
  }
  for (int i = tid; i < nq * HD; i += nt) st(out + (bh * max_q + q0) * HD + i, so[i]);
}

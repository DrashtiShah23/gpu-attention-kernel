#include "host_cuda.h"
#include "attention.cu"

static int blocks(int n, int tile) { return (n + tile - 1) / tile; }

extern "C" void run_fused(const ELEM* q, const ELEM* k, const ELEM* v, ELEM* o, const int* ql, const int* kl,
                          const int* pages, int max_pages, int b, int h, int kvh, int nq, int nk, float scale, int splits, int threads, uint64_t* traffic) {
  g_read = g_write = 0;
  std::vector<float> state(splits > 1 ? (size_t)b * h * blocks(nq, TQ) * splits * TQ * (HD + 2) : 0);
  float* partial = state.data();
  host::launch({blocks(nq, TQ), splits, b * h}, threads, [=] { fused_attention(q, k, v, o, ql, kl, pages, max_pages, partial, h, kvh, nq, nk, scale); });
  if (splits > 1) host::launch({blocks(nq, TQ), 1, b * h}, threads, [=] { merge_splits(partial, o, splits, nq); });
  traffic[0] = g_read; traffic[1] = g_write;
}

extern "C" void run_unfused(const ELEM* q, const ELEM* k, const ELEM* v, ELEM* o, int b, int h, int nq, int nk,
                            float scale, int threads, uint64_t* traffic) {
  g_read = g_write = 0;
  std::vector<ELEM> s((size_t)b * h * nq * nk);
  ELEM* sp = s.data();
  host::launch({blocks(nq, TQ), 1, b * h}, threads, [=] { unfused_scores(q, k, sp, h, nq, nk, scale); });
  host::launch({blocks(nq, threads), 1, b * h}, threads, [=] { unfused_softmax(sp, nq, nk); });
  host::launch({blocks(nq, TQ), 1, b * h}, threads, [=] { unfused_output(sp, v, o, nq, nk); });
  traffic[0] = g_read; traffic[1] = g_write;
}

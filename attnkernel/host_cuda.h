// Runs CUDA kernels on a CPU, for correctness tests on machines without a GPU.
//
// Each thread of a block is a fiber (ucontext) with its own stack. A fiber stops at a barrier and
// continues when everyone it waits for has arrived: the whole block for __syncthreads(), the 32
// threads of its warp for a shuffle. If threads wait for something that can never happen, the run
// aborts with a message; on a GPU the same kernel would hang or give undefined results. Blocks run one
// after another, which makes `static` a valid stand in for __shared__.
//
// This checks the algorithm, the indexing, and the barriers. It says nothing about speed.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <ucontext.h>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

#define HOST_EMULATION 1
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static

typedef _Float16 half_t;
typedef __bf16 bf16_t;

struct dim3 { int x, y, z; };
static dim3 threadIdx, blockIdx, blockDim, gridDim;
static uint64_t g_read, g_write;
#define COUNT_READ(n) (g_read += (n))
#define COUNT_WRITE(n) (g_write += (n))

namespace host {
constexpr size_t kStack = 64 * 1024;
constexpr int kWarp = 32;
enum State : char { kReady, kAtBlock, kAtWarp, kDone };
static std::vector<ucontext_t> fibers;
static std::vector<std::vector<char>> stacks;
static std::vector<State> state;
static std::vector<float> lane_value;
static ucontext_t scheduler;
static std::function<void()>* body;
static int current;

static void wait(State s) {
  state[current] = s;
  swapcontext(&fibers[current], &scheduler);
}

static void entry() {
  (*body)();
  wait(kDone);
}

// Frees every thread whose barrier is complete. Returns false if nothing can move.
static bool release(int threads) {
  bool moved = false;
  for (int w = 0; w < threads; w += kWarp) {
    const int end = w + kWarp < threads ? w + kWarp : threads;
    bool all = true;
    for (int t = w; t < end; ++t) all = all && state[t] == kAtWarp;
    if (all) {
      for (int t = w; t < end; ++t) state[t] = kReady;
      moved = true;
    }
  }
  if (moved) return true;
  for (int t = 0; t < threads; ++t)
    if (state[t] != kAtBlock) return false;
  for (int t = 0; t < threads; ++t) state[t] = kReady;
  return true;
}

static void launch(dim3 grid, int threads, std::function<void()> fn) {
  fibers.resize(threads); stacks.resize(threads); state.resize(threads); lane_value.resize(threads);
  for (auto& s : stacks) s.resize(kStack);
  body = &fn;
  gridDim = grid;
  blockDim = {threads, 1, 1};
  for (int z = 0; z < grid.z; ++z)
    for (int y = 0; y < grid.y; ++y)
      for (int x = 0; x < grid.x; ++x) {
        blockIdx = {x, y, z};
        for (int t = 0; t < threads; ++t) {
          state[t] = kReady;
          getcontext(&fibers[t]);
          fibers[t].uc_stack.ss_sp = stacks[t].data();
          fibers[t].uc_stack.ss_size = kStack;
          fibers[t].uc_link = &scheduler;
          makecontext(&fibers[t], entry, 0);
        }
        for (;;) {
          for (int t = 0; t < threads; ++t) {
            if (state[t] != kReady) continue;
            current = t;
            threadIdx = {t, 0, 0};
            swapcontext(&scheduler, &fibers[t]);
          }
          int done = 0;
          for (int t = 0; t < threads; ++t) done += state[t] == kDone;
          if (done == threads) break;
          if (!release(threads)) {
            fprintf(stderr, "barrier divergence in block (%d, %d, %d): %d of %d threads finished\n", x, y, z, done, threads);
            abort();
          }
        }
      }
}
}  // namespace host

static inline void __syncthreads() { host::wait(host::kAtBlock); }

// Reads the value that another lane of the same warp passed to the same shuffle.
static inline float host_shuffle(float value, int source_lane) {
  const int self = threadIdx.x, first = self - self % host::kWarp;
  host::lane_value[self] = value;
  host::wait(host::kAtWarp);
  const float got = host::lane_value[first + source_lane];
  host::wait(host::kAtWarp);  // nobody may overwrite a slot before its neighbour has read it
  return got;
}
static inline float __shfl_sync(unsigned, float value, int lane) { return host_shuffle(value, lane); }
static inline float __shfl_down_sync(unsigned, float value, int delta) {
  const int source = threadIdx.x % host::kWarp + delta;
  return host_shuffle(value, source < host::kWarp ? source : threadIdx.x % host::kWarp);
}

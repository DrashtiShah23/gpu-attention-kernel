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

"""The emulator must follow CUDA's barrier rules, or its results mean nothing."""
import subprocess

import pytest

from attnkernel.host import HERE

PROGRAM = """
#include "host_cuda.h"
#include <cassert>
static int hits; static float total;
static void kernel() {{ {kernel} }}
int main() {{ host::launch({{1, 1, 1}}, 64, [] {{ kernel(); }}); {check} }}
"""

# Warp 0 does extra shuffles while warp 1 already waits for the block. Nobody may pass early.
UNEVEN = """
  float v = threadIdx.x % 32;
  if (threadIdx.x < 32) for (int i = 0; i < 3; ++i) v += 0 * __shfl_down_sync(~0u, v, 1);
  ++hits;
  __syncthreads();
  assert(hits == 64);
"""
SUM = """
  float v = threadIdx.x % 32;
  for (int d = 16; d; d /= 2) v += __shfl_down_sync(~0u, v, d);
  if (threadIdx.x == 32) total = v;
"""
STUCK = "if (threadIdx.x != 5) __syncthreads();"


def run(tmp_path, kernel, check=""):
    (tmp_path / "t.cpp").write_text(PROGRAM.format(kernel=kernel, check=check))
    subprocess.run(["g++", "-std=c++17", "-w", f"-I{HERE}", str(tmp_path / "t.cpp"), "-o", str(tmp_path / "t")], check=True)
    return subprocess.run([str(tmp_path / "t")], capture_output=True, text=True)


def test_block_barrier_waits_for_every_warp(tmp_path):
    assert run(tmp_path, UNEVEN).returncode == 0


def test_shuffle_tree_sums_a_warp(tmp_path):
    out = run(tmp_path, SUM, 'printf("%g", total);')
    assert float(out.stdout) == sum(range(32))


def test_missing_barrier_is_reported(tmp_path):
    out = run(tmp_path, STUCK)
    assert out.returncode != 0 and "barrier divergence" in out.stderr

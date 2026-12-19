"""kernels/cuda/tree_sum.cuh: tree_sum_exact<T> (two barriers) returns the
shared-memory halving tree's total bit for bit, at every block size the
kernels use, on values of mixed magnitudes and signs."""

import os

import pytest
import torch

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "tree_sum.cuh"

template <int T>
__global__ void k(const float* x, float* out) {
  __shared__ float red[T];
  const int t = threadIdx.x, n = blockIdx.x;
  red[t] = x[n * T + t];
  // two calls back to back: the second must not disturb the first's total
  const float a = tree_sum_exact<T>(red);
  red[t] = x[n * T + t] * 0.5f;
  const float b = tree_sum_exact<T>(red);
  // the loop, as the kernels had it
  red[t] = x[n * T + t];
  __syncthreads();
  for (int s = T / 2; s > 0; s >>= 1) {
    if (t < s) red[t] += red[t + s];
    __syncthreads();
  }
  if (t == 0) {
    out[n * 3 + 0] = a;
    out[n * 3 + 1] = red[0];
    out[n * 3 + 2] = b;
  }
}

torch::Tensor run(torch::Tensor x, int64_t T) {
  const int N = x.size(0);
  auto out = torch::empty({N, 3}, x.options());
  auto st = at::cuda::getCurrentCUDAStream();
#define GO(TT) if (T == TT) k<TT><<<N, TT, 0, st>>>(x.data_ptr<float>(), out.data_ptr<float>());
  GO(64) GO(128) GO(256) GO(512) GO(1024)
  return out;
}
"""


@gpu
@pytest.mark.parametrize("T", [64, 128, 256, 512, 1024])
def test_tree_sum_exact_is_the_loop(T):
    from torch.utils.cpp_extension import load_inline
    d = os.path.join(os.path.dirname(__file__), "..", "seam", "kernels",
                     "cuda")
    m = load_inline("seam_tree_sum_test", cpp_sources="torch::Tensor run("
                    "torch::Tensor x, int64_t T);", cuda_sources=_SRC,
                    functions=["run"], extra_include_paths=[os.path.abspath(d)],
                    extra_cuda_cflags=["-O3"], verbose=False)
    g = torch.Generator().manual_seed(T)
    N = 4096
    x = torch.randn(N, T, generator=g) * torch.exp(
        4 * torch.randn(N, T, generator=g))
    x[:7, T // 3:] = 0.0                               # short rows, zero tail
    x = x.cuda()
    out = m.run(x, T)
    assert torch.equal(out[:, 0], out[:, 1])
    ref_b = m.run(x * 0.5, T)[:, 1]
    assert torch.equal(out[:, 2], ref_b)
    # and the tree is not just the sequential sum (the test can tell)
    assert not torch.equal(out[:, 1], x.cumsum(1)[:, -1])

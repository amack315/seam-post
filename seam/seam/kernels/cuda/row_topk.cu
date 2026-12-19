// Exact top-k indices of each row of a [N, W] key matrix (W <= 8192,
// k <= 256), one CTA per row, emitted in ascending index order.
//
// Selection: the k largest keys; ties at the k-th value go to the lowest
// indices (the same set as a stable descending sort's first k). The output
// is deterministic (no float reduction; the candidate compaction uses an
// atomic counter but the result depends only on comparisons).
//
// Why not torch.topk: at the head-attention shapes (N = 16k rows, W = 512 ..
// 8192, k = 64) torch's multi-block radix select makes 4 global passes with
// ~4 launches each; here the row is read once into shared memory.
//
// Method:
//  1. each thread loads a striped slice of the row as order-preserving
//     uint32 keys into shared memory and keeps its slice maximum;
//  2. tau <= the k-th largest of the THREADS slice maxima (its 16-bit key
//     prefix, by bisection). The top-k slice maxima are k distinct entries
//     >= tau, so the k-th largest key is >= tau and every top-k entry is a
//     candidate (key >= tau). On random rows ~70-100 entries survive;
//  3. candidates are compacted into shared memory; when they fit (cap),
//     each one's rank is counted by comparison (key desc, index asc), the
//     ones with rank < k are selected and placed by their index rank among
//     the selected;
//  4. otherwise (rows with mass ties, e.g. all-zero keys at the sequence
//     start), a 4-pass 8-bit radix select over the shared row finds the k-th
//     key and how many of its ties to take, and each warp emits its
//     contiguous segment in index order (ballot ranks).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

#include "topk_select.cuh"

namespace {

constexpr int THREADS = 256;

// block_topk's refinement threshold (topk_select.cuh). Off here: random
// rows collect ~70-100 candidates, which the ranking handles directly; the
// query / positional kernels turn it on. tests/test_heads_topk.py builds
// this kernel with it on to check the refined path against a stable sort.
#ifndef ROW_TOPK_REFINE
#define ROW_TOPK_REFINE 0
#endif

template <typename T>
__global__ __launch_bounds__(THREADS) void row_topk_kernel(
    const T* __restrict__ key, int64_t* __restrict__ out, int W, int k) {
  extern __shared__ unsigned su[];           // [W] row keys
  __shared__ seam_topk::Scratch<THREADS> sc;
  const int tid = threadIdx.x;
  const size_t row = blockIdx.x;
  const T* kr = key + row * W;
  unsigned m = 0;
  for (int i = tid; i < W; i += THREADS) {
    const unsigned u = seam_topk::ord_key(kr[i]);
    su[i] = u;
    m = max(m, u);
  }
  seam_topk::block_topk<THREADS, int64_t, ROW_TOPK_REFINE>(
      su, W, k, m, out + row * k, sc);
}

}  // namespace

at::Tensor row_topk(at::Tensor key, int64_t k) {
  TORCH_CHECK(key.is_cuda() && key.dim() == 2 && key.is_contiguous());
  const int N = key.size(0), W = key.size(1);
  TORCH_CHECK(k >= 1 && k <= THREADS && k <= W && W <= 8192,
              "row_topk: need 1 <= k <= min(256, W), W <= 8192");
  auto out = at::empty({N, k}, key.options().dtype(at::kLong));
  if (N == 0) return out;
  const size_t sm = size_t(W) * 4;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (key.scalar_type() == at::kFloat) {
    auto f = row_topk_kernel<float>;
    if (sm > 48 * 1024)
      cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           int(sm));
    f<<<N, THREADS, sm, stream>>>(key.data_ptr<float>(),
                                  out.data_ptr<int64_t>(), W, int(k));
  } else {
    TORCH_CHECK(key.scalar_type() == at::kBFloat16, "row_topk: fp32 / bf16");
    auto f = row_topk_kernel<__nv_bfloat16>;
    if (sm > 48 * 1024)
      cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           int(sm));
    f<<<N, THREADS, sm, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(key.data_ptr()),
        out.data_ptr<int64_t>(), W, int(k));
  }
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("row_topk", &row_topk, "exact row top-k indices, index order");
}

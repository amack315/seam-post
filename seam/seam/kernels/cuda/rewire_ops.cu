// Small kernels for the between-steps rewiring (seam/gate_rewire.py).
//
// dup_mask: is a row's nominee already one of the row's tracked targets?
// The torch form, (ids[:, :, None] == track[:, None, :]).any(-1), writes a
// [rows, P, C] bool tensor (1.3 GB for an MLP edge table at the recipe:
// 655,360 x 32 x 64; 2.7 GB at 2.66B parameters) and reduces it: ~5 ms per
// table, three tables per step. Here one thread per (row, nominee) scans
// the row's C tracked ids: the same mask, no intermediate.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <algorithm>

namespace {

__global__ void dup_mask_kernel(const int* __restrict__ ids,     // [n, P]
                                const int* __restrict__ track,   // [n, C]
                                bool* __restrict__ dup,          // [n, P]
                                long n, int P, int C) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * P) return;
  const int id = ids[i];
  const int* t = track + (i / P) * C;
  bool d = false;
  for (int c = 0; c < C; c++) d |= (t[c] == id);
  dup[i] = d;
}


// id_hist: per-target counts of a wiring table's ids in columns >= first
// (rw_price.indegree's index_add_ of ones). The torch form
// casts the [m, D] ids to int64 (a 1.2 GB temporary at m = 1.18M, D =
// 128) and adds 151M ones into ~4,096 bins by global atomics: ~3.5 ms per
// layer, every step (the a1 table's Zipf prices). Here each block counts
// a slice into shared-memory bins and adds them to the int64 output once:
// integer sums, so the same counts whatever the order (rank-identical).
// Ids outside [0, nt) are skipped (index_add_ would raise on them).
__global__ void id_hist_kernel(const int* __restrict__ adj, long rows,
                               int D, int first, int nt,
                               unsigned long long* __restrict__ out) {
  extern __shared__ unsigned hs[];
  for (int i = threadIdx.x; i < nt; i += blockDim.x) hs[i] = 0u;
  __syncthreads();
  const int W = D - first;
  const long n = rows * W;
  for (long k = (long)blockIdx.x * blockDim.x + threadIdx.x; k < n;
       k += (long)gridDim.x * blockDim.x) {
    const long r = k / W;
    const int c = first + int(k - r * W);
    const int id = adj[r * D + c];
    if (unsigned(id) < unsigned(nt)) atomicAdd(&hs[id], 1u);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < nt; i += blockDim.x)
    if (hs[i]) atomicAdd(&out[i], (unsigned long long)hs[i]);
}

}  // namespace

void dup_mask(at::Tensor ids, at::Tensor track, at::Tensor dup) {
  TORCH_CHECK(ids.is_cuda() && ids.is_contiguous()
              && ids.scalar_type() == at::kInt && track.is_cuda()
              && track.is_contiguous() && track.scalar_type() == at::kInt
              && dup.is_cuda() && dup.is_contiguous()
              && dup.scalar_type() == at::kBool && ids.dim() == 2
              && track.dim() == 2 && ids.size(0) == track.size(0)
              && dup.sizes() == ids.sizes(), "dup_mask arguments");
  const long n = ids.size(0);
  const int P = ids.size(1), C = track.size(1);
  if (n * P == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  dup_mask_kernel<<<(unsigned)((n * P + 255) / 256), 256, 0, stream>>>(
      ids.data_ptr<int>(), track.data_ptr<int>(), dup.data_ptr<bool>(), n, P,
      C);
}

at::Tensor id_hist(at::Tensor adj, int64_t first, int64_t nt) {
  TORCH_CHECK(adj.is_cuda() && adj.is_contiguous() &&
              adj.scalar_type() == at::kInt && adj.dim() == 2 &&
              nt > 0 && nt <= 12288 && first >= 0 && first <= adj.size(1),
              "id_hist arguments");
  auto out = at::zeros({nt}, adj.options().dtype(at::kLong));
  const long rows = adj.size(0);
  const int D = adj.size(1);
  if (rows * (D - first) == 0) return out;
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount,
                         adj.device().index());
  const long want = (rows * (D - first) + 1023) / 1024;
  const int blocks = int(std::max<long>(1L, std::min<long>(4L * sms, want)));
  id_hist_kernel<<<blocks, 1024, size_t(nt) * 4,
                   at::cuda::getCurrentCUDAStream()>>>(
      adj.data_ptr<int>(), rows, D, int(first), int(nt),
      reinterpret_cast<unsigned long long*>(out.data_ptr<int64_t>()));
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("id_hist", &id_hist, "per-target id counts of a wiring table");
  m.def("dup_mask", &dup_mask, "nominee already tracked by its row");
}

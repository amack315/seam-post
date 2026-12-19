// The W_Q evidence accumulation (heads._ev_chan) with the contributions of
// a group of GT tokens combined in shared memory before they reach the
// evidence tables (kernels: heads._ev_group_call).
//
// _ev_chan adds, per token, for every pool entry k and tracked slot d of
// its row whose target is among the token's query targets, contrib =
// ddg[target, g_in(k)] * xi_k to ev[row_k, d] and contrib^2 to ev2 by
// global float atomics. On real text a few (row, slot) addresses take tens
// of thousands of those adds per call (the evidence of popular features;
// one address 58,783 times at layer 23 of the step-23 capture), and the
// atomics on them serialize: that, not the search, is the kernel's time.
// Here a CTA handles GT consecutive tokens, adds their contributions into a
// shared-memory hash table keyed by the evidence address (sum and sum of
// squares), and flushes each distinct address once (an entry that finds no
// free slot goes straight to the global atomics). The float sums happen in
// a different order: equal at fp32 rounding (the atomics' order was never
// fixed).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace {

constexpr int THREADS = 256;
constexpr int TS = 4096;          // hash slots
constexpr int KMAX = 64, KOMAX = 128;
constexpr int EMPTY = -1;

__device__ __forceinline__ unsigned hsh(int key) {
  return (unsigned(key) * 2654435761u) >> 20;     // 12 bits: TS = 4096
}

__global__ __launch_bounds__(THREADS) void ev_group_kernel(
    const int* __restrict__ rows, const float* __restrict__ cv,
    const int* __restrict__ gin, const int* __restrict__ tr,
    const int* __restrict__ uid, const float* __restrict__ acc,
    float* __restrict__ ev, float* __restrict__ ev2, int N, int K, int D,
    int KO, int G, bool row_norm, int GT) {
  extern __shared__ int smem[];
  int* hk = smem;                                    // [TS] keys
  float* h1 = reinterpret_cast<float*>(hk + TS);    // [TS] sums
  float* h2 = h1 + TS;                               // [TS] sums of squares
  __shared__ int su[KOMAX];
  __shared__ int srow[KMAX], sg[KMAX];
  __shared__ float sxi[KMAX], scv[KMAX];
  const int tid = threadIdx.x;
  for (int i = tid; i < TS; i += THREADS) {
    hk[i] = EMPTY;
    h1[i] = 0.0f;
    h2[i] = 0.0f;
  }
  const int n0 = blockIdx.x * GT;
  const int n1 = min(N, n0 + GT);
  for (int n = n0; n < n1; n++) {
    __syncthreads();
    for (int i = tid; i < KO; i += THREADS) su[i] = uid[int64_t(n) * KO + i];
    if (tid < K) {
      srow[tid] = rows[int64_t(n) * K + tid];
      sg[tid] = gin[int64_t(n) * K + tid];
      scv[tid] = cv[int64_t(n) * K + tid];
    }
    __syncthreads();
    if (tid < K) {
      // unit-RMS factor: over the whole row (row_norm) or the entry's own
      // channel's entries, the squares summed in entry order (the row
      // staged in shared memory: K global loads per thread before)
      const float* vr = scv;
      float s = 0.0f;
      for (int q = 0; q < K; q++)
        if (row_norm || sg[q] == sg[tid]) s += vr[q] * vr[q];
      const float r = 1.0f / sqrtf(fmaxf(s / K, 1e-30f));
      sxi[tid] = vr[tid] * r;
    }
    __syncthreads();
    for (int p = tid; p < K * D; p += THREADS) {
      const int k = p / D, d = p % D;
      const int off = srow[k] * D + d;
      const int c = tr[off];
      int lo = 0, width = KO;
      while (width > 1) {
        const int half = width >> 1;
        if (su[lo + half] <= c) lo += half;
        width -= half;
      }
      if (su[lo] != c) continue;
      const float contrib =
          acc[(int64_t(n) * KO + lo) * G + sg[k]] * sxi[k];
      unsigned h = hsh(off);
      bool done = false;
      for (int probe = 0; probe < 16 && !done; probe++) {
        const int slot = (h + probe) & (TS - 1);
        int cur = hk[slot];
        if (cur == EMPTY) cur = atomicCAS(&hk[slot], EMPTY, off);
        if (cur == EMPTY || cur == off) {
          atomicAdd(&h1[slot], contrib);
          atomicAdd(&h2[slot], contrib * contrib);
          done = true;
        }
      }
      if (!done) {                       // the table is crowded: direct
        atomicAdd(&ev[off], contrib);
        atomicAdd(&ev2[off], contrib * contrib);
      }
    }
  }
  __syncthreads();
  for (int i = tid; i < TS; i += THREADS) {
    const int key = hk[i];
    if (key != EMPTY) {
      atomicAdd(&ev[key], h1[i]);
      atomicAdd(&ev2[key], h2[i]);
    }
  }
}

}  // namespace

void ev_group(at::Tensor rows, at::Tensor cv, at::Tensor gin, at::Tensor tr,
              at::Tensor uid, at::Tensor acc, at::Tensor ev, at::Tensor ev2,
              bool row_norm, int64_t GT) {
  TORCH_CHECK(rows.scalar_type() == at::kInt && gin.scalar_type() == at::kInt
              && tr.scalar_type() == at::kInt && uid.scalar_type() == at::kInt
              && cv.scalar_type() == at::kFloat &&
              acc.scalar_type() == at::kFloat &&
              ev.scalar_type() == at::kFloat && ev2.scalar_type() == at::kFloat);
  TORCH_CHECK(rows.is_contiguous() && cv.is_contiguous() &&
              gin.is_contiguous() && tr.is_contiguous() &&
              uid.is_contiguous() && acc.is_contiguous() &&
              ev.is_contiguous() && ev2.is_contiguous());
  const int N = rows.size(0), K = rows.size(1), D = tr.size(1);
  const int KO = uid.size(1), G = acc.size(2);
  TORCH_CHECK(K <= KMAX && KO <= KOMAX && (KO & (KO - 1)) == 0 &&
              tr.numel() < (int64_t(1) << 31));
  if (N == 0) return;
  const size_t sm = size_t(TS) * 12;
  auto stream = at::cuda::getCurrentCUDAStream();
  cudaFuncSetAttribute(ev_group_kernel,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm));
  const int nb = int((N + GT - 1) / GT);
  ev_group_kernel<<<nb, THREADS, sm, stream>>>(
      rows.data_ptr<int>(), cv.data_ptr<float>(), gin.data_ptr<int>(),
      tr.data_ptr<int>(), uid.data_ptr<int>(), acc.data_ptr<float>(),
      ev.data_ptr<float>(), ev2.data_ptr<float>(), N, K, D, KO, G, row_norm,
      int(GT));
  C10_CUDA_CHECK(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ev_group", &ev_group, "W_Q evidence, grouped tokens");
}

// Fused kv_sparse intra-window A: A[b,w,i,j] = P[i,j] * sum_k qc[i,k] *
// kc[j,k'] over key-id matches qsid[i,k] == ksid[j,k'].
//
// The torch path DENSIFIED this: Kw [B, C, W+1] (W = C*kap = 16384 at
// the recipe) + a [B, C*kap, C] column gather + einsum -- ~500x
// redundant traffic at 32/W density, and its backward added a [B, C*kap,
// C] dgath + a [B, W+1, C] scatter_add + transpose (~800 MB/layer).
// Here key events are SORTED BY KEY ID once per window (torch radix,
// batch-global) and each (token, q-feature) binary-searches
// its run: work is proportional to MATCHES, not width.
//
// Determinism: the kap q-features are processed SERIALLY with a barrier
// between them (the kv_carry.cu pattern); within one feature the
// matching events carry DISTINCT window tokens j (ids are deduped per
// token -- the model invariant), so each A slot has one writer per
// feature and a fixed accumulation order. Backward: dqc/dLread are
// block-local reductions (deterministic); dkc/dLc scatter to event/
// token slots shared across query tokens -- global atomicAdd,
// gradient-only, the accepted class.
//
// P = exp(Lread[i] - Lc[j]) with the chunk-rebased log-decay arrays
// passed in (fp32); causality is j < i (exclusive) / j <= i (inclusive)
// by construction, no masks. v/z stay OUTSIDE: the caller runs
// z = bmm(A, Vw) -- well-shaped tensor-core GEMMs torch is best at.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace {

template <int THREADS>
__global__ __launch_bounds__(THREADS) void intra_fwd_kernel(
    const int* __restrict__ qsid,    // [B, nc, C, kap] (clamped ids)
    const float* __restrict__ qc,    // [B, nc, C, kap]
    const int* __restrict__ ev_key,  // [B, nc, E] sorted key ids
    const int* __restrict__ ev_tok,  // [B, nc, E] window token of event
    const float* __restrict__ ev_kc, // [B, nc, E] event coefficient
    const float* __restrict__ lread, // [B, nc, C]
    const float* __restrict__ lc,    // [B, nc, C]
    float* __restrict__ A,           // [B, nc, C, C] (zero-filled here)
    int C, int kap, int E, int lag) {
  extern __shared__ float ism[];
  constexpr int NW = THREADS / 32;
  float* a_sh = ism;                            // [NW * C] per-warp rows
  int* rng = reinterpret_cast<int*>(a_sh + NW * C);  // [2 * kap]
  const int i = blockIdx.x;
  const int bw = blockIdx.y;
  const int t = threadIdx.x;
  const int lane = t & 31, warp = t >> 5;
  const size_t ebase = size_t(bw) * E;
  const size_t cbase = size_t(bw) * C;
  const float lr_i = lread[cbase + i];
  for (int j = t; j < NW * C; j += THREADS) a_sh[j] = 0.0f;
  const size_t qbase = (size_t(bw) * C + i) * kap;
  // ALL runs found up front, one thread per feature (the serialized
  // t==0 search was ~5.6 us of dependent-load latency PER FEATURE --
  // 16.7 ms/step at the recipe; parallel it's paid once)
  if (t < kap) {
    const int row = qsid[qbase + t];
    int lo = 0, hi = E;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (ev_key[ebase + mid] < row) lo = mid + 1; else hi = mid;
    }
    rng[2 * t] = lo;
    int lo2 = lo, hi2 = E;
    while (lo2 < hi2) {
      const int mid = (lo2 + hi2) >> 1;
      if (ev_key[ebase + mid] <= row) lo2 = mid + 1; else hi2 = mid;
    }
    rng[2 * t + 1] = lo2;
  }
  __syncthreads();
  // warp w takes features k = w, w + NW, ... in order into its own row
  // (distinct j within a feature: no lane collides), and the NW rows are
  // summed in warp order at the end: deterministic, with no block barrier
  // per feature (the serialized form had one per feature)
  float* aw = a_sh + size_t(warp) * C;
  for (int k = warp; k < kap; k += NW) {
    const float w = qc[qbase + k];
    if (w != 0.0f) {
      for (int e = rng[2 * k] + lane; e < rng[2 * k + 1]; e += 32) {
        const int j = ev_tok[ebase + e];
        if (lag ? (j <= i) : (j < i)) {
          const float p = expf(lr_i - lc[cbase + j]);
          aw[j] += w * ev_kc[ebase + e] * p;     // distinct j per k
        }
      }
    }
    __syncwarp();
  }
  __syncthreads();
  float* out = A + (size_t(bw) * C + i) * C;
  for (int j = t; j < C; j += THREADS) {
    float a = 0.0f;
    for (int x = 0; x < NW; x++) a += a_sh[size_t(x) * C + j];
    out[j] = a;
  }
}

template <int THREADS>
__global__ __launch_bounds__(THREADS) void intra_bwd_kernel(
    const int* __restrict__ qsid, const float* __restrict__ qc,
    const int* __restrict__ ev_key, const int* __restrict__ ev_tok,
    const float* __restrict__ ev_kc, const float* __restrict__ lread,
    const float* __restrict__ lc, const float* __restrict__ dA,
    float* __restrict__ dqc,         // [B, nc, C, kap]
    float* __restrict__ dev_kc,      // [B, nc, E] atomicAdd
    float* __restrict__ dlread,      // [B, nc, C]
    float* __restrict__ dlc,         // [B, nc, C] atomicAdd
    int C, int kap, int E, int lag) {
  extern __shared__ float ism[];
  float* da_sh = ism;                           // [C]
  float* red = da_sh + C;                       // [THREADS]
  int* rng = reinterpret_cast<int*>(red + THREADS);  // [2 * kap]
  const int i = blockIdx.x;
  const int bw = blockIdx.y;
  const int t = threadIdx.x;
  const size_t ebase = size_t(bw) * E;
  const size_t cbase = size_t(bw) * C;
  const float lr_i = lread[cbase + i];
  const float* dai = dA + (size_t(bw) * C + i) * C;
  for (int j = t; j < C; j += THREADS) da_sh[j] = dai[j];
  const size_t qbase = (size_t(bw) * C + i) * kap;
  if (t < kap) {                     // parallel run pre-pass (see fwd)
    const int row = qsid[qbase + t];
    int lo = 0, hi = E;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (ev_key[ebase + mid] < row) lo = mid + 1; else hi = mid;
    }
    rng[2 * t] = lo;
    int lo2 = lo, hi2 = E;
    while (lo2 < hi2) {
      const int mid = (lo2 + hi2) >> 1;
      if (ev_key[ebase + mid] <= row) lo2 = mid + 1; else hi2 = mid;
    }
    rng[2 * t + 1] = lo2;
  }
  __syncthreads();
  float dlr = 0.0f;                  // dLread[i] partial (this thread)
  // one warp per feature, shuffle reduction for dqc (a block-wide tree
  // reduction per feature was a barrier chain per feature)
  const int lane = t & 31, warp = t >> 5;
  for (int k = warp; k < kap; k += THREADS / 32) {
    const float w = qc[qbase + k];
    float part = 0.0f;               // dqc[i,k] partial (this lane)
    for (int e = rng[2 * k] + lane; e < rng[2 * k + 1]; e += 32) {
      const int j = ev_tok[ebase + e];
      if (lag ? (j <= i) : (j < i)) {
        const float p = expf(lr_i - lc[cbase + j]);
        const float g = da_sh[j];
        const float kcp = ev_kc[ebase + e] * p;
        part += kcp * g;
        if (w != 0.0f) {
          const float wg = w * g;
          atomicAdd(&dev_kc[ebase + e], p * wg);
          const float a = kcp * wg;  // this pair's A contribution
          dlr += a;                  // dP/dLread = P
          atomicAdd(&dlc[cbase + j], -a);
        }
      }
    }
    for (int o = 16; o > 0; o >>= 1)
      part += __shfl_down_sync(0xffffffff, part, o);
    if (lane == 0) dqc[qbase + k] = part;
  }
  __syncthreads();
  red[t] = dlr;
  __syncthreads();
  for (int s = THREADS / 2; s > 0; s >>= 1) {
    if (t < s) red[t] += red[t + s];
    __syncthreads();
  }
  if (t == 0) dlread[cbase + i] = red[0];
}

}  // namespace

void intra_fwd_impl(at::Tensor qsid, at::Tensor qc, at::Tensor ev_key,
                    at::Tensor ev_tok, at::Tensor ev_kc,
                    at::Tensor lread, at::Tensor lc, at::Tensor A,
                    int64_t lag) {
  const int C = qsid.size(2), kap = qsid.size(3);
  const int E = ev_key.size(2);
  const int BW = qsid.size(0) * qsid.size(1);
  TORCH_CHECK(qsid.dtype() == at::kInt && qc.dtype() == at::kFloat);
  TORCH_CHECK(ev_key.dtype() == at::kInt && ev_tok.dtype() == at::kInt);
  TORCH_CHECK(A.dtype() == at::kFloat && A.size(2) == C
              && A.size(3) == C);
  constexpr int T = 128;
  TORCH_CHECK(kap <= T, "kv_intra: kap <= THREADS required");
  dim3 grid(C, BW);
  const size_t smem = size_t(T / 32) * C * 4 + size_t(kap) * 8 + 16;
  if (smem > 48 * 1024) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        intra_fwd_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(smem)));
  }
  intra_fwd_kernel<T><<<grid, T, smem, at::cuda::getCurrentCUDAStream()>>>(
      qsid.data_ptr<int>(), qc.data_ptr<float>(), ev_key.data_ptr<int>(),
      ev_tok.data_ptr<int>(), ev_kc.data_ptr<float>(),
      lread.data_ptr<float>(), lc.data_ptr<float>(), A.data_ptr<float>(),
      C, kap, E, int(lag));
  C10_CUDA_CHECK(cudaGetLastError());
}

void intra_bwd_impl(at::Tensor qsid, at::Tensor qc, at::Tensor ev_key,
                    at::Tensor ev_tok, at::Tensor ev_kc,
                    at::Tensor lread, at::Tensor lc, at::Tensor dA,
                    at::Tensor dqc, at::Tensor dev_kc, at::Tensor dlread,
                    at::Tensor dlc, int64_t lag) {
  const int C = qsid.size(2), kap = qsid.size(3);
  const int E = ev_key.size(2);
  const int BW = qsid.size(0) * qsid.size(1);
  constexpr int T = 128;
  TORCH_CHECK(kap <= T, "kv_intra: kap <= THREADS required");
  dim3 grid(C, BW);
  const size_t smem = size_t(C) * 4 + size_t(T) * 4 + size_t(kap) * 8
      + 16;
  intra_bwd_kernel<T><<<grid, T, smem, at::cuda::getCurrentCUDAStream()>>>(
      qsid.data_ptr<int>(), qc.data_ptr<float>(), ev_key.data_ptr<int>(),
      ev_tok.data_ptr<int>(), ev_kc.data_ptr<float>(),
      lread.data_ptr<float>(), lc.data_ptr<float>(),
      dA.data_ptr<float>(), dqc.data_ptr<float>(),
      dev_kc.data_ptr<float>(), dlread.data_ptr<float>(),
      dlc.data_ptr<float>(), C, kap, E, int(lag));
  C10_CUDA_CHECK(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("intra_fwd", &intra_fwd_impl, "kv_sparse posting-A forward");
  m.def("intra_bwd", &intra_bwd_impl, "kv_sparse posting-A backward");
}

// Fused kv_sparse carry read: score[b, t, v] = sum_{f in q_t}
// qc_f * S_c[row(f), slot with id v].  (The read-decay r_t is applied by
// the CALLER in torch: r carries gradient under hashed rho.)
//
// Replaces the torch sort+cumsum+double-scatter block (gather [c, kap*R]
// -> int16 sort -> blocked cumsum -> two scatters; ~6-8 ms/layer at the
// recipe shape and O(kap*R) work regardless of occupancy). One CTA per
// (b, token): an SMEM accumulator [n1v <= 4096] fp32; the kap rows are
// processed SEQUENTIALLY with a barrier between rows, and entries within
// a row have DISTINCT value slots by construction (the boundary fold
// coalesces per (row, value)), so each accumulator slot is written by at
// most one thread per row -- fixed accumulation order, DETERMINISTIC, no
// atomics in the forward.
//
// Backward: dqc by in-block reduction (deterministic); dS_c by global
// atomicAdd (rows are shared across tokens -- gradient-only, the accepted
// class).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace {

template <int THREADS>
__global__ __launch_bounds__(THREADS) void carry_fwd_kernel(
    const int* __restrict__ sid,     // [B, Nk1, R] value slots (Nv = empty)
    const float* __restrict__ sc,    // [B, Nk1, R]
    const long* __restrict__ qsid,   // [B, c, kap] key rows (Nk = dump)
    const float* __restrict__ qc,    // [B, c, kap]
    float* __restrict__ out,         // [B, c, n1v]
    int c, int kap, int R, int Nk1, int n1v, int Nv) {
  extern __shared__ float acc[];               // [n1v]
  const int b = blockIdx.y;
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  // float4 row passes when the row is 16-byte aligned (n1v % 4 == 0)
  const bool v4 = (n1v & 3) == 0;
  if (v4) {
    for (int v = tid; v < (n1v >> 2); v += THREADS)
      reinterpret_cast<float4*>(acc)[v] = make_float4(0.f, 0.f, 0.f, 0.f);
  } else {
    for (int v = tid; v < n1v; v += THREADS) acc[v] = 0.0f;
  }
  __syncthreads();
  const size_t qbase = (size_t(b) * c + t) * kap;
  for (int row = 0; row < kap; row++) {
    const long rr = qsid[qbase + row];
    const float w = qc[qbase + row];
    if (w != 0.0f) {
      const size_t sbase = (size_t(b) * Nk1 + rr) * R;
      for (int e = tid; e < R; e += THREADS) {
        const int vs = sid[sbase + e];
        if (vs < n1v) acc[vs] += w * sc[sbase + e];
      }
    }
    __syncthreads();                 // rows serialized: deterministic
  }
  float* o = out + (size_t(b) * c + t) * n1v;
  if (v4) {
    for (int v = tid; v < (n1v >> 2); v += THREADS)
      reinterpret_cast<float4*>(o)[v] = reinterpret_cast<const float4*>(acc)[v];
  } else {
    for (int v = tid; v < n1v; v += THREADS) o[v] = acc[v];
  }
}

template <int THREADS>
__global__ __launch_bounds__(THREADS) void carry_bwd_kernel(
    const int* __restrict__ sid, const float* __restrict__ sc,
    const long* __restrict__ qsid, const float* __restrict__ qc,
    const float* __restrict__ dout,
    float* __restrict__ dqc,         // [B, c, kap]
    float* __restrict__ dsc,         // [B, Nk1, R] atomicAdd
    int c, int kap, int R, int Nk1, int n1v, int Nv) {
  extern __shared__ float sdz[];               // [n1v] + [THREADS] staging
  float* red = sdz + n1v;
  const int b = blockIdx.y;
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const float* dz = dout + (size_t(b) * c + t) * n1v;
  if ((n1v & 3) == 0) {
    for (int v = tid; v < (n1v >> 2); v += THREADS)
      reinterpret_cast<float4*>(sdz)[v] = reinterpret_cast<const float4*>(dz)[v];
  } else {
    for (int v = tid; v < n1v; v += THREADS) sdz[v] = dz[v];
  }
  __syncthreads();
  const size_t qbase = (size_t(b) * c + t) * kap;
  // one warp per query row, shuffle reduction for dqc (a block-wide tree
  // reduction per row was a barrier chain per row)
  const int lane = tid & 31, warp = tid >> 5;
  for (int row = warp; row < kap; row += THREADS / 32) {
    const long rr = qsid[qbase + row];
    const float w = qc[qbase + row];
    const size_t sbase = (size_t(b) * Nk1 + rr) * R;
    float part = 0.0f;
    for (int e = lane; e < R; e += 32) {
      const int vs = sid[sbase + e];
      if (vs < n1v) {
        const float g = sdz[vs];
        part += g * sc[sbase + e];
        if (w != 0.0f) atomicAdd(&dsc[sbase + e], w * g);
      }
    }
    for (int o = 16; o > 0; o >>= 1)
      part += __shfl_down_sync(0xffffffff, part, o);
    if (lane == 0) dqc[qbase + row] = part;
  }
}

}  // namespace

void carry_fwd_impl(at::Tensor sid, at::Tensor sc, at::Tensor qsid,
                    at::Tensor qc, at::Tensor out, int64_t n1v,
                    int64_t nv) {
  const int B = sid.size(0), Nk1 = sid.size(1), R = sid.size(2);
  const int c = qsid.size(1), kap = qsid.size(2);
  TORCH_CHECK(sid.dtype() == at::kInt && sc.dtype() == at::kFloat);
  TORCH_CHECK(qsid.dtype() == at::kLong && qc.dtype() == at::kFloat);
  TORCH_CHECK(out.dtype() == at::kFloat && out.size(2) == n1v);
  constexpr int T = 128;
  dim3 grid(c, B);
  const size_t smem = size_t(n1v) * 4;
  carry_fwd_kernel<T><<<grid, T, smem, at::cuda::getCurrentCUDAStream()>>>(
      sid.data_ptr<int>(), sc.data_ptr<float>(), qsid.data_ptr<long>(),
      qc.data_ptr<float>(), out.data_ptr<float>(),
      c, kap, R, Nk1, int(n1v), int(nv));
  C10_CUDA_CHECK(cudaGetLastError());
}

void carry_bwd_impl(at::Tensor sid, at::Tensor sc, at::Tensor qsid,
                    at::Tensor qc, at::Tensor dout, at::Tensor dqc,
                    at::Tensor dsc, int64_t n1v, int64_t nv) {
  const int B = sid.size(0), Nk1 = sid.size(1), R = sid.size(2);
  const int c = qsid.size(1), kap = qsid.size(2);
  constexpr int T = 128;
  dim3 grid(c, B);
  const size_t smem = size_t(n1v) * 4 + T * 4;
  carry_bwd_kernel<T><<<grid, T, smem, at::cuda::getCurrentCUDAStream()>>>(
      sid.data_ptr<int>(), sc.data_ptr<float>(), qsid.data_ptr<long>(),
      qc.data_ptr<float>(), dout.data_ptr<float>(),
      dqc.data_ptr<float>(), dsc.data_ptr<float>(), c, kap, R, Nk1,
      int(n1v), int(nv));
  C10_CUDA_CHECK(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("carry_fwd", &carry_fwd_impl, "kv_sparse carry read forward");
  m.def("carry_bwd", &carry_bwd_impl, "kv_sparse carry read backward");
}

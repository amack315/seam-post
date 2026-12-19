// The eviction dump's counted densify (kernels/evict_dense.py) as CUDA
// kernels: for token t with its first cnt[t] deposits (feature idx_k, value
// v_k) and the packed sign table (bit l of word w of row i = the sign of
// feature i at dim d = 32 w + l, 1 = negative),
//   forward   h[d]  = scale * sum_{k < cnt} (+-v_k)       in vhat's dtype
//   backward  dv[k] = scale * sum_d (+-dh[d])  for k < cnt, else 0
// with the sign applied by XOR-ing the bit into the float's sign bit, as
// densify.py's Triton kernels do.
//
// Forward: one CTA per token, a thread per table word (D / 32 threads):
// the CTA reads each deposit's whole row (D / 8 bytes, one coalesced load)
// and every thread keeps its 32 dims' sums in registers, summing the
// deposits in order (a fixed order: deterministic).
// Backward: the same thread layout with the token's dh for the thread's
// 32 dims in registers; for 32 deposits at a time each thread forms its
// 32 partial dot products, a warp reduce-scatter (31 shuffles) leaves
// lane j with deposit j's warp sum, and the warps' sums are added in warp
// order. Fixed orders throughout: deterministic.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cub/block/block_radix_sort.cuh>

namespace {

#ifndef DC_UNROLL
#define DC_UNROLL 2             // table words loaded ahead (forward)
#endif
#ifndef DC_BWD_PREFETCH
#define DC_BWD_PREFETCH 0       // the round's 32 words loaded first
#endif
constexpr int KCH = 128;        // deposits staged per chunk (forward)
constexpr unsigned SIGN = 0x80000000u;

__device__ __forceinline__ float tof(float x) { return x; }
__device__ __forceinline__ float tof(__nv_bfloat16 x) {
  return __bfloat162float(x);
}
template <typename T> __device__ __forceinline__ T fromf(float x);
template <> __device__ __forceinline__ float fromf<float>(float x) {
  return x;
}
template <> __device__ __forceinline__ __nv_bfloat16 fromf<__nv_bfloat16>(
    float x) {
  return __float2bfloat16(x);
}

template <typename T>
__global__ void dc_fwd_kernel(const int* __restrict__ idx,
                              const T* __restrict__ vh,
                              const int* __restrict__ cnt,
                              const int* __restrict__ code,
                              T* __restrict__ out, float scale, int K,
                              int NW) {
  __shared__ int si[KCH];
  __shared__ unsigned sv[KCH];
  const int w = threadIdx.x;               // table word
  const int64_t t = blockIdx.x;
  const int n = cnt[t];
  float acc[32];
#pragma unroll
  for (int l = 0; l < 32; l++) acc[l] = 0.0f;
  for (int k0 = 0; k0 < n; k0 += KCH) {
    const int nk = min(KCH, n - k0);
    __syncthreads();
    for (int j = w; j < nk; j += blockDim.x) {
      si[j] = idx[t * K + k0 + j];
      sv[j] = __float_as_uint(tof(vh[t * K + k0 + j]));
    }
    __syncthreads();
    int j = 0;
    for (; j + DC_UNROLL <= nk; j += DC_UNROLL) {
      unsigned wd[DC_UNROLL];
#pragma unroll
      for (int q = 0; q < DC_UNROLL; q++)
        wd[q] = unsigned(code[int64_t(si[j + q]) * NW + w]);
#pragma unroll
      for (int q = 0; q < DC_UNROLL; q++) {
        const unsigned vb = sv[j + q];
#pragma unroll
        for (int l = 0; l < 32; l++)
          acc[l] += __uint_as_float(vb ^ ((wd[q] << (31 - l)) & SIGN));
      }
    }
    for (; j < nk; j++) {
      const unsigned wd = unsigned(code[int64_t(si[j]) * NW + w]);
      const unsigned vb = sv[j];
#pragma unroll
      for (int l = 0; l < 32; l++)
        acc[l] += __uint_as_float(vb ^ ((wd << (31 - l)) & SIGN));
    }
  }
  T* o = out + t * int64_t(NW) * 32 + w * 32;
#pragma unroll
  for (int l = 0; l < 32; l++) o[l] = fromf<T>(acc[l] * scale);
}

template <typename T>
__global__ void dc_bwd_kernel(const int* __restrict__ idx,
                              const T* __restrict__ dh,
                              const int* __restrict__ cnt,
                              const int* __restrict__ code,
                              T* __restrict__ dv, float scale, int K,
                              int NW) {
  extern __shared__ float red[];           // [NW / 32][32]
  __shared__ int si[32];
  const int w = threadIdx.x, lane = w & 31, wi = w >> 5, nwarp = NW >> 5;
  const int64_t t = blockIdx.x;
  const int n = cnt[t];
  unsigned db[32];
  const T* hr = dh + t * int64_t(NW) * 32 + w * 32;
#pragma unroll
  for (int l = 0; l < 32; l++) db[l] = __float_as_uint(tof(hr[l]));
  for (int k0 = 0; k0 < n; k0 += 32) {
    const int nk = min(32, n - k0);
    __syncthreads();
    if (w < 32) si[w] = w < nk ? idx[t * K + k0 + w] : 0;
    __syncthreads();
    float v[32];
#if DC_BWD_PREFETCH
    unsigned wds[32];
#pragma unroll
    for (int j = 0; j < 32; j++)
      wds[j] = j < nk ? unsigned(code[int64_t(si[j]) * NW + w]) : 0u;
#endif
#pragma unroll
    for (int j = 0; j < 32; j++) {
      float a = 0.0f;
      if (j < nk) {
#if DC_BWD_PREFETCH
        const unsigned wd = wds[j];
#else
        const unsigned wd = unsigned(code[int64_t(si[j]) * NW + w]);
#endif
#pragma unroll
        for (int l = 0; l < 32; l++)
          a += __uint_as_float(db[l] ^ ((wd << (31 - l)) & SIGN));
      }
      v[j] = a;
    }
    // reduce-scatter over the warp: lane j ends with deposit j's sum
#pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
      const bool up = (lane & s) != 0;
#pragma unroll
      for (int j = 0; j < s; j++) {
        const float send = up ? v[j] : v[j + s];
        const float keep = up ? v[j + s] : v[j];
        v[j] = keep + __shfl_xor_sync(0xffffffffu, send, s);
      }
    }
    red[wi * 32 + lane] = v[0];
    __syncthreads();
    if (w < 32 && w < nk) {
      float a = 0.0f;
      for (int q = 0; q < nwarp; q++) a += red[q * 32 + w];
      dv[t * K + k0 + w] = fromf<T>(a * scale);
    }
  }
  for (int k = n + w; k < K; k += blockDim.x) dv[t * K + k] = fromf<T>(0.0f);
}

// The eviction densify's per-token order (evict_dense._select): the slots
// sorted by the 16-bit key (|bf16 value| bits, clamped below 0x7FFF, + 1
// on evicted slots) descending, equal keys in slot order (a stable sort),
// the first kp positions out. One CTA per token, the whole row in one
// block radix sort (16-bit keys in SEL_BITS-bit passes).
constexpr int ST = 256, SI = 24;          // W <= 6,144
#ifndef SEL_BITS
#define SEL_BITS 4
#endif
using SelSort = cub::BlockRadixSort<unsigned short, ST, SI, short, SEL_BITS>;

__global__ __launch_bounds__(ST) void ev_select_kernel(
    const unsigned short* __restrict__ ec, const bool* __restrict__ gone,
    int64_t* __restrict__ sel, int W, int kp) {
  __shared__ typename SelSort::TempStorage tmp;
  const int64_t t = blockIdx.x;
  unsigned short key[SI];
  short ix[SI];
#pragma unroll
  for (int j = 0; j < SI; j++) {
    const int i = threadIdx.x * SI + j;
    if (i < W) {
      unsigned short mag = ec[t * W + i] & 0x7FFF;
      if (mag > 0x7FFE) mag = 0x7FFE;
      key[j] = mag + (gone[t * W + i] ? 1 : 0);
    } else {
      key[j] = 0;          // padding: after every real slot of key 0
    }
    ix[j] = short(i);
  }
  SelSort(tmp).SortDescending(key, ix, 0, 16);
#pragma unroll
  for (int j = 0; j < SI; j++) {
    const int r = threadIdx.x * SI + j;
    if (r < kp) sel[t * kp + r] = ix[j];
  }
}

void chk(const at::Tensor& idx, const at::Tensor& code, const at::Tensor& cnt) {
  TORCH_CHECK(idx.is_cuda() && idx.dim() == 3 && idx.is_contiguous() &&
              idx.scalar_type() == at::kInt);
  TORCH_CHECK(code.scalar_type() == at::kInt && code.is_contiguous() &&
              code.dim() == 2 && code.size(1) % 32 == 0 &&
              code.size(1) <= 1024);
  TORCH_CHECK(cnt.scalar_type() == at::kInt && cnt.is_contiguous() &&
              cnt.numel() == idx.size(0) * idx.size(1));
}

}  // namespace

at::Tensor dc_fwd(at::Tensor idx, at::Tensor vh, at::Tensor cnt,
                  at::Tensor code, double scale) {
  chk(idx, code, cnt);
  TORCH_CHECK(vh.sizes() == idx.sizes() && vh.is_contiguous());
  const int B = idx.size(0), T_ = idx.size(1), K = idx.size(2);
  const int NW = code.size(1);
  auto out = at::empty({B, T_, int64_t(NW) * 32}, vh.options());
  if (B * T_ == 0) return out;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (vh.scalar_type() == at::kFloat)
    dc_fwd_kernel<float><<<B * T_, NW, 0, stream>>>(
        idx.data_ptr<int>(), vh.data_ptr<float>(), cnt.data_ptr<int>(),
        code.data_ptr<int>(), out.data_ptr<float>(), float(scale), K, NW);
  else
    dc_fwd_kernel<__nv_bfloat16><<<B * T_, NW, 0, stream>>>(
        idx.data_ptr<int>(),
        reinterpret_cast<const __nv_bfloat16*>(vh.data_ptr()),
        cnt.data_ptr<int>(), code.data_ptr<int>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), float(scale), K,
        NW);
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

at::Tensor dc_bwd(at::Tensor idx, at::Tensor dh, at::Tensor cnt,
                  at::Tensor code, double scale) {
  chk(idx, code, cnt);
  const int B = idx.size(0), T_ = idx.size(1), K = idx.size(2);
  const int NW = code.size(1);
  TORCH_CHECK(dh.is_contiguous() && dh.size(-1) == int64_t(NW) * 32 &&
              dh.numel() == int64_t(B) * T_ * NW * 32);
  auto dv = at::empty({B, T_, K}, dh.options());
  if (B * T_ == 0) return dv;
  auto stream = at::cuda::getCurrentCUDAStream();
  const size_t sm = size_t(NW / 32) * 32 * sizeof(float);
  if (dh.scalar_type() == at::kFloat)
    dc_bwd_kernel<float><<<B * T_, NW, sm, stream>>>(
        idx.data_ptr<int>(), dh.data_ptr<float>(), cnt.data_ptr<int>(),
        code.data_ptr<int>(), dv.data_ptr<float>(), float(scale), K, NW);
  else
    dc_bwd_kernel<__nv_bfloat16><<<B * T_, NW, sm, stream>>>(
        idx.data_ptr<int>(),
        reinterpret_cast<const __nv_bfloat16*>(dh.data_ptr()),
        cnt.data_ptr<int>(), code.data_ptr<int>(),
        reinterpret_cast<__nv_bfloat16*>(dv.data_ptr()), float(scale), K,
        NW);
  C10_CUDA_CHECK(cudaGetLastError());
  return dv;
}

// ec [B, T, W] bf16, gone [B, T, W] bool -> sel [B, T, kp] int64
at::Tensor ev_select(at::Tensor ec, at::Tensor gone, int64_t kp) {
  TORCH_CHECK(ec.is_cuda() && ec.scalar_type() == at::kBFloat16 &&
              ec.is_contiguous() && gone.scalar_type() == at::kBool &&
              gone.is_contiguous() && gone.sizes() == ec.sizes());
  const int W = ec.size(-1);
  TORCH_CHECK(W <= ST * SI && kp >= 1 && kp <= W, "ev_select: W <= 6144");
  const int64_t N = ec.numel() / W;
  auto sizes = ec.sizes().vec();
  sizes.back() = kp;
  auto sel = at::empty(sizes, ec.options().dtype(at::kLong));
  if (N == 0) return sel;
  auto stream = at::cuda::getCurrentCUDAStream();
  ev_select_kernel<<<unsigned(N), ST, 0, stream>>>(
      reinterpret_cast<const unsigned short*>(ec.data_ptr()),
      gone.data_ptr<bool>(), sel.data_ptr<int64_t>(), W, int(kp));
  C10_CUDA_CHECK(cudaGetLastError());
  return sel;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ev_select", &ev_select, "eviction densify's per-token order");
  m.def("dc_fwd", &dc_fwd, "counted densify forward");
  m.def("dc_bwd", &dc_bwd, "counted densify backward");
}

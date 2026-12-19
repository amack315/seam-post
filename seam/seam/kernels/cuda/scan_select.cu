// The channel scan's value selection in one kernel per token
// (kv_chan_cuda.KvChanScanOutFn): the selection key sum_g |Z[t, g, v]|, the
// KV largest of it (ties to the lowest slots, emitted in slot order:
// row_topk's rule, topk_select.cuh) and the selected scores zz[t, g, i] =
// Z[t, g, vsel[t, i]].
//
// It reads only the value slots IN USE: Z [B, T, G, Nv] is zero from
// nused(chunk, sequence) on (slots are numbered in first-write order, and
// the read writes exact zeros there), so the key is +0 there and, with ties
// going to the lowest slot, the selection over all Nv slots is the
// selection over the first max(nused, KV) of them. On text a few steps
// into training ~450 (first chunk) / ~750 (second) of the 4,096 slots are
// in use. The stages this replaces read all of Z for the key (302 MB per
// layer in bf16 at 8 sequences, 0.12 ms), wrote and re-read a [B, T, Nv]
// key block (134 MB, 0.09 ms in row_topk) and gathered zz; with it the
// read (kv_chan.cu chunk_read, zmin) also stops writing zeros past
// max(nused, KV).
//
// The key is summed in channel order from +0 in fp32, as
// heads.abs_sum_channels; key16 rounds it to bf16 before the selection, as
// that stage's bf16 output did. Deterministic.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cstdlib>

#include "topk_select.cuh"

namespace {

constexpr int THREADS = 256;

__device__ __forceinline__ float zf(float x) { return x; }
__device__ __forceinline__ float zf(__nv_bfloat16 x) {
  return __bfloat162float(x);
}

template <typename T>
__global__ __launch_bounds__(THREADS) void scan_select_kernel(
    const T* __restrict__ Z,            // [B, Tt, G, Nv]
    const int* __restrict__ nused,      // [nc, B]
    int64_t* __restrict__ vsel,         // [B, Tt, KV]
    T* __restrict__ zz,                 // [B, Tt, G, KV]
    int Tt, int C, int B, int G, int Nv, int KV, int key16,
    // wide (bf16 rows on 8-byte boundaries): a thread reads 4 slots of a
    // channel per load. One slot per load was G loads in a row per slot a
    // thread owns (2 to 4 slots at 256 threads); a block's time is its
    // threads' dependent loads (kv_chan.cu chunk_read_kernel, W). The same
    // sums and keys.
    int wide) {
  extern __shared__ unsigned su[];           // [Nv] row keys
  __shared__ seam_topk::Scratch<THREADS> sc;
  const int tid = threadIdx.x;
  const size_t row = blockIdx.x;
  const int b = int(row / Tt), t = int(row % Tt);
  const int bound = min(Nv, nused[(t / C) * B + b]);
  const int W = max(bound, KV);              // the rest of the row is +0
  const T* zr = Z + row * G * Nv;
  unsigned m = 0;
  if (wide && sizeof(T) == 2) {
    for (int q = tid; q < ((W + 3) >> 2); q += THREADS) {
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int g = 0; g < G; g++) {
        const uint2 v =
            reinterpret_cast<const uint2*>(zr + size_t(g) * Nv)[q];
        // a bf16 is the high half of its fp32
        acc[0] = __fadd_rn(acc[0], fabsf(__uint_as_float(v.x << 16)));
        acc[1] = __fadd_rn(acc[1],
                           fabsf(__uint_as_float(v.x & 0xffff0000u)));
        acc[2] = __fadd_rn(acc[2], fabsf(__uint_as_float(v.y << 16)));
        acc[3] = __fadd_rn(acc[3],
                           fabsf(__uint_as_float(v.y & 0xffff0000u)));
      }
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int i = 4 * q + e;
        if (i < W) {
          const float a = i < bound ? acc[e] : 0.0f;
          su[i] = key16 ? seam_topk::ord_key(__float2bfloat16(a))
                        : seam_topk::ord_key(a);
        }
      }
    }
    __syncthreads();
    // the thread's maximum over the slots tid, tid + THREADS, ... (the
    // selection's candidate bound is tightest when the large keys, which
    // sit in neighbouring slots, are spread over the threads)
    for (int i = tid; i < W; i += THREADS) m = max(m, su[i]);
  } else {
    for (int i = tid; i < W; i += THREADS) {
      float acc = 0.0f;
      if (i < bound)
        for (int g = 0; g < G; g++)
          acc = __fadd_rn(acc, fabsf(zf(zr[size_t(g) * Nv + i])));
      const unsigned u = key16 ? seam_topk::ord_key(__float2bfloat16(acc))
                               : seam_topk::ord_key(acc);
      su[i] = u;
      m = max(m, u);
    }
  }
  int64_t* sel = vsel + row * KV;
  seam_topk::block_topk<THREADS, int64_t, 0>(su, W, KV, m, sel, sc);
  __syncthreads();
  for (int x = tid; x < G * KV; x += THREADS) {
    const int g = x / KV, i = x - g * KV;
    zz[(row * G + g) * KV + i] = zr[size_t(g) * Nv + sel[i]];
  }
}

}  // namespace

std::vector<at::Tensor> scan_select(at::Tensor Z, at::Tensor nused,
                                    int64_t KV, int64_t C, bool key16) {
  TORCH_CHECK(Z.is_cuda() && Z.dim() == 4 && Z.is_contiguous()
              && nused.is_cuda() && nused.is_contiguous()
              && nused.scalar_type() == at::kInt && nused.dim() == 2,
              "scan_select: Z [B, T, G, Nv], nused int32 [nc, B]");
  const int B = Z.size(0), Tt = Z.size(1), G = Z.size(2), Nv = Z.size(3);
  TORCH_CHECK(nused.size(1) == B && nused.size(0) * C == Tt && KV >= 1
              && KV <= THREADS && KV <= Nv && Nv <= 8192,
              "scan_select: shapes");
  auto vsel = at::empty({B, Tt, KV}, Z.options().dtype(at::kLong));
  auto zz = at::empty({B, Tt, G, KV}, Z.options());
  const size_t N = size_t(B) * Tt;
  if (N == 0) return {vsel, zz};
  const size_t sm = size_t(Nv) * 4;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (Z.scalar_type() == at::kFloat) {
    auto f = scan_select_kernel<float>;
    if (sm > 40 * 1024)
      cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           int(sm));
    f<<<unsigned(N), THREADS, sm, stream>>>(
        Z.data_ptr<float>(), nused.data_ptr<int>(), vsel.data_ptr<int64_t>(),
        zz.data_ptr<float>(), Tt, int(C), B, G, Nv, int(KV), int(key16), 0);
  } else {
    TORCH_CHECK(Z.scalar_type() == at::kBFloat16, "scan_select: fp32 / bf16");
    auto f = scan_select_kernel<__nv_bfloat16>;
    if (sm > 40 * 1024)
      cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           int(sm));
    // 8-byte loads of 4 bf16: every channel row on an 8-byte boundary
    const int wide = !getenv("SEAM_SCAN_SELECT_NARROW") && (Nv & 3) == 0
        && (reinterpret_cast<uintptr_t>(Z.data_ptr()) & 7) == 0;
    f<<<unsigned(N), THREADS, sm, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(Z.data_ptr()),
        nused.data_ptr<int>(), vsel.data_ptr<int64_t>(),
        reinterpret_cast<__nv_bfloat16*>(zz.data_ptr()), Tt, int(C), B, G,
        Nv, int(KV), int(key16), wide);
  }
  C10_CUDA_CHECK(cudaGetLastError());
  return {vsel, zz};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("scan_select", &scan_select,
        "the scan's value selection and selected scores, used slots only");
}

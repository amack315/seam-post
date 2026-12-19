// gated_bottleneck_mlp._nominate_t (the W_Q / qk weighted-reservoir
// nomination) as a CUDA kernel: one warp per token, lane k = pool entry k
// (K = 32), its P reservoir candidates in shared memory.
//
// The reservoir must come out BIT FOR BIT as the Triton kernel's (the
// draws decide which candidates win), so every float operation is the one
// Triton lowers to (read from its PTX):
//   ssq   lane l holds v_l; a = v*v; s = fma(v, v, shfl16(a)); then
//         s += shfl8, 4, 2, 1 (the butterfly of tl.sum)
//   r     div.full(1, sqrt.approx.ftz(max(div.full(s, K), 1e-30) + eps))
//   xi    (v * r) * gain
//   u     fma(float(h mod 2^24), 2^-24, 2^-25), 1e-7 where <= 0
//   e     -logf(u), libdevice's __nv_logf polynomial (ftz)
//   key   div.full(|d * xi|, e)
// and the integer hash in the same widths (two int32 products that wrap,
// the rest int64).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace {

constexpr int WARPS = 4;
constexpr int PMAX = 32;

__device__ __forceinline__ float div_full(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ float sqrt_approx_ftz(float a) {
  float r;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
__device__ __forceinline__ float fma_ftz(float a, float b, float c) {
  float r;
  asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
  return r;
}

// libdevice __nv_logf as Triton's build lowers it (finite u > 0)
__device__ __forceinline__ float nv_logf(float u) {
  const bool den = u < 1.17549435e-38f;
  const float x = den ? __fmul_rn(u, 8388608.0f) : u;
  const float eb = den ? -23.0f : 0.0f;
  const int xi = __float_as_int(x);
  const int t = (xi - 1059760811) & int(0xFF800000u);
  const float m = __int_as_float(xi - t);
  const float ex = fma_ftz(float(t), 1.1920929e-7f, eb);
  const float f = __fadd_rn(m, -1.0f);
  float p = fma_ftz(__int_as_float(0xBE055027), f, __int_as_float(0x3E1039F6));
  p = fma_ftz(p, f, __int_as_float(0xBDF8CDCC));
  p = fma_ftz(p, f, __int_as_float(0x3E0F2955));
  p = fma_ftz(p, f, __int_as_float(0xBE2AD8B9));
  p = fma_ftz(p, f, __int_as_float(0x3E4CED0B));
  p = fma_ftz(p, f, __int_as_float(0xBE7FFF22));
  p = fma_ftz(p, f, __int_as_float(0x3EAAAA78));
  p = fma_ftz(p, f, __int_as_float(0xBF000000));
  const float q = __fmul_rn(f, p);
  const float l = fma_ftz(q, f, f);
  float r = fma_ftz(ex, __int_as_float(0x3F317218), l);
  if (unsigned(xi) >= 0x7F800000u)
    r = fma_ftz(x, __int_as_float(0x7F800000), __int_as_float(0x7F800000));
  return r;
}

__global__ __launch_bounds__(WARPS * 32) void nominate_kernel(
    const int* __restrict__ idx, const float* __restrict__ val,
    const float* __restrict__ gain, const int* __restrict__ oi,
    const float* __restrict__ ddg, unsigned long long* __restrict__ res,
    float eps, int seed, int N, int KO, int P, int PD) {
  __shared__ unsigned long long best[WARPS][32][PMAX + 1];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int n = blockIdx.x * WARPS + w;
  if (n >= N) return;
  for (int s = 0; s < P; s++) best[w][lane][s] = 0ull;
  // r: the butterfly of tl.sum over the 32 lanes
  const float v = val[int64_t(n) * 32 + lane];
  const float a0 = __fmul_rn(v, v);
  float s = __fmaf_rn(v, v, __shfl_xor_sync(0xffffffffu, a0, 16));
  s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 8));
  s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 4));
  s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 2));
  s = __fadd_rn(s, __shfl_xor_sync(0xffffffffu, s, 1));
  const float r = div_full(
      1.0f, sqrt_approx_ftz(__fadd_rn(fmaxf(div_full(s, 32.0f), 1e-30f),
                                      eps)));
  // NOTE: the butterfly's first step rounds a different product on each
  // lane (fma(v_l, v_l, a_{l^16})), so the lanes' totals, and r, can
  // differ in the last bit. Triton's tile gives the candidate (k, slot p)
  // to lane p of warp k % 4 and computes xi_k there with THAT lane's r:
  // the draw for slot p uses r of lane p (below, by a shuffle).
  const int64_t row = idx[int64_t(n) * 32 + lane];
  const float gk = gain[row];
  // the token's targets, one per lane, broadcast by shuffles
  const int jl = lane < PD ? oi[int64_t(n) * KO + lane] : 0;
  const float dl = lane < PD ? ddg[int64_t(n) * KO + lane] : 0.0f;
  const int64_t hbase = int64_t(lane) * 2654435761ll +
                        int64_t(int(unsigned(seed) * 805459861u)) +
                        int64_t(int(unsigned(n) * 2097593u));
  for (int t = 0; t < PD; t++) {
    const int j = __shfl_sync(0xffffffffu, jl, t);
    const float d = __shfl_sync(0xffffffffu, dl, t);
    if (!(d != 0.0f)) continue;
    const int slot = int(((int64_t(j) * 2654435761ll) & 0x7FFFFFFFll) % P);
    const float rs = __shfl_sync(0xffffffffu, r, slot);
    const float xi = __fmul_rn(__fmul_rn(v, rs), gk);
    const float g = __fmul_rn(d, xi);
    const float wv = fabsf(g);
    int64_t h = hbase + int64_t(j) * 40503;
    h = (h ^ (h >> 16)) * 73244475ll;
    h = h ^ (h >> 16);
    float u = __fmaf_rn(float(h % 16777216ll), 5.9604645e-08f,
                        2.9802322e-08f);
    if (u <= 0.0f) u = 1e-7f;
    const float e = -nv_logf(u);
    const float key = div_full(wv, e);
    unsigned long long pack =
        (static_cast<unsigned long long>(__float_as_uint(key)) << 31) |
        (static_cast<unsigned long long>(g < 0.0f ? 1 : 0) << 30) |
        static_cast<unsigned long long>(int64_t(j));
    if (!(wv > 0.0f)) pack = 0ull;
    if (pack > best[w][lane][slot]) best[w][lane][slot] = pack;
  }
  unsigned long long* rr = res + row * P;
  for (int sl = 0; sl < P; sl++) {
    const unsigned long long b = best[w][lane][sl];
    if (b > 0ull && b > rr[sl]) atomicMax(&rr[sl], b);
  }
}

}  // namespace

void nominate_cuda(at::Tensor idx, at::Tensor val, at::Tensor gain,
                   at::Tensor oi, at::Tensor ddg, at::Tensor res, double eps,
                   int64_t seed) {
  TORCH_CHECK(idx.is_cuda() && idx.scalar_type() == at::kInt &&
              idx.is_contiguous() && idx.dim() == 2 && idx.size(1) == 32);
  TORCH_CHECK(val.scalar_type() == at::kFloat && val.is_contiguous() &&
              gain.scalar_type() == at::kFloat && gain.is_contiguous() &&
              oi.scalar_type() == at::kInt && oi.is_contiguous() &&
              ddg.scalar_type() == at::kFloat && ddg.is_contiguous() &&
              res.scalar_type() == at::kLong && res.is_contiguous());
  const int N = idx.size(0), KO = oi.size(1), P = res.size(1);
  TORCH_CHECK(P == 32 && KO <= 32 && seed >= INT32_MIN &&
              seed <= INT32_MAX);
  if (N == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  nominate_kernel<<<(N + WARPS - 1) / WARPS, WARPS * 32, 0, stream>>>(
      idx.data_ptr<int>(), val.data_ptr<float>(), gain.data_ptr<float>(),
      oi.data_ptr<int>(), ddg.data_ptr<float>(),
      reinterpret_cast<unsigned long long*>(res.data_ptr<int64_t>()),
      float(eps), int(seed), N, KO, P, KO);
  C10_CUDA_CHECK(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("nominate", &nominate_cuda, "W_Q / qk reservoir nomination");
}

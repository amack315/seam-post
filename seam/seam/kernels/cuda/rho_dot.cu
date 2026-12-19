// The hashed decay rate fused (kernels/rho_fused.py): for every token t,
//   x_t   = <h_t, w> + b                  (fp32, a fixed order)
//   rho_t = max(exp(-softplus(x_t)), lo)  (stream_ops rho_fwd's formula)
// and its backward: dx_t from stream_ops rho_bwd's formula, dh_t = dx_t * w
// (in h's dtype), dw = sum_t dx_t h_t and db = sum_t dx_t, both as
// per-block partials over a block's tokens in order, then one at::sum in
// block order (deterministic).
//
// One warp per token: lane l takes d = l, l + 32, ... in order, then a
// butterfly over the lanes.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

namespace {

constexpr int WARPS = 8;     // tokens per block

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

template <typename T, typename W>
__global__ void rho_dot_fwd_kernel(const T* __restrict__ h,
                                   const W* __restrict__ w,
                                   const float* __restrict__ b,
                                   float* __restrict__ xo,
                                   float* __restrict__ rho, float lo,
                                   int64_t N, int D) {
  const int lane = threadIdx.x & 31;
  const int64_t t = int64_t(blockIdx.x) * WARPS + (threadIdx.x >> 5);
  if (t >= N) return;
  const T* hr = h + t * D;
  float a = 0.0f;
  for (int d = lane; d < D; d += 32) a = fmaf(tof(hr[d]), tof(w[d]), a);
  for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
  if (lane == 0) {
    const float x = a + b[0];
    const float sp = x > 20.f ? x : log1pf(expf(x));
    xo[t] = x;
    rho[t] = fmaxf(expf(-sp), lo);
  }
}

template <typename T, typename W>
__global__ void rho_dot_bwd_kernel(const T* __restrict__ h,
                                   const W* __restrict__ w,
                                   const float* __restrict__ xi,
                                   const float* __restrict__ dout,
                                   T* __restrict__ dh,
                                   float* __restrict__ dxo,
                                   float* __restrict__ dwp, float lo,
                                   int64_t N, int D) {
  __shared__ float sdx[WARPS];
  const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
  const int64_t t0 = int64_t(blockIdx.x) * WARPS;
  const int64_t t = t0 + wi;
  if (lane == 0) {
    float dx = 0.0f;
    if (t < N) {
      const float a = xi[t];
      const float ez = expf(a);
      const float sp = a > 20.f ? a : log1pf(ez);
      const float e = expf(-sp);
      const float d = e > lo ? dout[t] : 0.f;
      const float g = -__fmul_rn(d, e);
      dx = a > 20.f ? g : __fmul_rn(g, ez) / __fadd_rn(ez, 1.f);
      dxo[t] = dx;
    }
    sdx[wi] = dx;
  }
  __syncthreads();
  if (t < N) {
    const float dx = sdx[wi];
    for (int d = lane; d < D; d += 32)
      dh[t * D + d] = fromf<T>(dx * tof(w[d]));
  }
  // dw partial of this block: its tokens in order
  for (int d = threadIdx.x; d < D; d += WARPS * 32) {
    float a = 0.0f;
    for (int k = 0; k < WARPS; k++) {
      const int64_t tk = t0 + k;
      if (tk < N) a = fmaf(sdx[k], tof(h[tk * D + d]), a);
    }
    dwp[int64_t(blockIdx.x) * D + d] = a;
  }
}

template <typename F>
void dispatch(const at::Tensor& h, const at::Tensor& w, F f) {
  const bool hb = h.scalar_type() == at::kBFloat16;
  const bool wb = w.scalar_type() == at::kBFloat16;
  if (hb && wb) f(__nv_bfloat16(), __nv_bfloat16());
  else if (hb) f(__nv_bfloat16(), float());
  else if (wb) f(float(), __nv_bfloat16());
  else f(float(), float());
}

void check(const at::Tensor& h, const at::Tensor& w) {
  TORCH_CHECK(h.is_cuda() && h.dim() == 2 && h.is_contiguous() &&
              (h.scalar_type() == at::kFloat ||
               h.scalar_type() == at::kBFloat16));
  TORCH_CHECK(w.is_cuda() && w.dim() == 1 && w.is_contiguous() &&
              w.numel() == h.size(1) &&
              (w.scalar_type() == at::kFloat ||
               w.scalar_type() == at::kBFloat16));
}

}  // namespace

// h [N, D], w [D], b [1] fp32 -> {x [N], rho [N]} fp32
std::vector<at::Tensor> rho_dot_fwd(at::Tensor h, at::Tensor w, at::Tensor b,
                                    double lo) {
  check(h, w);
  TORCH_CHECK(b.scalar_type() == at::kFloat && b.numel() == 1 && b.is_cuda());
  const int64_t N = h.size(0);
  const int D = int(h.size(1));
  auto x = at::empty({N}, h.options().dtype(at::kFloat));
  auto rho = at::empty_like(x);
  if (N == 0) return {x, rho};
  auto stream = at::cuda::getCurrentCUDAStream();
  const unsigned nb = unsigned((N + WARPS - 1) / WARPS);
  auto bc = b.contiguous();
  dispatch(h, w, [&](auto ht, auto wt) {
    using T = decltype(ht);
    using W = decltype(wt);
    rho_dot_fwd_kernel<T, W><<<nb, WARPS * 32, 0, stream>>>(
        reinterpret_cast<const T*>(h.data_ptr()),
        reinterpret_cast<const W*>(w.data_ptr()), bc.data_ptr<float>(),
        x.data_ptr<float>(), rho.data_ptr<float>(), float(lo), N, D);
  });
  C10_CUDA_CHECK(cudaGetLastError());
  return {x, rho};
}

// -> {dh [N, D] (h's dtype), dw [D] fp32, db [] fp32}
std::vector<at::Tensor> rho_dot_bwd(at::Tensor h, at::Tensor w, at::Tensor x,
                                    at::Tensor dout, double lo) {
  check(h, w);
  TORCH_CHECK(x.scalar_type() == at::kFloat && x.is_contiguous() &&
              dout.scalar_type() == at::kFloat && dout.is_contiguous() &&
              x.numel() == h.size(0) && dout.numel() == h.size(0));
  const int64_t N = h.size(0);
  const int D = int(h.size(1));
  auto dh = at::empty_like(h);
  auto dx = at::empty({N}, h.options().dtype(at::kFloat));
  const int64_t nb = (N + WARPS - 1) / WARPS;
  auto dwp = at::empty({std::max<int64_t>(nb, 1), D},
                       h.options().dtype(at::kFloat));
  if (N == 0) return {dh, at::zeros({D}, dwp.options()),
                      at::zeros({}, dwp.options())};
  auto stream = at::cuda::getCurrentCUDAStream();
  dispatch(h, w, [&](auto ht, auto wt) {
    using T = decltype(ht);
    using W = decltype(wt);
    rho_dot_bwd_kernel<T, W><<<unsigned(nb), WARPS * 32, 0, stream>>>(
        reinterpret_cast<const T*>(h.data_ptr()),
        reinterpret_cast<const W*>(w.data_ptr()), x.data_ptr<float>(),
        dout.data_ptr<float>(), reinterpret_cast<T*>(dh.data_ptr()),
        dx.data_ptr<float>(), dwp.data_ptr<float>(), float(lo), N, D);
  });
  C10_CUDA_CHECK(cudaGetLastError());
  return {dh, dwp.sum(0), dx.sum()};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rho_dot_fwd", &rho_dot_fwd, "hashed decay rate forward");
  m.def("rho_dot_bwd", &rho_dot_bwd, "hashed decay rate backward");
}

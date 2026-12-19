// One merge site's eviction-dump deposit (reference/block._evict_deposit
// under cfg.evict_fused) in one launch each way (kernels/evict_dense.py):
//   gone = idx_old's feature absent from idx_new (stream_ops evict's
//          binary search), dep = (val_old * gone) * alpha[site], with
//          alpha[site] rounded to val's dtype and the product rounded to it
//          (the chain: stream_ops.evicted_values_mask, then
//          `* evict_alpha[site].to(val.dtype)`).
// Backward: dval = (dout * alpha) * gone in val's dtype, as the chain's
// two products; d alpha[site] = sum over the elements of (dout * ev)
// rounded to val's dtype per element (the chain's product), summed in fp32
// per block in index order and over the blocks by one at::sum, rounded to
// val's dtype (the chain's sum dtype) and added at [site] of a zero
// gradient of alpha's shape: equal to the chain's at fp32 rounding.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

namespace {

constexpr int TB = 256;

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
__global__ void dep_fwd_kernel(const int* io, const T* vo, const int* inew,
                               const float* alpha, int site, T* out,
                               bool* gone, int Ko, int Kn, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int* r = inew + (i / Ko) * Kn;
  const int id = io[i];
  int lo = 0, hi = Kn;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (r[mid] < id) lo = mid + 1;
    else hi = mid;
  }
  if (lo > Kn - 1) lo = Kn - 1;
  const bool g = r[lo] != id;
  gone[i] = g;
  const T ev = fromf<T>(__fmul_rn(tof(vo[i]), g ? 1.f : 0.f));
  const float a = tof(fromf<T>(alpha[site]));
  out[i] = fromf<T>(__fmul_rn(tof(ev), a));
}

template <typename T>
__global__ void dep_bwd_kernel(const T* dout, const T* vo, const bool* gone,
                               const float* alpha, int site, T* dval,
                               float* part, int64_t n) {
  __shared__ float red[TB];
  const int64_t i = int64_t(blockIdx.x) * TB + threadIdx.x;
  float p = 0.0f;
  if (i < n) {
    const bool g = gone[i];
    const float a = tof(fromf<T>(alpha[site]));
    const T dev = fromf<T>(__fmul_rn(tof(dout[i]), a));
    dval[i] = fromf<T>(__fmul_rn(tof(dev), g ? 1.f : 0.f));
    const T ev = fromf<T>(__fmul_rn(tof(vo[i]), g ? 1.f : 0.f));
    p = tof(fromf<T>(__fmul_rn(tof(dout[i]), tof(ev))));
  }
  red[threadIdx.x] = p;
  __syncthreads();
  for (int s = TB / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) part[blockIdx.x] = red[0];
}

void chk(const at::Tensor& io, const at::Tensor& vo) {
  TORCH_CHECK(io.is_cuda() && io.scalar_type() == at::kInt &&
              io.is_contiguous() && vo.is_contiguous() &&
              io.sizes() == vo.sizes() &&
              (vo.scalar_type() == at::kFloat ||
               vo.scalar_type() == at::kBFloat16));
}

}  // namespace

// -> {dep (val's dtype), gone (bool)}
std::vector<at::Tensor> dep_fwd(at::Tensor io, at::Tensor vo, at::Tensor inew,
                                at::Tensor alpha, int64_t site) {
  chk(io, vo);
  TORCH_CHECK(inew.scalar_type() == at::kInt && inew.is_contiguous() &&
              alpha.scalar_type() == at::kFloat && alpha.is_contiguous());
  const int Ko = io.size(-1), Kn = inew.size(-1);
  const int64_t n = io.numel();
  auto out = at::empty_like(vo);
  auto gone = at::empty(vo.sizes(), vo.options().dtype(at::kBool));
  if (n == 0) return {out, gone};
  auto stream = at::cuda::getCurrentCUDAStream();
  const unsigned nb = unsigned((n + TB - 1) / TB);
  if (vo.scalar_type() == at::kFloat)
    dep_fwd_kernel<float><<<nb, TB, 0, stream>>>(
        io.data_ptr<int>(), vo.data_ptr<float>(), inew.data_ptr<int>(),
        alpha.data_ptr<float>(), int(site), out.data_ptr<float>(),
        gone.data_ptr<bool>(), Ko, Kn, n);
  else
    dep_fwd_kernel<__nv_bfloat16><<<nb, TB, 0, stream>>>(
        io.data_ptr<int>(),
        reinterpret_cast<const __nv_bfloat16*>(vo.data_ptr()),
        inew.data_ptr<int>(), alpha.data_ptr<float>(), int(site),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        gone.data_ptr<bool>(), Ko, Kn, n);
  C10_CUDA_CHECK(cudaGetLastError());
  return {out, gone};
}

// -> {dval (val's dtype), dalpha (alpha's shape, fp32)}
std::vector<at::Tensor> dep_bwd(at::Tensor dout, at::Tensor vo,
                                at::Tensor gone, at::Tensor alpha,
                                int64_t site) {
  TORCH_CHECK(dout.is_contiguous() && dout.scalar_type() == vo.scalar_type()
              && dout.sizes() == vo.sizes() && gone.is_contiguous());
  const int64_t n = vo.numel();
  auto dval = at::empty_like(vo);
  auto dalpha = at::zeros_like(alpha);
  if (n == 0) return {dval, dalpha};
  const int64_t nb = (n + TB - 1) / TB;
  auto part = at::empty({nb}, vo.options().dtype(at::kFloat));
  auto stream = at::cuda::getCurrentCUDAStream();
  if (vo.scalar_type() == at::kFloat)
    dep_bwd_kernel<float><<<unsigned(nb), TB, 0, stream>>>(
        dout.data_ptr<float>(), vo.data_ptr<float>(), gone.data_ptr<bool>(),
        alpha.data_ptr<float>(), int(site), dval.data_ptr<float>(),
        part.data_ptr<float>(), n);
  else
    dep_bwd_kernel<__nv_bfloat16><<<unsigned(nb), TB, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(dout.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(vo.data_ptr()),
        gone.data_ptr<bool>(), alpha.data_ptr<float>(), int(site),
        reinterpret_cast<__nv_bfloat16*>(dval.data_ptr()),
        part.data_ptr<float>(), n);
  C10_CUDA_CHECK(cudaGetLastError());
  // the chain sums in val's dtype: round the total to it
  dalpha.select(0, site).copy_(part.sum().to(vo.scalar_type()));
  return {dval, dalpha};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dep_fwd", &dep_fwd, "one site's eviction deposit");
  m.def("dep_bwd", &dep_bwd, "one site's eviction deposit, backward");
}

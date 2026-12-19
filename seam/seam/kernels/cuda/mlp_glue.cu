// The elementwise chains around the sparse MLP site's kernels
// (seam/kernels/gated_sparse_mlp.py) as five small kernels. The site's
// forward spent ~10 torch launches and its backward ~45 on per-token
// normalization, the output mix, the residual routing, gelu' and the
// rmsnorm backward: per micro-batch of 24 layers ~1,300 launches around a
// dozen real kernels.
//
// FORWARD (bit-identical to the torch chain; each value is formed by the
// same fp32 operations in the same order, with __fmul_rn / __fadd_rn so the
// compiler cannot contract a multiply-add):
//   mlp_pre   r = rsqrt(max(msq, 1e-30) + eps), x_hat = (val * r) * gain[idx]
//             (msq = mean(val^2) stays a torch reduction: its summation
//             order is torch's)
//   mlp_post  y = res + p * (gp + gam * z)        (gate)
//             y = (res + gp * p) + gam * z        (no gate)
// BACKWARD (d p, d z and du feed the rewiring evidence and are
// bit-identical to the torch chain; the gradients agree at fp32 rounding,
// their sums taken in fp64):
//   mlp_bwd_pre   per token: d p, d z, the residual passthrough (each input
//                 feature's slot in the ascending output list, by binary
//                 search) and the token's terms of d gamma_p / d gamma
//   gelu_grad_mul du = dh * gelu'(u)
//   mlp_bwd_post  rmsnorm backward of the gate path's d x_hat, the three
//                 d val terms added, d gain scattered with atomics (as
//                 torch's scatter_add_ does)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace {

__global__ void mlp_pre_kernel(const float* __restrict__ val,   // [N, K]
                               const int* __restrict__ idx,     // [N, K]
                               const float* __restrict__ gain,  // [m]
                               const float* __restrict__ msq,   // [N]
                               float* __restrict__ r,           // [N]
                               float* __restrict__ xh,          // [N, K]
                               long N, int K, float eps) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N * K) return;
  const long n = i / K;
  const float rr = rsqrtf(__fadd_rn(fmaxf(msq[n], 1e-30f), eps));
  if (i % K == 0) r[n] = rr;
  xh[i] = __fmul_rn(__fmul_rn(val[i], rr), gain[idx[i]]);
}

__global__ void mlp_post_kernel(const float* __restrict__ res,
                                const float* __restrict__ p,
                                const float* __restrict__ z,
                                const float* __restrict__ gp1,   // [1]
                                const float* __restrict__ gam1,  // [1]
                                float* __restrict__ y, long n, int gate) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float gp = gp1[0], gam = gam1[0];
  if (gate)
    y[i] = __fadd_rn(res[i], __fmul_rn(p[i], __fadd_rn(gp, __fmul_rn(gam, z[i]))));
  else
    y[i] = __fadd_rn(__fadd_rn(res[i], __fmul_rn(gp, p[i])), __fmul_rn(gam, z[i]));
}

#define GT 128
// one block per token
__global__ __launch_bounds__(GT) void mlp_bwd_pre_kernel(
    const float* __restrict__ dy,    // [N, KO]
    const int* __restrict__ oi,      // [N, KO] ascending
    const int* __restrict__ idx,     // [N, K]
    const float* __restrict__ p,     // [N, KO] gate score
    const float* __restrict__ z,     // [N, KO]
    const float* __restrict__ gp1, const float* __restrict__ gam1,
    float* __restrict__ ddg,         // [N, KO]
    float* __restrict__ dz,          // [N, KO]
    float* __restrict__ dval_res,    // [N, K]
    double* __restrict__ part,       // [N, 2]
    int K, int KO, int gate) {
  __shared__ double red[2 * GT];
  const long n = blockIdx.x;
  const int tid = threadIdx.x;
  const float gp = gp1[0], gam = gam1[0];
  double s0 = 0.0, s1 = 0.0;
  for (int j = tid; j < KO; j += GT) {
    const float d = dy[n * KO + j], pj = p[n * KO + j], zj = z[n * KO + j];
    // d p and d z feed the rewiring evidence: the torch chain's operations
    // in its order (no contraction), so they are bit-identical to it
    if (gate) {
      ddg[n * KO + j] = __fmul_rn(d, __fadd_rn(gp, __fmul_rn(gam, zj)));
      dz[n * KO + j] = __fmul_rn(__fmul_rn(gam, pj), d);
      s1 += (double)pj * (double)zj * (double)d;
    } else {
      ddg[n * KO + j] = __fmul_rn(gp, d);
      dz[n * KO + j] = __fmul_rn(gam, d);
      s1 += (double)zj * (double)d;
    }
    s0 += (double)pj * (double)d;
  }
  red[tid] = s0;
  red[GT + tid] = s1;
  __syncthreads();
  for (int h = GT / 2; h > 0; h >>= 1) {
    if (tid < h) {
      red[tid] += red[tid + h];
      red[GT + tid] += red[GT + tid + h];
    }
    __syncthreads();
  }
  if (tid == 0) {
    part[n * 2] = red[0];
    part[n * 2 + 1] = red[GT];
  }
  const int* o = oi + n * KO;
  for (int k = tid; k < K; k += GT) {
    const int t = idx[n * K + k];
    int lo = 0, hi = KO;                   // first position with o[pos] >= t
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (o[mid] < t) lo = mid + 1; else hi = mid;
    }
    dval_res[n * K + k] = (lo < KO && o[lo] == t) ? dy[n * KO + lo] : 0.0f;
  }
}

__global__ void gelu_grad_mul_kernel(const float* __restrict__ dh,
                                     const float* __restrict__ u,
                                     float* __restrict__ du, long n) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  // sparse_mlp_ext._gelu_grad's operations in its order (du feeds the
  // rewiring evidence: bit-identical to the torch chain)
  const float x = u[i];
  const float cdf = __fmul_rn(
      0.5f, __fadd_rn(1.0f, erff(__fmul_rn(x, 0.7071067811865476f))));
  const float pdf = __fmul_rn(
      0.3989422804014327f, expf(__fmul_rn(__fmul_rn(-0.5f, x), x)));
  du[i] = __fmul_rn(dh[i], __fadd_rn(cdf, __fmul_rn(x, pdf)));
}

// one block per token
__global__ __launch_bounds__(GT) void mlp_bwd_post_kernel(
    const float* __restrict__ dxh,       // [N, K] gate path's d x_hat
    const float* __restrict__ val,       // [N, K]
    const int* __restrict__ idx,         // [N, K]
    const float* __restrict__ gain,      // [m]
    const float* __restrict__ r,         // [N]
    const float* __restrict__ dval_res,  // [N, K]
    const float* __restrict__ dval_n,    // [N, K] the drive's
    const float* __restrict__ dgain_c,   // [N, K] the drive's
    float* __restrict__ dval,            // [N, K]
    float* __restrict__ dgain,           // [m] zeroed
    int K) {
  __shared__ double red[GT];
  const long n = blockIdx.x;
  const int tid = threadIdx.x;
  double s = 0.0;
  for (int k = tid; k < K; k += GT) {
    const long i = n * K + k;
    s += (double)dxh[i] * (double)gain[idx[i]] * (double)val[i];
  }
  red[tid] = s;
  __syncthreads();
  for (int h = GT / 2; h > 0; h >>= 1) {
    if (tid < h) red[tid] += red[tid + h];
    __syncthreads();
  }
  const double dot = red[0];
  const double rr = (double)r[n];
  const double c3 = rr * rr * rr / (double)K * dot;
  for (int k = tid; k < K; k += GT) {
    const long i = n * K + k;
    const double g = (double)gain[idx[i]], v = (double)val[i];
    const double dx = (double)dxh[i];
    dval[i] = (float)((double)dval_res[i] + (double)dval_n[i]
                      + (dx * g * rr - c3 * v));
    atomicAdd(&dgain[idx[i]], (float)((double)dgain_c[i] + dx * v * rr));
  }
}

void chk(const at::Tensor& t, at::ScalarType st, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == st,
              name, ": expected a contiguous CUDA tensor of the right dtype");
}

}  // namespace

void mlp_pre(at::Tensor val, at::Tensor idx, at::Tensor gain, at::Tensor msq,
             at::Tensor r, at::Tensor xh, double eps) {
  chk(val, at::kFloat, "val");
  chk(idx, at::kInt, "idx");
  chk(gain, at::kFloat, "gain");
  chk(msq, at::kFloat, "msq");
  chk(r, at::kFloat, "r");
  chk(xh, at::kFloat, "xh");
  const long N = val.size(0);
  const int K = val.size(1);
  TORCH_CHECK(msq.numel() == N && r.numel() == N && xh.numel() == N * K,
              "mlp_pre shapes");
  auto stream = at::cuda::getCurrentCUDAStream();
  mlp_pre_kernel<<<(unsigned)((N * K + 255) / 256), 256, 0, stream>>>(
      val.data_ptr<float>(), idx.data_ptr<int>(), gain.data_ptr<float>(),
      msq.data_ptr<float>(), r.data_ptr<float>(), xh.data_ptr<float>(), N, K,
      (float)eps);
}

void mlp_post(at::Tensor res, at::Tensor p, at::Tensor z, at::Tensor gp,
              at::Tensor gam, at::Tensor y, bool gate) {
  chk(res, at::kFloat, "res");
  chk(p, at::kFloat, "p");
  chk(z, at::kFloat, "z");
  chk(gp, at::kFloat, "gp");
  chk(gam, at::kFloat, "gam");
  chk(y, at::kFloat, "y");
  const long n = res.numel();
  TORCH_CHECK(p.numel() == n && z.numel() == n && y.numel() == n,
              "mlp_post shapes");
  auto stream = at::cuda::getCurrentCUDAStream();
  mlp_post_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(
      res.data_ptr<float>(), p.data_ptr<float>(), z.data_ptr<float>(),
      gp.data_ptr<float>(), gam.data_ptr<float>(), y.data_ptr<float>(), n,
      gate ? 1 : 0);
}

void mlp_bwd_pre(at::Tensor dy, at::Tensor oi, at::Tensor idx, at::Tensor p,
                 at::Tensor z, at::Tensor gp, at::Tensor gam, at::Tensor ddg,
                 at::Tensor dz, at::Tensor dval_res, at::Tensor part,
                 bool gate) {
  chk(dy, at::kFloat, "dy");
  chk(oi, at::kInt, "oi");
  chk(idx, at::kInt, "idx");
  chk(p, at::kFloat, "p");
  chk(z, at::kFloat, "z");
  chk(gp, at::kFloat, "gp");
  chk(gam, at::kFloat, "gam");
  chk(ddg, at::kFloat, "ddg");
  chk(dz, at::kFloat, "dz");
  chk(dval_res, at::kFloat, "dval_res");
  chk(part, at::kDouble, "part");
  const long N = dy.size(0);
  const int KO = dy.size(1), K = idx.size(1);
  TORCH_CHECK(oi.numel() == N * KO && p.numel() == N * KO
              && z.numel() == N * KO && dval_res.numel() == N * K
              && part.numel() == N * 2, "mlp_bwd_pre shapes");
  auto stream = at::cuda::getCurrentCUDAStream();
  mlp_bwd_pre_kernel<<<(unsigned)N, GT, 0, stream>>>(
      dy.data_ptr<float>(), oi.data_ptr<int>(), idx.data_ptr<int>(),
      p.data_ptr<float>(), z.data_ptr<float>(), gp.data_ptr<float>(),
      gam.data_ptr<float>(), ddg.data_ptr<float>(), dz.data_ptr<float>(),
      dval_res.data_ptr<float>(), part.data_ptr<double>(), K, KO,
      gate ? 1 : 0);
}

void gelu_grad_mul(at::Tensor dh, at::Tensor u, at::Tensor du) {
  chk(dh, at::kFloat, "dh");
  chk(u, at::kFloat, "u");
  chk(du, at::kFloat, "du");
  const long n = u.numel();
  TORCH_CHECK(dh.numel() == n && du.numel() == n, "gelu_grad_mul shapes");
  auto stream = at::cuda::getCurrentCUDAStream();
  gelu_grad_mul_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(
      dh.data_ptr<float>(), u.data_ptr<float>(), du.data_ptr<float>(), n);
}

void mlp_bwd_post(at::Tensor dxh, at::Tensor val, at::Tensor idx,
                  at::Tensor gain, at::Tensor r, at::Tensor dval_res,
                  at::Tensor dval_n, at::Tensor dgain_c, at::Tensor dval,
                  at::Tensor dgain) {
  chk(dxh, at::kFloat, "dxh");
  chk(val, at::kFloat, "val");
  chk(idx, at::kInt, "idx");
  chk(gain, at::kFloat, "gain");
  chk(r, at::kFloat, "r");
  chk(dval_res, at::kFloat, "dval_res");
  chk(dval_n, at::kFloat, "dval_n");
  chk(dgain_c, at::kFloat, "dgain_c");
  chk(dval, at::kFloat, "dval");
  chk(dgain, at::kFloat, "dgain");
  const long N = val.size(0);
  const int K = val.size(1);
  TORCH_CHECK(dxh.numel() == N * K && r.numel() == N
              && dval_res.numel() == N * K && dval_n.numel() == N * K
              && dgain_c.numel() == N * K && dval.numel() == N * K
              && dgain.numel() == gain.numel(), "mlp_bwd_post shapes");
  auto stream = at::cuda::getCurrentCUDAStream();
  mlp_bwd_post_kernel<<<(unsigned)N, GT, 0, stream>>>(
      dxh.data_ptr<float>(), val.data_ptr<float>(), idx.data_ptr<int>(),
      gain.data_ptr<float>(), r.data_ptr<float>(),
      dval_res.data_ptr<float>(), dval_n.data_ptr<float>(),
      dgain_c.data_ptr<float>(), dval.data_ptr<float>(),
      dgain.data_ptr<float>(), K);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mlp_pre", &mlp_pre, "r and x_hat of the site's rmsnorm");
  m.def("mlp_post", &mlp_post, "the site's output mix");
  m.def("mlp_bwd_pre", &mlp_bwd_pre, "d p, d z, residual passthrough");
  m.def("gelu_grad_mul", &gelu_grad_mul, "du = dh * gelu'(u)");
  m.def("mlp_bwd_post", &mlp_bwd_post, "rmsnorm backward + d gain");
}

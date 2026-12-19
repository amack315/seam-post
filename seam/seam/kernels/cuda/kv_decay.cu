// The channel scan's decay factors from the per-token decay rho [B, T], and
// the value write's selection, as fused kernels (seam/kernels/kv_decay.py).
//
// DECAY. attention._kv_sparse_decay builds, per chunk j of width C,
//
//   lr = max(log(rho), -60)          Lc = cumsum(lr) within the chunk
//   Lread = Lc - lr                  r = exp(Lread)
//   w = exp(Lc[C-1] - Lc)            rho_c = exp(Lc[C-1])
//   rscale = r * lam_(j-1)           lam_j = lam_(j-1) * rho_c   (lam_-1 = 1)
//   winv = w / lam_j
//
// with ~36 torch launches forward and ~66 backward per layer for [B, T]-sized
// tensors (and a [B, C, C] decay block the channel scan never reads). Here:
// decay_log (lr), the cumsum left to torch, one call per chunk on a [B, C]
// tensor exactly as the torch chain makes it (its blocked scan fixes the
// rounding of Lc and its block shape depends on the NUMBER OF ROWS: one
// [B * nc, C] call rounds differently at C = 128 or 256, measured; a
// deposit that differs in its last bit can flip a near-tie eviction),
// decay_fwd (everything after the cumsum) and decay_bwd. lr and Lc are held
// chunk-major, [nc, B, C], so each chunk's cumsum reads and writes a
// contiguous tensor (no copies).
// The forward evaluates the SAME fp32 operations in the same order as the
// torch chain (logf / expf, one multiply or divide per value, no a * b + c
// for the compiler to contract), so its outputs are bit-identical to it;
// tests/test_kv_decay.py asserts that. The backward is one block per
// sequence walking the chunks in reverse (the lam chain runs forward, so its
// gradient runs backward); sums in fp64, equal to autograd's at fp32
// rounding (deterministic: tree sums and a doubling scan, no atomics).
//
// TOPW. attention._topw_normalized: the top-w of a token's P payloads by
// |value| (ties to the lower position, i.e. a stable descending sort), in
// that order, unit-normalized: c / sqrt(max(sum c^2, 1e-30)), with NO
// gradient where the sum of squares is at that floor (the guard: the
// forward stores the norm negated there, the backward writes nothing). One
// thread per token. The squares are summed the way torch's reduction over a short last
// dim sums them (measured on torch 2.14, widths 1..8): four accumulators
// over positions k mod 4, combined as (a0 + a2) + (a1 + a3), with separate
// multiplies and adds. Bit-identical for w <= 8 (the recipe's nu is 4;
// asserted by the test); above that torch's order changes and the norm
// agrees at fp32 rounding.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace {

// element (b, chunk j, tau) of the chunk-major [nc, B, C] arrays
#define CM(j, b, tau) (((long)(j) * B + (b)) * C + (tau))

__global__ void decay_log_kernel(const float* __restrict__ rho,  // [B, T]
                                 float* __restrict__ lr,         // [nc, B, C]
                                 int B, int T, int C) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)B * T) return;
  const int b = i / T, t = i % T;
  lr[CM(t / C, b, t % C)] = fmaxf(logf(rho[i]), -60.0f);
}

// one block per sequence b; threads stride over its T tokens
__global__ void decay_fwd_kernel(const float* __restrict__ lr,   // [nc, B, C]
                                 const float* __restrict__ lc,   // [nc, B, C]
                                 float* __restrict__ rscale,     // [B, T]
                                 float* __restrict__ winv,       // [B, T]
                                 float* __restrict__ lread,      // [B, T]
                                 float* __restrict__ lc_out,     // [B, T]
                                 int B, int T, int C) {
  const long b = blockIdx.x;
  for (int t = threadIdx.x; t < T; t += blockDim.x) {
    const int j = t / C, tau = t % C;
    float lam_prev = 1.0f;
    for (int i = 0; i < j; i++) lam_prev = lam_prev * expf(lc[CM(i, b, C - 1)]);
    const float last = lc[CM(j, b, C - 1)];
    const float lam = lam_prev * expf(last);
    const float Lc = lc[CM(j, b, tau)];
    const float Lr = Lc - lr[CM(j, b, tau)];
    lc_out[b * T + t] = Lc;
    lread[b * T + t] = Lr;
    rscale[b * T + t] = expf(Lr) * lam_prev;
    winv[b * T + t] = expf(last - Lc) / lam;
  }
}

// One block per sequence, chunks in reverse (the lam chain's gradient runs
// backward through them). Within a chunk the per-token terms are computed
// by all threads, the three sums by a tree over shared memory and the
// cumsum's transpose (a reverse running sum) by a doubling scan: all fp64,
// deterministic. (A single thread walking the row took 0.8 ms per call.)
#define DTHREADS 256
__global__ __launch_bounds__(DTHREADS) void decay_bwd_kernel(
    const float* __restrict__ rho,
    const float* __restrict__ lr, const float* __restrict__ lc,
    const float* __restrict__ g_rs,   // or null
    const float* __restrict__ g_wi,   // or null
    const float* __restrict__ g_lr,   // or null
    const float* __restrict__ g_lc,   // or null
    float* __restrict__ d_rho,        // [B, T]
    int B, int T, int C) {
  extern __shared__ double sm[];      // run[C], tmp[C], red[3 * DTHREADS]
  double* run = sm;
  double* tmp = sm + C;
  double* red = sm + 2 * C;
  __shared__ double sc[4];            // g_lam, g_rho_c * rho_c + s_dw, ...
  const int b = blockIdx.x, tid = threadIdx.x;
  const int nc = T / C;
  const float* rhob = rho + (long)b * T;
  float lam = 1.0f;                           // lam_(nc-1), as the forward
  for (int i = 0; i < nc; i++) lam = lam * expf(lc[CM(i, b, C - 1)]);
  if (tid == 0) sc[0] = 0.0;                  // dL / d lam_j
  __syncthreads();
  for (int j = nc - 1; j >= 0; j--) {
    const float last = lc[CM(j, b, C - 1)];
    const float rho_c = expf(last);
    float lam_prev = 1.0f;                    // lam_(j-1), forward-wise
    for (int i = 0; i < j; i++) lam_prev = lam_prev * expf(lc[CM(i, b, C - 1)]);
    const long o = (long)b * T + (long)j * C;
    double s_wi = 0.0, s_rs = 0.0, s_dw = 0.0;
    for (int t = tid; t < C; t += DTHREADS) {
      const float w = expf(last - lc[CM(j, b, t)]);
      const float r = expf(lc[CM(j, b, t)] - lr[CM(j, b, t)]);
      const double gw = g_wi ? (double)g_wi[o + t] : 0.0;
      const double gr = g_rs ? (double)g_rs[o + t] : 0.0;
      const double dw = gw / (double)lam;           // winv = w / lam_j
      s_wi += dw * (double)w;                       // = g_wi * winv
      s_rs += gr * (double)r;
      s_dw += dw * (double)w;
    }
    red[tid] = s_wi;
    red[DTHREADS + tid] = s_rs;
    red[2 * DTHREADS + tid] = s_dw;
    __syncthreads();
    for (int h = DTHREADS / 2; h > 0; h >>= 1) {
      if (tid < h) {
        red[tid] += red[tid + h];
        red[DTHREADS + tid] += red[DTHREADS + tid + h];
        red[2 * DTHREADS + tid] += red[2 * DTHREADS + tid + h];
      }
      __syncthreads();
    }
    if (tid == 0) {
      const double g_lam = sc[0] - red[0] / (double)lam;
      const double g_rho_c = g_lam * (double)lam_prev;   // lam_j = lam_(j-1) rho_c
      sc[1] = red[2 * DTHREADS] + g_rho_c * (double)rho_c;   // -> dLc[C-1]
      sc[0] = g_lam * (double)rho_c + red[DTHREADS];     // dL / d lam_(j-1)
    }
    __syncthreads();
    const double tail = sc[1];
    // dLc per token, then run[t] = sum_{s >= t} dLc[s] + tail
    for (int t = tid; t < C; t += DTHREADS) {
      const float w = expf(last - lc[CM(j, b, t)]);
      const float r = expf(lc[CM(j, b, t)] - lr[CM(j, b, t)]);
      const double gw = g_wi ? (double)g_wi[o + t] : 0.0;
      const double gr = g_rs ? (double)g_rs[o + t] : 0.0;
      const double dLread = gr * (double)lam_prev * (double)r
                            + (g_lr ? (double)g_lr[o + t] : 0.0);
      run[t] = -gw / (double)lam * (double)w + dLread
               + (g_lc ? (double)g_lc[o + t] : 0.0)
               + (t == C - 1 ? tail : 0.0);
    }
    __syncthreads();
    double* src = run;
    double* dst = tmp;
    for (int d = 1; d < C; d <<= 1) {
      for (int t = tid; t < C; t += DTHREADS)
        dst[t] = src[t] + (t + d < C ? src[t + d] : 0.0);
      __syncthreads();
      double* sw = src; src = dst; dst = sw;
    }
    for (int t = tid; t < C; t += DTHREADS) {
      const float r = expf(lc[CM(j, b, t)] - lr[CM(j, b, t)]);
      const double gr = g_rs ? (double)g_rs[o + t] : 0.0;
      const double dLread = gr * (double)lam_prev * (double)r
                            + (g_lr ? (double)g_lr[o + t] : 0.0);
      const float x = rhob[j * C + t];
      d_rho[o + t] = logf(x) >= -60.0f
          ? (float)((src[t] - dLread) / (double)x) : 0.0f;
    }
    __syncthreads();
    lam = lam_prev;
  }
}

// one thread per token: top-w of P by |payload|, ties to the lower position
__global__ void topw_fwd_kernel(const int* __restrict__ ids_in,   // [N, P]
                                const float* __restrict__ pay,    // [N, P]
                                int* __restrict__ ids,            // [N, w]
                                float* __restrict__ c,            // [N, w]
                                int* __restrict__ pos,            // [N, w]
                                float* __restrict__ nrm,          // [N]
                                long N, int P, int w) {
  const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;
  const float* p = pay + n * P;
  unsigned long long taken = 0ull;                 // P <= 64
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int i = 0; i < w; i++) {
    int best = -1;
    float bk = -1.0f;
    for (int q = 0; q < P; q++) {
      if ((taken >> q) & 1ull) continue;
      const float k = fabsf(p[q]);
      // NaN keys never win (torch's descending stable sort puts NaN first;
      // payloads here are finite)
      if (k > bk) { bk = k; best = q; }
    }
    if (best < 0) best = __ffsll(~taken) - 1;
    taken |= 1ull << best;
    pos[n * w + i] = best;
    ids[n * w + i] = ids_in[n * P + best];
    const float v = p[best];
    c[n * w + i] = v;
    acc[i & 3] = __fadd_rn(acc[i & 3], __fmul_rn(v, v));
  }
  const float ss = __fadd_rn(__fadd_rn(acc[0], acc[2]),
                             __fadd_rn(acc[1], acc[3]));
  const float nn = sqrtf(fmaxf(ss, 1e-30f));
  nrm[n] = ss > 1e-30f ? nn : -nn;                 // sign = "above the floor"
  for (int i = 0; i < w; i++) c[n * w + i] = c[n * w + i] / nn;
}

// d payload: for c_i = v_i / n, n = sqrt(max(ss, tiny)):
//   dv_i = ss > tiny ? g_i / n - v_i * sum_k g_k v_k / n^3 : 0
// (at the floor the reference chain's guard detaches c: g_i / n would be
// g_i * 1e15)
__global__ void topw_bwd_kernel(const float* __restrict__ c,      // [N, w]
                                const int* __restrict__ pos,      // [N, w]
                                const float* __restrict__ nrm,    // [N]
                                const float* __restrict__ g,      // [N, w]
                                float* __restrict__ dpay,         // [N, P] 0
                                long N, int P, int w) {
  const long n = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;
  const float nn = nrm[n];
  if (!(nn > 0.0f)) return;                        // the guard: dpay stays 0
  double dot = 0.0;                                // sum_k g_k c_k
  for (int i = 0; i < w; i++) dot += (double)g[n * w + i] * (double)c[n * w + i];
  for (int i = 0; i < w; i++) {
    const double gi = (double)g[n * w + i];
    const double ci = (double)c[n * w + i];
    const double d = (gi - ci * dot) / (double)nn;
    dpay[n * P + pos[n * w + i]] = (float)d;
  }
}

void chk(const at::Tensor& t, at::ScalarType st, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == st,
              name, ": expected a contiguous CUDA tensor of the right dtype");
}

}  // namespace

void decay_log(at::Tensor rho, at::Tensor lr, int C) {
  chk(rho, at::kFloat, "rho");
  chk(lr, at::kFloat, "lr");
  const int B = rho.size(0), T = rho.size(1);
  TORCH_CHECK(T % C == 0 && lr.numel() == (long)B * T, "decay_log shapes");
  const long n = (long)B * T;
  auto stream = at::cuda::getCurrentCUDAStream();
  decay_log_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(
      rho.data_ptr<float>(), lr.data_ptr<float>(), B, T, C);
}

void decay_fwd(at::Tensor lr, at::Tensor lc, at::Tensor rscale,
               at::Tensor winv, at::Tensor lread, at::Tensor lc_out, int C) {
  chk(lr, at::kFloat, "lr");
  chk(lc, at::kFloat, "lc");
  chk(rscale, at::kFloat, "rscale");
  chk(winv, at::kFloat, "winv");
  chk(lread, at::kFloat, "lread");
  chk(lc_out, at::kFloat, "lc_out");
  const int B = rscale.size(0), T = rscale.size(1);
  TORCH_CHECK(T % C == 0 && lc.numel() == (long)B * T
              && lr.numel() == (long)B * T, "decay_fwd shapes");
  auto stream = at::cuda::getCurrentCUDAStream();
  decay_fwd_kernel<<<B, 256, 0, stream>>>(
      lr.data_ptr<float>(), lc.data_ptr<float>(), rscale.data_ptr<float>(),
      winv.data_ptr<float>(), lread.data_ptr<float>(),
      lc_out.data_ptr<float>(), B, T, C);
}

void decay_bwd(at::Tensor rho, at::Tensor lr, at::Tensor lc,
               c10::optional<at::Tensor> g_rs, c10::optional<at::Tensor> g_wi,
               c10::optional<at::Tensor> g_lr, c10::optional<at::Tensor> g_lc,
               at::Tensor d_rho, int C) {
  chk(rho, at::kFloat, "rho");
  chk(lr, at::kFloat, "lr");
  chk(lc, at::kFloat, "lc");
  chk(d_rho, at::kFloat, "d_rho");
  const int B = rho.size(0), T = rho.size(1);
  auto ptr = [&](c10::optional<at::Tensor>& t, const char* nm) {
    if (!t.has_value()) return (const float*)nullptr;
    chk(*t, at::kFloat, nm);
    TORCH_CHECK(t->numel() == (long)B * T, nm, ": size");
    return (const float*)t->data_ptr<float>();
  };
  TORCH_CHECK(T % C == 0 && C <= 2048, "decay_bwd: C <= 2048");
  auto stream = at::cuda::getCurrentCUDAStream();
  decay_bwd_kernel<<<B, DTHREADS,
                     (2 * C + 3 * DTHREADS) * sizeof(double), stream>>>(
      rho.data_ptr<float>(), lr.data_ptr<float>(), lc.data_ptr<float>(),
      ptr(g_rs, "g_rs"), ptr(g_wi, "g_wi"), ptr(g_lr, "g_lr"),
      ptr(g_lc, "g_lc"), d_rho.data_ptr<float>(), B, T, C);
}

void topw_fwd(at::Tensor ids_in, at::Tensor pay, at::Tensor ids, at::Tensor c,
              at::Tensor pos, at::Tensor nrm, int w) {
  chk(ids_in, at::kInt, "ids_in");
  chk(pay, at::kFloat, "pay");
  chk(ids, at::kInt, "ids");
  chk(c, at::kFloat, "c");
  chk(pos, at::kInt, "pos");
  chk(nrm, at::kFloat, "nrm");
  const long N = pay.size(0);
  const int P = pay.size(1);
  TORCH_CHECK(P <= 64 && w <= P, "topw: P <= 64, w <= P");
  auto stream = at::cuda::getCurrentCUDAStream();
  topw_fwd_kernel<<<(unsigned)((N + 127) / 128), 128, 0, stream>>>(
      ids_in.data_ptr<int>(), pay.data_ptr<float>(), ids.data_ptr<int>(),
      c.data_ptr<float>(), pos.data_ptr<int>(), nrm.data_ptr<float>(), N, P,
      w);
}

void topw_bwd(at::Tensor c, at::Tensor pos, at::Tensor nrm, at::Tensor g,
              at::Tensor dpay, int w) {
  chk(c, at::kFloat, "c");
  chk(pos, at::kInt, "pos");
  chk(nrm, at::kFloat, "nrm");
  chk(g, at::kFloat, "g");
  chk(dpay, at::kFloat, "dpay");
  const long N = dpay.size(0);
  const int P = dpay.size(1);
  auto stream = at::cuda::getCurrentCUDAStream();
  topw_bwd_kernel<<<(unsigned)((N + 127) / 128), 128, 0, stream>>>(
      c.data_ptr<float>(), pos.data_ptr<int>(), nrm.data_ptr<float>(),
      g.data_ptr<float>(), dpay.data_ptr<float>(), N, P, w);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("decay_log", &decay_log, "lr = max(log(rho), -60)");
  m.def("decay_fwd", &decay_fwd, "scan decay factors after the cumsum");
  m.def("decay_bwd", &decay_bwd, "scan decay factors, backward");
  m.def("topw_fwd", &topw_fwd, "top-w by |payload|, unit-normalized");
  m.def("topw_bwd", &topw_bwd, "top-w backward");
}

// EdgeAdam's row update as kernels (train/optim.py). The torch chain issued
// ~60 launches per table per full step and ~45 per table per tier
// micro-step for a few elementwise passes over the fired rows' edges: at
// 24 layers 5,762 launches (87 ms) per full step and, once the tiers are
// active (step 100 on), 7 micro-steps x 48 tables = 150 ms per step for
// tensors of a few thousand rows.
//
//   ea_fired     per row: does it carry a nonzero gradient ((g != 0)
//                .any(1), without the [rows, D] bool tensor and its
//                reduction), and the count of such rows per table
//   ea_targets   per fired edge: the target's g^2 sum (fp32 atomics, as
//                index_add_: the caller averages it across ranks) and its
//                in-edge count (integer atomics: exact); per-block shared
//                histograms first when the targets fit (ea_targets_priv)
//   ea_tick      per target: visit count, C's EMA; the global G's EMA
//   ea_rows      per row: visit count, R's EMA, per edge the momentum, the
//                factored v_hat, the bias-corrected update, its clip (with
//                the max ratio and the clipped count) and the weight;
//                in a tier micro-step also the stepped gradient rows'
//                zeroing
//   ea_gather    tier micro-step: a table's gradient rows, their squares
//                and max |g| (the magnitude guard) in one pass
//
// EXACTNESS. Every value is formed by the torch chain's fp32 operations in
// its order (__fmul_rn / __fadd_rn / __fsub_rn / __fdiv_rn: no multiply-add
// contraction; sqrtf as torch's sqrt; clamps written as comparisons so a
// NaN propagates as torch's clamp does). Two things are left to torch
// because their bits are torch's own: the means the chain takes with a
// reduction (g^2 over a row, g^2 over the table: the summation order), by
// the caller; and the bias corrections 1 - beta^n, read from tables the
// caller builds with torch's pow for n = 0 .. N - 1 (visit counts are
// integers; beyond the table 1 - beta^n is exactly 1): device powf differs
// from torch's pow in the last bit for some n. A division by a HOST scalar
// (G's bias correction) is a multiply by the scalar's reciprocal, taken in
// fp64 and rounded to fp32, as torch computes it (measured on the G of one
// table: torch 7.9830961, the fp32 division 7.9830956, the fp32 reciprocal
// 7.9830952; the true division changed 38 of 2,400 weights in three
// steps). So weights and optimizer state are
// bit-identical to the chain's (tests/test_edge_adam.py), on every rank:
// each kernel is a pure per-row / per-target function of rank-identical
// inputs, and the only atomics outside ea_targets are an integer add and a
// max.
//
// The list functions (ea_fired, ea_slices, ea_step_rows) take every table
// of an optimizer in one call from Python. A tier micro-step is three
// launches per table (ea_gather, torch's mean, ea_rows): 146 for the 48
// MLP edge tables, where the torch chain issued 3,072.

#include <torch/extension.h>
#include <cstdlib>
#include <ATen/cuda/CUDAContext.h>
#include <torch/csrc/autograd/variable.h>

namespace {

// one thread per row; blocks are whole warps, every thread votes
__global__ void ea_fired_kernel(const float* __restrict__ g,
                                bool* __restrict__ fired,
                                int* __restrict__ count, long R, int D) {
  const long r = (long)blockIdx.x * blockDim.x + threadIdx.x;
  bool f = false;
  if (r < R) {
    const float* row = g + r * D;
    // 16 bytes at a time when the rows allow it (the same test per word)
    if ((D & 3) == 0 && (reinterpret_cast<uintptr_t>(g) & 15) == 0) {
      for (int d = 0; d < D; d += 4) {
        const float4 q = *reinterpret_cast<const float4*>(row + d);
        f |= (q.x != 0.0f) | (q.y != 0.0f) | (q.z != 0.0f) | (q.w != 0.0f);
      }
    } else {
      for (int d = 0; d < D; d++) f |= (row[d] != 0.0f);
    }
    fired[r] = f;
  }
  const unsigned b = __ballot_sync(0xffffffffu, f);
  if ((threadIdx.x & 31) == 0 && b) atomicAdd(count, __popc(b));
}

// one thread per gathered row: gs (when given) = g[rows], g2 = its
// squares, mx = max |g| as fp32 bits (monotonic for non-negative floats;
// a NaN's bits are above infinity's, so a NaN stays one)
__global__ void ea_gather_kernel(const float* __restrict__ g,
                                 const long* __restrict__ rows,  // or null
                                 float* __restrict__ gs,         // or null
                                 float* __restrict__ g2,
                                 unsigned* __restrict__ mx, long n, int D) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float* src = g + (rows != nullptr ? rows[i] : i) * D;
  unsigned m = 0u;
  // 16 bytes at a time when the rows allow it (the same values)
  if ((D & 3) == 0 && ((reinterpret_cast<uintptr_t>(g)
                        | reinterpret_cast<uintptr_t>(g2)
                        | reinterpret_cast<uintptr_t>(gs)) & 15) == 0) {
    for (int d = 0; d < D; d += 4) {
      const float4 v = *reinterpret_cast<const float4*>(src + d);
      if (gs != nullptr) *reinterpret_cast<float4*>(gs + i * D + d) = v;
      *reinterpret_cast<float4*>(g2 + i * D + d) = make_float4(
          __fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y), __fmul_rn(v.z, v.z),
          __fmul_rn(v.w, v.w));
      const float vv[4] = {v.x, v.y, v.z, v.w};
      for (int q = 0; q < 4; q++) {
        const unsigned ab = __float_as_uint(fabsf(vv[q]));
        m = ab > m ? ab : m;
      }
    }
    atomicMax(mx, m);
    return;
  }
  for (int d = 0; d < D; d++) {
    const float v = src[d];
    if (gs != nullptr) gs[i * D + d] = v;
    g2[i * D + d] = __fmul_rn(v, v);
    const unsigned ab = __float_as_uint(fabsf(v));
    m = ab > m ? ab : m;
  }
  atomicMax(mx, m);
}

__global__ void ea_targets_kernel(const int* __restrict__ adj,
                                  const long* __restrict__ F,
                                  const float* __restrict__ g2,
                                  float* __restrict__ s_n,     // or null
                                  int* __restrict__ c_i, long n, int D) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n * D) return;
  const int t = adj[F[i / D] * D + i % D];
  if (s_n != nullptr) atomicAdd(&s_n[t], g2[i]);
  atomicAdd(&c_i[t], 1);
}

// The same sums with per-block shared-memory histograms: the
// a1s / a2s tables point ~21M fired edges at 32,768 neurons, so the global
// atomics above queue on the hub neurons. Here each of ~#SMs blocks adds
// its share of the edges into a shared fp32 sum and a 16-bit count pair
// per target (a block's count of one target stays below 65,536: the host
// gives every block at most 65,535 edges), then adds each nonzero target
// once to s_n / c_i. c_i exact; s_n the same fp32 terms in another order
// (as with the global atomics, whose order is not fixed either; the
// caller then averages s_n across ranks, so every rank holds the same
// value). nt <= EA_PRIV_NT (the shared memory); SEAM_EA_TARGETS_REF=1 (read
// per call) keeps the kernel above. Step-23 recipe captures (ea_targets:
// the a1s / a2s tables, 58k-167k fired rows x 32 edges onto
// 32,768 neurons; B200): 0.20-0.68 -> 0.03-0.05 ms per call (~20 ms per
// step over the 48 tables), and closer to an fp64 sum: max relative error
// over the targets 2e-4 -> 1e-6 (the global atomics add a hub's ~10^6
// terms one by one into one fp32 value; here a block's share first).
constexpr int EA_PRIV_NT = 32768;

__global__ __launch_bounds__(1024) void ea_targets_priv_kernel(
    const int* __restrict__ adj, const long* __restrict__ F,
    const float* __restrict__ g2, float* __restrict__ s_n,
    int* __restrict__ c_i, long n, int D, int nt, long per_block) {
  extern __shared__ __align__(16) unsigned char ea_sm[];
  float* hs = reinterpret_cast<float*>(ea_sm);
  unsigned* hc = reinterpret_cast<unsigned*>(ea_sm + size_t(nt) * 4);
  const int nc = (nt + 1) >> 1;
  for (int x = threadIdx.x; x < nt; x += blockDim.x) hs[x] = 0.0f;
  for (int x = threadIdx.x; x < nc; x += blockDim.x) hc[x] = 0u;
  __syncthreads();
  const long e0 = (long)blockIdx.x * per_block;
  const long e1 = min(n * D, e0 + per_block);
  for (long i = e0 + threadIdx.x; i < e1; i += blockDim.x) {
    const int t = adj[F[i / D] * D + i % D];
    if (s_n != nullptr) atomicAdd(&hs[t], g2[i]);
    atomicAdd(&hc[t >> 1], 1u << ((t & 1) << 4));
  }
  __syncthreads();
  for (int x = threadIdx.x; x < nt; x += blockDim.x) {
    const unsigned c = (hc[x >> 1] >> ((x & 1) << 4)) & 0xFFFFu;
    if (c) {
      if (s_n != nullptr) atomicAdd(&s_n[x], hs[x]);
      atomicAdd(&c_i[x], (int)c);
    }
  }
}

__global__ void ea_tick_kernel(float* __restrict__ C,
                               float* __restrict__ n_tgt,
                               const float* __restrict__ s_n,
                               const int* __restrict__ c_i,
                               float* __restrict__ G,
                               const float* __restrict__ gm, long nt,
                               float b2, float omb2) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) G[0] = __fadd_rn(__fmul_rn(b2, G[0]), __fmul_rn(omb2, gm[0]));
  if (i >= nt) return;
  const int c = c_i[i];
  if (c > 0) {
    n_tgt[i] = __fadd_rn(n_tgt[i], 1.0f);
    C[i] = __fadd_rn(__fmul_rn(b2, C[i]),
                     __fmul_rn(omb2, __fdiv_rn(s_n[i], (float)c)));
  }
}

// one thread per row of F. NEGATIVE (B200, a [655360, 32]
// table, every row fired): a warp per row with the lanes on the columns
// (coalesced row reads, the same per-element operations) ran 1.063 vs
// 1.061 ms, and ea_fired that way 0.080 vs 0.080: the per-element IEEE
// divisions and the targets' gathers set the pace, not the row layout.
// Nor is it the targets' C_hat: precomputing C[t] / (1 - b2^n_tgt[t]) once
// per target (bit-identical) read 0.975 vs 1.011 ms, and without the clip's
// per-row atomics 0.943 vs 0.972; not kept (a launch per table for 4%).
// Probes (same table; -DEA_NO_TGT drops the target gather and
// its division, -DEA_NO_DIV the update's divisions, -DEA_T the block size;
// wrong results, timing only): 1.053 ms as is, 0.703 without the target
// term, 0.963 without the divisions, 1.048 / 1.059 at 256 / 64 threads per
// block. The target term (adj + n_tgt + C gathers, a division) is a third;
// the rest moves ~0.34 GB of rows at ~0.5 TB/s with every layout tried.
// VEC: the row's D words of mom / adj / g / p read and
// written 4 at a time (16-byte loads; D % 4 == 0 and 16-byte aligned rows,
// checked by the launcher) instead of one word per load: a quarter of the
// dependent loads per thread. The same per-element operations in the same
// order; the clip's max and count are order-free: the same bits.
// SEAM_EA_ROWS_SCALAR=1 (read per call) launches the word-at-a-time loop.
template <bool VEC>
__global__ void ea_rows_kernel(
    float* __restrict__ p, const int* __restrict__ adj,
    float* __restrict__ mom, float* __restrict__ Rr,
    float* __restrict__ n_src, const float* __restrict__ C,
    const float* __restrict__ n_tgt, const float* __restrict__ G,
    const long* __restrict__ F, const float* __restrict__ gF,
    const float* __restrict__ g2m, int* __restrict__ stats,
    float* __restrict__ zg,             // gradient table to zero, or null
    const float* __restrict__ lut1,     // 1 - b1^max(n, 1), n < nlut
    const float* __restrict__ lut2,     // 1 - b2^max(n, 1)
    int nlut, long n, int D,
    float lr, float b1, float omb1, float b2, float omb2, float eps,
    float clip, float g_inv, int all_fired) {
  const long r = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n) return;
  const long row = F[r];
  const float* g = gF + r * D;
  bool fired = all_fired != 0;
  if (!fired)
    for (int d = 0; d < D; d++) fired |= (g[d] != 0.0f);
  const float nF = __fadd_rn(n_src[row], fired ? 1.0f : 0.0f);
  float RF = Rr[row];
  if (fired) RF = __fadd_rn(__fmul_rn(b2, RF), __fmul_rn(omb2, g2m[r]));
  n_src[row] = nF;
  Rr[row] = RF;
  const int ni = nF >= (float)(nlut - 1) ? nlut - 1 : (int)nF;
  const float Rhat = __fdiv_rn(RF, lut2[ni]);
  const float mden = lut1[ni];
  const float G0 = G[0];
  // G / (1 - b2^t): torch divides a tensor by a host scalar as a multiply
  // by the scalar's reciprocal, taken in fp64 and rounded to fp32 (g_inv)
  float Gc = __fmul_rn(G0, g_inv);
  Gc = Gc < 1e-30f ? 1e-30f : Gc;                          // clamp_min
  unsigned mx = 0u;
  int cnt = 0;
  // one element's update (the loop body below, shared by both layouts)
  auto elem = [&](float m, float gd, int t, float pv) -> float2 {
    if (fired) m = __fadd_rn(__fmul_rn(b1, m), __fmul_rn(omb1, gd));
    float v = Rhat;
    if (!(G0 <= 0.0f)) {
      const float tn = n_tgt[t];
      const float Chat = __fdiv_rn(
          C[t], lut2[tn >= (float)(nlut - 1) ? nlut - 1 : (int)tn]);
      v = __fdiv_rn(__fmul_rn(Rhat, Chat), Gc);
    }
    float upd = __fdiv_rn(__fdiv_rn(m, mden), __fadd_rn(sqrtf(v), eps));
    if (!fired) upd = 0.0f;
    if (clip > 0.0f) {
      const float a = fabsf(upd);
      const unsigned ab = __float_as_uint(a);
      mx = ab > mx ? ab : mx;
      cnt += a > clip;
      upd = upd < -clip ? -clip : (upd > clip ? clip : upd);
    }
    return make_float2(m, __fsub_rn(pv, __fmul_rn(lr, upd)));
  };
  if constexpr (VEC) {
    for (int d = 0; d < D; d += 4) {
      const long o = row * D + d;
      const float4 m4 = *reinterpret_cast<const float4*>(mom + o);
      const float4 g4 = *reinterpret_cast<const float4*>(g + d);
      const float4 p4 = *reinterpret_cast<const float4*>(p + o);
      const int4 t4 = (G0 <= 0.0f) ? make_int4(0, 0, 0, 0)
                                   : *reinterpret_cast<const int4*>(adj + o);
      const float2 e0 = elem(m4.x, g4.x, t4.x, p4.x);
      const float2 e1 = elem(m4.y, g4.y, t4.y, p4.y);
      const float2 e2 = elem(m4.z, g4.z, t4.z, p4.z);
      const float2 e3 = elem(m4.w, g4.w, t4.w, p4.w);
      if (fired)
        *reinterpret_cast<float4*>(mom + o) =
            make_float4(e0.x, e1.x, e2.x, e3.x);
      *reinterpret_cast<float4*>(p + o) = make_float4(e0.y, e1.y, e2.y, e3.y);
    }
    if (zg != nullptr)
      for (int d = 0; d < D; d += 4)
        *reinterpret_cast<float4*>(zg + row * D + d) =
            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (clip > 0.0f) {
      atomicMax((unsigned*)&stats[0], mx);
      if (cnt) atomicAdd(&stats[1], cnt);
    }
    return;
  }
  for (int d = 0; d < D; d++) {
    const long o = row * D + d;
    float m = mom[o];
    if (fired) {
      m = __fadd_rn(__fmul_rn(b1, m), __fmul_rn(omb1, g[d]));
      mom[o] = m;
    }
    float v = Rhat;                       // before the first full step
#ifndef EA_NO_TGT                      // bench probes (wrong results)
    if (!(G0 <= 0.0f)) {
#else
    if (false) {
#endif
      const int t = adj[o];
      const float tn = n_tgt[t];
      const float Chat = __fdiv_rn(
          C[t], lut2[tn >= (float)(nlut - 1) ? nlut - 1 : (int)tn]);
      v = __fdiv_rn(__fmul_rn(Rhat, Chat), Gc);
    }
#ifdef EA_NO_DIV
    float upd = __fmul_rn(__fmul_rn(m, mden), __fadd_rn(v, eps));
#else
    float upd = __fdiv_rn(__fdiv_rn(m, mden), __fadd_rn(sqrtf(v), eps));
#endif
    if (!fired) upd = 0.0f;
    if (clip > 0.0f) {
      const float a = fabsf(upd);
      const unsigned ab = __float_as_uint(a);
      mx = ab > mx ? ab : mx;
      cnt += a > clip;
      upd = upd < -clip ? -clip : (upd > clip ? clip : upd);
    }
    p[o] = __fsub_rn(p[o], __fmul_rn(lr, upd));
  }
  if (zg != nullptr)
    for (int d = 0; d < D; d++) zg[row * D + d] = 0.0f;
  if (clip > 0.0f) {
    atomicMax((unsigned*)&stats[0], mx);
    if (cnt) atomicAdd(&stats[1], cnt);
  }
}

void chk(const at::Tensor& t, at::ScalarType st, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == st,
              name, ": expected a contiguous CUDA tensor of the right dtype");
}

void bump(const at::Tensor& t) { torch::autograd::impl::bump_version(t); }

void rows_launch(const at::Tensor& p, const at::Tensor& adj,
                 const at::Tensor& mom, const at::Tensor& Rr,
                 const at::Tensor& n_src, const at::Tensor& C,
                 const at::Tensor& n_tgt, const at::Tensor& G,
                 const at::Tensor& F, const at::Tensor& gF,
                 const at::Tensor& g2m, const at::Tensor& stats,
                 const at::Tensor& zero_g,
                 const at::Tensor& lut1, const at::Tensor& lut2, double lr,
                 double b1, double b2, double eps, double clip, double g_den,
                 bool all_fired) {
  chk(p, at::kFloat, "p");
  chk(adj, at::kInt, "adj");
  chk(mom, at::kFloat, "mom");
  chk(Rr, at::kFloat, "R");
  chk(n_src, at::kFloat, "n_src");
  chk(C, at::kFloat, "C");
  chk(n_tgt, at::kFloat, "n_tgt");
  chk(G, at::kFloat, "G");
  chk(F, at::kLong, "F");
  chk(gF, at::kFloat, "gF");
  chk(g2m, at::kFloat, "g2m");
  chk(lut1, at::kFloat, "lut1");
  chk(lut2, at::kFloat, "lut2");
  const long n = F.numel();
  const int D = p.size(1);
  TORCH_CHECK(lut1.numel() == lut2.numel() && lut1.numel() >= 2, "luts");
  TORCH_CHECK(p.dim() == 2 && adj.sizes() == p.sizes()
              && mom.sizes() == p.sizes() && Rr.numel() == p.size(0)
              && n_src.numel() == p.size(0) && n_tgt.numel() == C.numel()
              && G.numel() == 1 && gF.numel() == n * D && g2m.numel() == n,
              "ea_rows shapes");
  int* st = nullptr;
  if (clip > 0) {
    chk(stats, at::kInt, "stats");
    TORCH_CHECK(stats.numel() == 2, "stats: [2] int32");
    st = stats.data_ptr<int>();
  }
  float* zg = nullptr;
  if (zero_g.defined()) {
    chk(zero_g, at::kFloat, "zero_g");
    TORCH_CHECK(zero_g.sizes() == p.sizes(), "zero_g shape");
    zg = zero_g.data_ptr<float>();
  }
  if (n == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
#ifndef EA_T
#define EA_T 128
#endif
  auto al16 = [](const void* q) {
    return (reinterpret_cast<uintptr_t>(q) & 15) == 0;
  };
  const bool vec = D % 4 == 0 && al16(p.data_ptr()) && al16(mom.data_ptr())
                   && al16(adj.data_ptr()) && al16(gF.data_ptr())
                   && (zg == nullptr || al16(zg))
                   && !std::getenv("SEAM_EA_ROWS_SCALAR");
  auto rk = vec ? ea_rows_kernel<true> : ea_rows_kernel<false>;
  rk<<<(unsigned)((n + EA_T - 1) / EA_T), EA_T, 0, stream>>>(
      p.data_ptr<float>(), adj.data_ptr<int>(), mom.data_ptr<float>(),
      Rr.data_ptr<float>(), n_src.data_ptr<float>(), C.data_ptr<float>(),
      n_tgt.data_ptr<float>(), G.data_ptr<float>(), F.data_ptr<long>(),
      gF.data_ptr<float>(), g2m.data_ptr<float>(), st, zg,
      lut1.data_ptr<float>(), lut2.data_ptr<float>(), (int)lut1.numel(), n,
      D, (float)lr,
      (float)b1, (float)(1.0 - b1), (float)b2, (float)(1.0 - b2), (float)eps,
      (float)clip, (float)(1.0 / g_den), all_fired ? 1 : 0);
  bump(p);
  bump(mom);
  bump(Rr);
  bump(n_src);
  if (zg != nullptr) bump(zero_g);
}

}  // namespace

// Full step, the fired rows: per table a [rows] bool (the row has a
// nonzero gradient entry; a NaN counts, as in (g != 0).any(1)) and, in one
// [tables] int32 tensor, how many (one host read for all tables).
std::tuple<std::vector<at::Tensor>, at::Tensor> ea_fired(
    std::vector<at::Tensor> grads) {
  TORCH_CHECK(!grads.empty(), "ea_fired: no tables");
  std::vector<at::Tensor> out;
  at::Tensor counts = at::zeros(
      {(long)grads.size()}, grads[0].options().dtype(at::kInt));
  auto stream = at::cuda::getCurrentCUDAStream();
  for (size_t k = 0; k < grads.size(); k++) {
    const at::Tensor& g = grads[k];
    chk(g, at::kFloat, "grad");
    TORCH_CHECK(g.dim() == 2, "grad: [rows, D]");
    const long R = g.size(0);
    at::Tensor f = at::empty({R}, g.options().dtype(at::kBool));
    if (R > 0)
      ea_fired_kernel<<<(unsigned)((R + 255) / 256), 256, 0, stream>>>(
          g.data_ptr<float>(), f.data_ptr<bool>(),
          counts.data_ptr<int>() + k, R, (int)g.size(1));
    out.push_back(f);
  }
  return std::make_tuple(out, counts);
}

// s_n: [nt] fp32 zeros to accumulate into, or None (counts only)
void ea_targets(at::Tensor adj, at::Tensor F, at::Tensor g2,
                c10::optional<at::Tensor> s_n, at::Tensor c_i) {
  chk(adj, at::kInt, "adj");
  chk(F, at::kLong, "F");
  chk(g2, at::kFloat, "g2");
  chk(c_i, at::kInt, "c_i");
  const long n = F.numel();
  const int D = adj.size(1);
  TORCH_CHECK(g2.numel() == n * D, "ea_targets shapes");
  float* ps = nullptr;
  if (s_n.has_value()) {
    chk(*s_n, at::kFloat, "s_n");
    TORCH_CHECK(s_n->numel() == c_i.numel(), "s_n size");
    ps = s_n->data_ptr<float>();
  }
  if (n == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  const int nt = (int)c_i.numel();
  if (nt <= EA_PRIV_NT && !std::getenv("SEAM_EA_TARGETS_REF")) {
    int dev = 0, sms = 0;
    C10_CUDA_CHECK(cudaGetDevice(&dev));
    C10_CUDA_CHECK(cudaDeviceGetAttribute(
        &sms, cudaDevAttrMultiProcessorCount, dev));
    const long E = n * D;
    long per = (E + sms - 1) / sms;
    per = std::min<long>(std::max<long>(per, 1), 65535);
    const unsigned nb = (unsigned)((E + per - 1) / per);
    const size_t smem = size_t(nt) * 4 + size_t((nt + 1) / 2) * 4;
    static bool attr = false;
    if (!attr) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          ea_targets_priv_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
          int(size_t(EA_PRIV_NT) * 6)));
      attr = true;
    }
    ea_targets_priv_kernel<<<nb, 1024, smem, stream>>>(
        adj.data_ptr<int>(), F.data_ptr<long>(), g2.data_ptr<float>(), ps,
        c_i.data_ptr<int>(), n, D, nt, per);
  } else {
    ea_targets_kernel<<<(unsigned)((n * D + 255) / 256), 256, 0, stream>>>(
        adj.data_ptr<int>(), F.data_ptr<long>(), g2.data_ptr<float>(), ps,
        c_i.data_ptr<int>(), n, D);
  }
}

// C, n_tgt [nt]; G, gm one element each (G is written in place)
void ea_tick(at::Tensor C, at::Tensor n_tgt, at::Tensor s_n, at::Tensor c_i,
             at::Tensor G, at::Tensor gm, double b2) {
  chk(C, at::kFloat, "C");
  chk(n_tgt, at::kFloat, "n_tgt");
  chk(s_n, at::kFloat, "s_n");
  chk(c_i, at::kInt, "c_i");
  chk(G, at::kFloat, "G");
  chk(gm, at::kFloat, "gm");
  const long nt = C.numel();
  TORCH_CHECK(n_tgt.numel() == nt && s_n.numel() == nt && c_i.numel() == nt
              && G.numel() == 1 && gm.numel() == 1 && nt > 0,
              "ea_tick shapes");
  auto stream = at::cuda::getCurrentCUDAStream();
  ea_tick_kernel<<<(unsigned)((nt + 255) / 256), 256, 0, stream>>>(
      C.data_ptr<float>(), n_tgt.data_ptr<float>(), s_n.data_ptr<float>(),
      c_i.data_ptr<int>(), G.data_ptr<float>(), gm.data_ptr<float>(), nt,
      (float)b2, (float)(1.0 - b2));
  bump(C);
  bump(n_tgt);
  bump(G);
}

// one table; g2m = (gF * gF).mean(1) by torch; stats [2] int32 (zeroed
// here) receives the max |update| bits and the clipped count when clip > 0
void ea_rows(at::Tensor p, at::Tensor adj, at::Tensor mom, at::Tensor Rr,
             at::Tensor n_src, at::Tensor C, at::Tensor n_tgt, at::Tensor G,
             at::Tensor F, at::Tensor gF, at::Tensor g2m, at::Tensor stats,
             at::Tensor lut1, at::Tensor lut2, double lr, double b1,
             double b2, double eps, double clip, double g_den,
             bool all_fired) {
  if (clip > 0) stats.zero_();
  rows_launch(p, adj, mom, Rr, n_src, C, n_tgt, G, F, gF, g2m, stats,
              at::Tensor(), lut1, lut2, lr, b1, b2, eps, clip, g_den,
              all_fired);
}

// Tier micro-step, part 1: every table's gradient rows (or the given
// slices when rows is None), fp32 and contiguous, their squares, and max
// |g| over all of them as fp32 bits in a [1] int32 tensor (the caller's
// magnitude guard: one host read). rows must index every table (the
// kernel does not check, where index_select did).
std::tuple<std::vector<at::Tensor>, std::vector<at::Tensor>, at::Tensor>
ea_slices(std::vector<at::Tensor> grads, c10::optional<at::Tensor> rows) {
  TORCH_CHECK(!grads.empty(), "ea_slices: no tables");
  std::vector<at::Tensor> out, out2;
  at::Tensor mx = at::zeros({1}, grads[0].options().dtype(at::kInt));
  const long* pr = nullptr;
  if (rows.has_value()) {
    chk(*rows, at::kLong, "rows");
    pr = rows->data_ptr<long>();
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  for (auto& g0 : grads) {
    at::Tensor g = g0.to(at::kFloat).contiguous();
    TORCH_CHECK(g.is_cuda() && g.dim() == 2, "grad: a CUDA [rows, D]");
    const long n = pr != nullptr ? rows->numel() : g.size(0);
    const long D = g.size(1);
    at::Tensor gs = pr != nullptr ? at::empty({n, D}, g.options()) : g;
    at::Tensor g2 = at::empty({n, D}, g.options());
    if (n * D > 0)
      ea_gather_kernel<<<(unsigned)((n + 127) / 128), 128, 0, stream>>>(
          g.data_ptr<float>(), pr,
          pr != nullptr ? gs.data_ptr<float>() : nullptr,
          g2.data_ptr<float>(), (unsigned*)mx.data_ptr<int>(), n, (int)D);
    out.push_back(gs);
    out2.push_back(g2);
  }
  return std::make_tuple(out, out2, mx);
}

// Tier micro-step, part 2: the row update of every table (row statistics
// tick, targets and G frozen) with the stepped gradient rows zeroed
// (zero: the tables' .grad tensors, or empty). slices, g2s: ea_slices'.
// stats: per table a [2] int32; stat_buf, when given, is the one buffer
// they are all rows of (zeroed in one launch).
void ea_step_rows(std::vector<at::Tensor> ps, std::vector<at::Tensor> adjs,
                  std::vector<at::Tensor> moms, std::vector<at::Tensor> Rs,
                  std::vector<at::Tensor> n_srcs, std::vector<at::Tensor> Cs,
                  std::vector<at::Tensor> n_tgts, std::vector<at::Tensor> Gs,
                  at::Tensor rows, std::vector<at::Tensor> slices,
                  std::vector<at::Tensor> g2s,
                  std::vector<at::Tensor> stats,
                  c10::optional<at::Tensor> stat_buf,
                  std::vector<at::Tensor> zero,
                  at::Tensor lut1, at::Tensor lut2, double lr, double b1,
                  double b2, double eps, double clip, double g_den) {
  const size_t K = ps.size();
  TORCH_CHECK(adjs.size() == K && moms.size() == K && Rs.size() == K
              && n_srcs.size() == K && Cs.size() == K && n_tgts.size() == K
              && Gs.size() == K && slices.size() == K && g2s.size() == K
              && (clip <= 0 || stats.size() == K)
              && (zero.empty() || zero.size() == K), "ea_step_rows lists");
  at::Tensor none;
  if (clip > 0 && stat_buf.has_value()) stat_buf->zero_();
  for (size_t k = 0; k < K; k++) {
    at::Tensor g2m = g2s[k].mean(1);
    if (clip > 0 && !stat_buf.has_value()) stats[k].zero_();
    // the gradient rows are zeroed by the row kernel when the table is a
    // plain fp32 one, else by index_fill_
    const bool inl = !zero.empty() && zero[k].is_contiguous()
        && zero[k].scalar_type() == at::kFloat
        && zero[k].sizes() == ps[k].sizes();
    rows_launch(ps[k], adjs[k], moms[k], Rs[k], n_srcs[k], Cs[k], n_tgts[k],
                Gs[k], rows, slices[k], g2m, clip > 0 ? stats[k] : none,
                inl ? zero[k] : none, lut1, lut2, lr, b1, b2, eps, clip,
                g_den, false);
    if (!zero.empty() && !inl) zero[k].index_fill_(0, rows, 0);
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ea_fired", &ea_fired, "rows with a nonzero gradient, per table");
  m.def("ea_targets", &ea_targets, "per-target g^2 sums and in-edge counts");
  m.def("ea_tick", &ea_tick, "target statistics and G");
  m.def("ea_rows", &ea_rows, "row update of one table");
  m.def("ea_slices", &ea_slices, "gradient rows of every table + max |g|");
  m.def("ea_step_rows", &ea_step_rows, "tier micro-step of every table");
}

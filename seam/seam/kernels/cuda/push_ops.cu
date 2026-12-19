// The push MLP's site kernels (seam/push_mlp.py; loader and contract in
// seam/kernels/push_ops.py, which also says what was measured). One CTA
// per token each:
//
//   push_pull_fwd_hyb / push_pull_bwd_hyb (the default pull): per token
//                  the CSR walk below or the push-side lookup, whichever
//                  visits fewer edges (pick_csr; section "pull, hybrid").
//   push_pull_fwd  (SEAM_PUSH_PULL=csr-ref; the hybrid's CSR branch has
//                  the same arithmetic)
//                  z at the selected outputs: each selected (token, j)
//                  walks the edges into j through the inverse push table
//                  (CSR: `order` = edge ids sorted by target, stable, and
//                  `start` [m_out + 1]); an edge's neuron is found in the
//                  token's kept list (staged in shared memory, ascending,
//                  sentinel-padded) by binary search. Sums in ascending
//                  edge-id order: deterministic.
//   push_pull_bwd  from dz: the forward's CSR walk; on a hit dh[pos] +=
//                  push_w dz (shared-memory fp32 atomics) and d push_w +=
//                  h dz (global fp32 atomics): gradients, whose sums DDP
//                  averages; the order of the adds is not fixed.
//                  (A neuron-side gather was 8x slower on FRESH wiring,
//                  ~10x faster on trained wiring: the hybrid.)
//   push_select    the selection for beta not statically 0 (push_mlp.py
//                  select_general): the gate scores p and the pushes' z are
//                  summed per distinct target in the token's CTA, then the
//                  top k_out by key = max(p + beta z, 0) (gate candidates)
//                  or beta z if > 0 (pushed targets that are not gate
//                  candidates), equal keys by ascending id.
//
// push_select, how. Two bitmaps over the m_out target ids (16 KB each at
// 2^17): G marks the gate candidates (slot (i, s): adj[idx_i, s], weight
// gadj[idx_i, s] x_hat_i, x_hat the site's rmsnorm), P the pushed targets
// that are not in G. A prefix popcount turns a bit into a dense rank (the
// rank order is the id order), as in agg_select.cu's agg_bitmap: phase G
// ranks the gate ids and sums p and the pushes landing on them at the
// rank; phase P (the prefix array reused) ranks and sums the pushed-only
// targets. The sums are fixed point (agg_select.cu fix_add: an integer
// pair, two 32-bit atomicAdds, scaled by the token's largest |term|), so
// they do not depend on arrival order. The selection is an 8-level radix
// select (one 256-bin shared histogram per byte) over 64-bit composite
// keys (fp32 bits of the key << 32 | 0xFFFFFFFF - id): every composite is
// distinct, so the k_out-th largest is one exact threshold and equal keys
// go to the smaller id. The selected (at most k_out) are put in id order
// by counting the smaller ids among them. A token with fewer than k_out
// candidates fills the tail with id m_out, key -2 (the reference instead
// pads with non-representative duplicate gate slots first; with >= k_out
// distinct gate candidates per token, always so at the recipe's 512+ gate
// slots, the two agree).
//
// Shared memory of push_select: 3 x m_out / 8 bytes (bitmaps + prefix) +
// 20 B per gate slot + 12 B per push slot + small; at m_out = 2^17, 1024
// gate slots and 256 kept neurons x 32 slots: ~172 KB, one CTA of 1024
// threads per SM. push_ops.select_fits() checks it; the caller falls back
// to the torch path when it does not fit.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include "tree_sum.cuh"

#include <map>
#include <mutex>

namespace {

constexpr int PT = 1024;          // push_select threads per CTA
constexpr int PW = PT / 32;

__device__ __forceinline__ int lower_bound_i(const int* a, int n, int x) {
  int lo = 0, hi = n;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (a[mid] < x) lo = mid + 1; else hi = mid;
  }
  return lo;
}

// ------------------------------------------------------------- pull fwd ----
__global__ void push_pull_fwd_kernel(const int* __restrict__ oi, int KO,
                                     const int* __restrict__ nidx,
                                     const float* __restrict__ h, int KN,
                                     const int* __restrict__ order,
                                     const int* __restrict__ start,
                                     const float* __restrict__ pw, int C,
                                     int m_out, float* __restrict__ z) {
  extern __shared__ int sm_pf[];
  int* s_n = sm_pf;
  float* s_h = reinterpret_cast<float*>(sm_pf + KN);
  const int n = blockIdx.x;
  for (int i = threadIdx.x; i < KN; i += blockDim.x) {
    s_n[i] = nidx[size_t(n) * KN + i];
    s_h[i] = h[size_t(n) * KN + i];
  }
  __syncthreads();
  for (int q = threadIdx.x; q < KO; q += blockDim.x) {
    const int j = oi[size_t(n) * KO + q];
    float acc = 0.0f;
    if (j >= 0 && j < m_out) {
      const int e1 = start[j + 1];
      for (int e = start[j]; e < e1; e++) {
        const int eid = order[e];
        const int nn = eid / C;
        const int p = lower_bound_i(s_n, KN, nn);
        if (p < KN && s_n[p] == nn)
          acc = __fadd_rn(acc, __fmul_rn(pw[eid], s_h[p]));
      }
    }
    z[size_t(n) * KO + q] = acc;
  }
}

// ------------------------------------------------------------- pull bwd ----
__global__ void push_pull_bwd_kernel(const int* __restrict__ oi, int KO,
                                     const int* __restrict__ nidx,
                                     const float* __restrict__ h, int KN,
                                     const float* __restrict__ dz,
                                     const int* __restrict__ order,
                                     const int* __restrict__ start,
                                     const float* __restrict__ pw, int C,
                                     int m_out, float* __restrict__ dh,
                                     float* __restrict__ dw) {
  extern __shared__ int sm_pb[];
  int* s_n = sm_pb;
  float* s_h = reinterpret_cast<float*>(sm_pb + KN);
  float* s_dh = s_h + KN;
  const int n = blockIdx.x;
  for (int i = threadIdx.x; i < KN; i += blockDim.x) {
    s_n[i] = nidx[size_t(n) * KN + i];
    s_h[i] = h[size_t(n) * KN + i];
    s_dh[i] = 0.0f;
  }
  __syncthreads();
  for (int q = threadIdx.x; q < KO; q += blockDim.x) {
    const int j = oi[size_t(n) * KO + q];
    const float g = dz[size_t(n) * KO + q];
    if (g == 0.0f || j < 0 || j >= m_out) continue;
    const int e1 = start[j + 1];
    for (int e = start[j]; e < e1; e++) {
      const int eid = order[e];
      const int nn = eid / C;
      const int p = lower_bound_i(s_n, KN, nn);
      if (p < KN && s_n[p] == nn) {
        atomicAdd(&s_dh[p], __fmul_rn(pw[eid], g));
        atomicAdd(&dw[eid], __fmul_rn(s_h[p], g));
      }
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < KN; i += blockDim.x)
    dh[size_t(n) * KN + i] = s_dh[i];
}

// --------------------------------------------------------------- select ----
// fixed-point sums (agg_select.cu fix_params / fix_add / fix_get)
struct Fix { int sh; int lo_bits; };

__device__ __forceinline__ Fix fix_params(unsigned maxbits, int idx_bits) {
  const int e = int(maxbits >> 23) - 127;
  Fix f;
  f.lo_bits = 32 - idx_bits;
  f.sh = (62 - 2 * idx_bits) - 1 - e;
  return f;
}

__device__ __forceinline__ double exp2i(int k) {
  return __longlong_as_double(static_cast<long long>(1023 + k) << 52);
}

__device__ __forceinline__ void fix_add(int* hi, unsigned* lo, float w,
                                        const Fix& f) {
  const long long q = llrint(double(w) * exp2i(f.sh));
  atomicAdd(hi, int(q >> f.lo_bits));
  atomicAdd(lo, unsigned(q & ((1ll << f.lo_bits) - 1)));
}

__device__ __forceinline__ float fix_get(int hi, unsigned lo, const Fix& f) {
  const long long q = (static_cast<long long>(hi) << f.lo_bits)
                      + static_cast<long long>(lo);
  return float(double(q) * exp2i(-f.sh));
}

__device__ __forceinline__ void fold_prefix(const int* s_wt, int* s_wt2) {
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    const int v = lane < PW ? s_wt[lane] : 0;
    int inc = v;
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += u;
    }
    if (lane < PW) s_wt2[lane] = inc - v;
    if (lane == 31) s_wt2[PW] = inc;
  }
}

__device__ __noinline__ unsigned block_max(unsigned v, int* s_wt,
                                           int* s_wt2) {
  for (int o = 16; o; o >>= 1)
    v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
  if ((threadIdx.x & 31) == 0) s_wt[threadIdx.x >> 5] = int(v);
  __syncthreads();
  if (threadIdx.x < 32) {
    unsigned m = threadIdx.x < PW ? unsigned(s_wt[threadIdx.x]) : 0u;
    for (int o = 16; o; o >>= 1)
      m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (threadIdx.x == 0) s_wt2[PW] = int(m);
  }
  __syncthreads();
  const unsigned m = unsigned(s_wt2[PW]);
  __syncthreads();
  return m;
}

// pre[w] = number of set bits in bm[0 .. w); returns the total
__device__ __noinline__ int prefix_popc(const unsigned* bm, int* pre,
                                        int NW, int* s_wt, int* s_wt2) {
  const int CH = (NW + PT - 1) / PT;
  const int c0 = min(NW, int(threadIdx.x) * CH), c1 = min(NW, c0 + CH);
  int local = 0;
  for (int w = c0; w < c1; w++) local += __popc(bm[w]);
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
  int inc = local;
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += v;
  }
  if (lane == 31) s_wt[wp] = inc;
  __syncthreads();
  fold_prefix(s_wt, s_wt2);
  __syncthreads();
  const int total = s_wt2[PW];
  int run = s_wt2[wp] + inc - local;
  for (int w = c0; w < c1; w++) {
    pre[w] = run;
    run += __popc(bm[w]);
  }
  __syncthreads();
  return total;
}

__device__ __forceinline__ bool bm_has(const unsigned* bm, int id) {
  return (bm[id >> 5] >> (id & 31)) & 1u;
}

__device__ __forceinline__ int bm_rank(const unsigned* bm, const int* pre,
                                       int id) {
  const unsigned bit = 1u << (id & 31);
  return pre[id >> 5] + __popc(bm[id >> 5] & (bit - 1u));
}

__device__ __forceinline__ int ceil_log2p1(int n) {   // bits to count n
  return 32 - __clz(unsigned(max(n, 1)));
}

struct SelSmem {
  int K, KN, U, P, KO, NW;
};

__host__ __device__ __forceinline__ size_t al16(size_t x) {
  return (x + 15) & ~size_t(15);
}

__host__ __device__ __forceinline__ size_t sel_bytes(int K, int KN, int U,
                                                     int P, int KO, int NW) {
  return al16(size_t(K) * 4) * 2 + al16(size_t(KN) * 4) * 2
         + al16(size_t(PT) * 4) + al16(size_t(NW) * 4) * 3
         + al16(size_t(U) * 4) * 5 + al16(size_t(P) * 4) * 3
         + al16(size_t(KO) * 4) * 3 + al16(size_t(PW + 1) * 4) * 2
         + al16(256 * 4) + 64;
}

// PI: pushes cached in registers per thread (0 = re-gathered every pass)
template <int PI>
__global__ __launch_bounds__(PT, 1) void push_select_kernel(
    const int* __restrict__ idx, const float* __restrict__ val, int K,
    const float* __restrict__ gain, const int* __restrict__ adj,
    const float* __restrict__ gadj, int Dg, float eps,
    const int* __restrict__ nidx, const float* __restrict__ h, int KN,
    const int* __restrict__ pb, const float* __restrict__ pw, int C, int nh,
    const float* __restrict__ beta_p, int KO, int m_out, int NW, int P,
    int* __restrict__ oi, float* __restrict__ og, float* __restrict__ ores,
    float* __restrict__ okey, int stop) {
  extern __shared__ __align__(16) unsigned char smem[];
  const int U = K * Dg;
  const int NP = KN * C;
  size_t off = 0;
#define CARVE(T, name, cnt)                                               \
  T* name = reinterpret_cast<T*>(smem + off);                             \
  off += al16(size_t(cnt) * 4);
  CARVE(int, s_idx, K)
  CARVE(float, s_val, K)
  CARVE(int, s_n, KN)
  CARVE(float, s_h, KN)
  CARVE(float, s_red, PT)
  CARVE(unsigned, s_bg, NW)
  CARVE(unsigned, s_bp, NW)
  CARVE(int, s_pre, NW)
  CARVE(int, s_ghi, U)          // p fixed point, then p as float
  CARVE(unsigned, s_glo, U)
  CARVE(int, s_zhi, U)          // z fixed point, then the key as float
  CARVE(unsigned, s_zlo, U)
  CARVE(int, s_gid, U)
  CARVE(int, s_phi, P)
  CARVE(unsigned, s_plo, P)
  CARVE(int, s_pid, P)
  CARVE(int, s_sid, KO)
  CARVE(float, s_sp, KO)
  CARVE(float, s_sk, KO)
  CARVE(int, s_wt, PW + 1)
  CARVE(int, s_wt2, PW + 1)
  CARVE(unsigned, s_hist, 256)
  CARVE(unsigned, s_misc, 16)
#undef CARVE
  const int n = blockIdx.x;
  const int t = threadIdx.x;
  const float beta = *beta_p;

  // ---- stage the stream and the kept list; rms; clear the bitmaps -------
  float sq = 0.0f;
  if (t < K) {
    s_idx[t] = idx[size_t(n) * K + t];
    const float v = val[size_t(n) * K + t];
    s_val[t] = v;
    sq = v * v;
  }
  s_red[t] = sq;
  for (int i = t; i < KN; i += PT) {
    s_n[i] = nidx[size_t(n) * KN + i];
    s_h[i] = h[size_t(n) * KN + i];
  }
  for (int i = t; i < NW; i += PT) { s_bg[i] = 0u; s_bp[i] = 0u; }
  if (t < 16) s_misc[t] = 0u;
  const float r = 1.0f / sqrtf(fmaxf(tree_sum_exact<PT>(s_red) / K, 1e-30f)
                               + eps);
  // (tree_sum_exact starts and ends with a barrier)

  // ---- pass 1: mark the gate ids; the largest |term| of p and of z --------
  unsigned mxg = 0u, mxz = 0u;
  for (int u = t; u < U; u += PT) {
    const int i = u / Dg, s = u - i * Dg;
    const int row = s_idx[i];
    const int id = adj[size_t(row) * Dg + s];
    if (id < 0 || id >= m_out) continue;
    const float w = gadj[size_t(row) * Dg + s]
                    * (s_val[i] * r * gain[row]);
    const unsigned bit = 1u << (id & 31);
    if (!(s_bg[id >> 5] & bit)) atomicOr(&s_bg[id >> 5], bit);
    mxg = max(mxg, __float_as_uint(fabsf(w)));
  }
  // a push: (target, w = push_w h) of slot q, false for the sentinel's
  auto load_push = [&](int q, int& tj, float& w) -> bool {
    const int a = q / C, s = q - a * C;
    const int nn = s_n[a];
    if (nn < 0 || nn >= nh) return false;
    tj = pb[size_t(nn) * C + s];
    if (tj < 0 || tj >= m_out) return false;
    w = __fmul_rn(pw[size_t(nn) * C + s], s_h[a]);
    return true;
  };
  constexpr int PIR = PI > 0 ? PI : 1;
  int ptj[PIR];
  float pwv[PIR];
  if (PI > 0) {
#pragma unroll
    for (int j = 0; j < PIR; j++) {
      const int q = j * PT + t;
      if (!(q < NP && load_push(q, ptj[j], pwv[j]))) ptj[j] = -1;
    }
  }
  auto for_push = [&](auto&& f) {
    if (PI > 0) {
#pragma unroll
      for (int j = 0; j < PIR; j++)
        if (ptj[j] >= 0) f(ptj[j], pwv[j]);
    } else {
      for (int q = t; q < NP; q += PT) {
        int tj;
        float w;
        if (load_push(q, tj, w)) f(tj, w);
      }
    }
  };
  for_push([&](int, float w) {
    mxz = max(mxz, __float_as_uint(fabsf(w)));
  });
  __syncthreads();
  mxg = block_max(mxg, s_wt, s_wt2);
  mxz = block_max(mxz, s_wt, s_wt2);
  const Fix fg = fix_params(mxg, ceil_log2p1(U));
  const Fix fz = fix_params(mxz, ceil_log2p1(NP));
  if (stop == 1) return;
  const int Gn = prefix_popc(s_bg, s_pre, NW, s_wt, s_wt2);
  for (int i = t; i < Gn; i += PT) {
    s_ghi[i] = 0; s_glo[i] = 0u; s_zhi[i] = 0; s_zlo[i] = 0u;
  }
  __syncthreads();

  if (stop == 2) return;
  // ---- pass 2: p and the pushes onto gate ids at the gate rank; mark the
  // pushed-only targets
  for (int u = t; u < U; u += PT) {
    const int i = u / Dg, s = u - i * Dg;
    const int row = s_idx[i];
    const int id = adj[size_t(row) * Dg + s];
    if (id < 0 || id >= m_out) continue;
    const float w = gadj[size_t(row) * Dg + s]
                    * (s_val[i] * r * gain[row]);
    const int rk = bm_rank(s_bg, s_pre, id);
    if (w != 0.0f) fix_add(&s_ghi[rk], &s_glo[rk], w, fg);
    s_gid[rk] = id;
  }
  for_push([&](int tj, float w) {
    if (bm_has(s_bg, tj)) {
      const int rk = bm_rank(s_bg, s_pre, tj);
      if (w != 0.0f) fix_add(&s_zhi[rk], &s_zlo[rk], w, fz);
    } else {
      const unsigned bit = 1u << (tj & 31);
      if (!(s_bp[tj >> 5] & bit)) atomicOr(&s_bp[tj >> 5], bit);
    }
  });
  __syncthreads();
  // gate keys: p and key as floats in place of their fixed-point words
  for (int i = t; i < Gn; i += PT) {
    const float p = fix_get(s_ghi[i], s_glo[i], fg);
    const float z = fix_get(s_zhi[i], s_zlo[i], fz);
    const float k = fmaxf(__fadd_rn(p, __fmul_rn(beta, z)), 0.0f);
    s_ghi[i] = __float_as_int(p);
    s_zhi[i] = __float_as_int(k);
  }
  if (stop == 3) return;
  // ---- phase P: rank and sum the pushed-only targets (prefix reused) -----
  const int Pn = prefix_popc(s_bp, s_pre, NW, s_wt, s_wt2);
  for (int i = t; i < Pn; i += PT) { s_phi[i] = 0; s_plo[i] = 0u; }
  __syncthreads();
  for_push([&](int tj, float w) {
    if (!bm_has(s_bp, tj)) return;
    const int rk = bm_rank(s_bp, s_pre, tj);
    if (w != 0.0f) fix_add(&s_phi[rk], &s_plo[rk], w, fz);
    s_pid[rk] = tj;
  });
  __syncthreads();
  // pushed-only keys beta z (> 0 or not a candidate), as floats in place
  for (int i = t; i < Pn; i += PT) {
    const float z = fix_get(s_phi[i], s_plo[i], fz);
    s_phi[i] = __float_as_int(__fmul_rn(beta, z));
  }
  __syncthreads();

  if (stop == 4) return;
  // ---- select: the KO largest composite keys --------------------------------
  const int NC = Gn + Pn;
  auto comp = [&](int c) -> unsigned long long {
    float k;
    int id;
    if (c < Gn) {
      k = __int_as_float(s_zhi[c]);
      id = s_gid[c];
    } else {
      k = __int_as_float(s_phi[c - Gn]);
      id = s_pid[c - Gn];
      if (!(k > 0.0f)) return 0ull;
    }
    if (!(k >= 0.0f)) return 0ull;          // NaN
    return (static_cast<unsigned long long>(__float_as_uint(k)) << 32)
           | static_cast<unsigned long long>(0xFFFFFFFFu - unsigned(id));
  };
  int cnt_local = 0;
  for (int c = t; c < NC; c += PT) cnt_local += comp(c) != 0ull;
  if (cnt_local) atomicAdd(&s_misc[0], unsigned(cnt_local));
  __syncthreads();
  const int ncand = int(s_misc[0]);
  unsigned long long thr = 1ull;
  if (ncand > KO) {
    unsigned long long pref = 0ull;
    unsigned need = unsigned(KO);
    for (int L = 7; L >= 0; L--) {
      if (t < 256) s_hist[t] = 0u;
      __syncthreads();
      const int sh = 8 * L;
      for (int c = t; c < NC; c += PT) {
        const unsigned long long ck = comp(c);
        if (ck == 0ull) continue;
        if (L == 7 || (ck >> (sh + 8)) == (pref >> (sh + 8)))
          atomicAdd(&s_hist[unsigned(ck >> sh) & 255u], 1u);
      }
      __syncthreads();
      if (t < 32) {
        const int lane = t;
        unsigned b8[8];
        unsigned lane_sum = 0;
#pragma unroll
        for (int q = 7; q >= 0; q--) {
          b8[q] = s_hist[lane * 8 + q] + lane_sum;
          lane_sum = b8[q];
        }
        unsigned suf = lane_sum;
        for (int s = 1; s < 32; s <<= 1) {
          const unsigned o = __shfl_down_sync(0xffffffffu, suf, s);
          if (lane + s < 32) suf += o;
        }
        int best = -1;
        unsigned best_excl = 0;
#pragma unroll
        for (int q = 7; q >= 0; q--) {
          const unsigned incl = b8[q] + (suf - lane_sum);
          if (best < 0 && incl >= need) {
            best = lane * 8 + q;
            best_excl = incl - s_hist[best];
          }
        }
        int wl = best >= 0 ? lane : -1;
        for (int s = 1; s < 32; s <<= 1)
          wl = max(wl, __shfl_down_sync(0xffffffffu, wl, s));
        wl = __shfl_sync(0xffffffffu, wl, 0);
        if (lane == wl && best >= 0) {
          s_misc[1] = unsigned(best);
          s_misc[2] = best_excl;
          s_misc[4] = s_hist[best];
        }
      }
      __syncthreads();
      pref |= static_cast<unsigned long long>(s_misc[1]) << sh;
      need -= s_misc[2];
      // the whole threshold bin is taken: every candidate whose prefix is
      // >= pref is selected (lower bytes 0), exactly KO of them
      const bool done = s_misc[4] == need;
      __syncthreads();
      if (done) break;
    }
    thr = pref;
  }
  if (stop == 5) return;
  // ---- emit, in id order -------------------------------------------------
  for (int c = t; c < NC; c += PT) {
    const unsigned long long ck = comp(c);
    if (ck == 0ull || ck < thr) continue;
    const int slot = int(atomicAdd(&s_misc[3], 1u));
    if (slot >= KO) continue;                 // cannot happen (unique keys)
    if (c < Gn) {
      s_sid[slot] = s_gid[c];
      s_sp[slot] = __int_as_float(s_ghi[c]);
      s_sk[slot] = __int_as_float(s_zhi[c]);
    } else {
      s_sid[slot] = s_pid[c - Gn];
      s_sp[slot] = 0.0f;
      s_sk[slot] = __int_as_float(s_phi[c - Gn]);
    }
  }
  __syncthreads();
  const int ns = min(int(s_misc[3]), KO);
  for (int q = t; q < ns; q += PT) {
    const int id = s_sid[q];
    int pos = 0;
    for (int j = 0; j < ns; j++) pos += s_sid[j] < id;
    const int ip = lower_bound_i(s_idx, K, id);
    const size_t o = size_t(n) * KO + pos;
    oi[o] = id;
    og[o] = s_sp[q];
    ores[o] = (ip < K && s_idx[ip] == id) ? s_val[ip] : 0.0f;
    okey[o] = s_sk[q];
  }
  for (int q = ns + t; q < KO; q += PT) {
    const size_t o = size_t(n) * KO + q;
    oi[o] = m_out;
    og[o] = 0.0f;
    ores[o] = 0.0f;
    okey[o] = -2.0f;
  }
}

// ----------------------------------------------- pull, hybrid (default) ----
// push_pull_fwd_hyb / _bwd_hyb: per token (one CTA) either the CSR walk
// above (same arithmetic, inlined) or the PUSH SIDE below, whichever visits
// fewer edges (pick_csr); the two give the same z / dh / d push_w at fp32
// rounding, each run-to-run deterministic (z; dh on the push side).
// THE PUSH SIDE. The same z / dh / d push_w as push_pull_fwd / _bwd, with
// the work turned around: every live kept neuron's C push slots are looked
// up (binary
// search) in the token's ascending selected list held in shared memory.
// Cost ~ kept x C per token, independent of the selected outputs'
// in-degree (which push rewiring grows: kernels/push_ops.py MEASURED).
// One warp per kept neuron, a lane per push slot (strided when C > 32).
// A target that is selected more than once (a run of equal ids in oi)
// adds to every member of the run, as the CSR walk does.
//   fwd: z by fixed-point sums (fix_add, as push_select's: an integer
//        pair per selected output, scaled by the token's largest |term|
//        among the hits, found in a first pass): independent of the
//        order of the adds, so run-to-run deterministic.
//   bwd: dh per kept neuron = its lanes' sums folded by a fixed xor
//        shuffle tree (deterministic; the CSR walk's dh was a
//        shared-memory atomic sum); d push_w by global fp32 atomics, one
//        per hit, exactly the CSR walk's adds.

constexpr int PP = 256;           // the hybrid pull kernels: threads per CTA
constexpr int NWP = PP / 32;

__device__ __forceinline__ unsigned warp_max_u(unsigned v) {
  for (int o = 16; o; o >>= 1)
    v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// The per-token choice (mode 0): the CSR walk visits, per selected id, its
// in-degree's edges (serially, one thread per selected id); the push side
// visits KN_live x C push slots (a warp per neuron). A CSR edge visit
// costs ~2.5x (fwd) to ~4.5x (bwd) a push slot visit (B200,
// 5% of the push slots on popular targets: 3.3k edges vs 8k slots per token),
// so the CSR walk is taken when 4 x its edges <= the push side's slots.
// Integer sums: deterministic. True = the CSR walk.
// mode 1 = always the CSR walk, 2 = always the push side. s_cnt: 2 ints.
constexpr int CSR_VISIT_COST = 4;
constexpr int HIT_CAP = 2048;     // push-side fwd: hits listed per token
__device__ __forceinline__ bool pick_csr(int mode, const int* s_oi, int KO,
                                         const int* s_n, int KN, int nh,
                                         int C, const int* start, int m_out,
                                         int* s_cnt) {
  if (mode != 0) return mode == 1;
  if (threadIdx.x < 2) s_cnt[threadIdx.x] = 0;
  __syncthreads();
  int deg = 0, live = 0;
  for (int q = threadIdx.x; q < KO; q += PP) {
    const int j = s_oi[q];
    if (j >= 0 && j < m_out) deg += start[j + 1] - start[j];
  }
  for (int i = threadIdx.x; i < KN; i += PP) live += (s_n[i] < nh);
  for (int o = 16; o; o >>= 1) {
    deg += __shfl_xor_sync(0xffffffffu, deg, o);
    live += __shfl_xor_sync(0xffffffffu, live, o);
  }
  if ((threadIdx.x & 31) == 0) {
    atomicAdd(&s_cnt[0], deg);
    atomicAdd(&s_cnt[1], live);
  }
  __syncthreads();
  return s_cnt[0] * CSR_VISIT_COST <= s_cnt[1] * C;
}

__global__ __launch_bounds__(PP) void push_pull_fwd_hyb_kernel(
    const int* __restrict__ oi, int KO, const int* __restrict__ nidx,
    const float* __restrict__ h, int KN, const int* __restrict__ order,
    const int* __restrict__ start, const int* __restrict__ pb,
    const float* __restrict__ pw, int C, int nh, int m_out, int idx_bits,
    int mode, float* __restrict__ z) {
  extern __shared__ __align__(16) unsigned char smem_pp[];
  int* s_oi = reinterpret_cast<int*>(smem_pp);
  int* s_hi = s_oi + KO;
  unsigned* s_lo = reinterpret_cast<unsigned*>(s_hi + KO);
  int* s_n = reinterpret_cast<int*>(s_lo + KO);
  float* s_h = reinterpret_cast<float*>(s_n + KN);
  unsigned* s_mx = reinterpret_cast<unsigned*>(s_h + KN);   // NWP + 1
  int* s_cnt = reinterpret_cast<int*>(s_mx + NWP + 1);      // 3
  int* s_hp = s_cnt + 3;                                    // HIT_CAP
  float* s_hw = reinterpret_cast<float*>(s_hp + HIT_CAP);   // HIT_CAP
  const int n = blockIdx.x;
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
  for (int q = threadIdx.x; q < KO; q += PP) {
    s_oi[q] = oi[size_t(n) * KO + q];
    s_hi[q] = 0;
    s_lo[q] = 0u;
  }
  for (int i = threadIdx.x; i < KN; i += PP) {
    s_n[i] = nidx[size_t(n) * KN + i];
    s_h[i] = h[size_t(n) * KN + i];
  }
  __syncthreads();
  if (pick_csr(mode, s_oi, KO, s_n, KN, nh, C, start, m_out, s_cnt)) {
    // the CSR walk: push_pull_fwd_kernel's arithmetic (ascending edge ids)
    for (int q = threadIdx.x; q < KO; q += PP) {
      const int j = s_oi[q];
      float acc = 0.0f;
      if (j >= 0 && j < m_out) {
        const int e1 = start[j + 1];
        for (int e = start[j]; e < e1; e++) {
          const int eid = order[e];
          const int nn = eid / C;
          const int p = lower_bound_i(s_n, KN, nn);
          if (p < KN && s_n[p] == nn)
            acc = __fadd_rn(acc, __fmul_rn(pw[eid], s_h[p]));
        }
      }
      z[size_t(n) * KO + q] = acc;
    }
    return;
  }
  // the push side, pass 1: the hits (first selected position, term) into
  // a shared list (slot order arbitrary: the fixed-point sums do not
  // depend on it) and the largest |term|
  if (threadIdx.x == 0) s_cnt[2] = 0;
  __syncthreads();
  unsigned mx = 0u;
  for (int i = wp; i < KN; i += NWP) {
    const int nn = s_n[i];
    if (nn < 0 || nn >= nh) continue;
    const float hv = s_h[i];
    for (int s = lane; s < C; s += 32) {
      const int t = pb[size_t(nn) * C + s];
      const int p = lower_bound_i(s_oi, KO, t);
      if (p < KO && s_oi[p] == t) {
        const float w = __fmul_rn(pw[size_t(nn) * C + s], hv);
        mx = max(mx, __float_as_uint(fabsf(w)));
        const int slot = atomicAdd(&s_cnt[2], 1);
        if (slot < HIT_CAP) {
          s_hp[slot] = p;
          s_hw[slot] = w;
        }
      }
    }
  }
  mx = warp_max_u(mx);
  if (lane == 0) s_mx[wp] = mx;
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned m = 0u;
    for (int w = 0; w < NWP; w++) m = max(m, s_mx[w]);
    s_mx[NWP] = m;
  }
  __syncthreads();
  const unsigned maxbits = s_mx[NWP];
  const Fix f = fix_params(maxbits, idx_bits);
  const int nhit = s_cnt[2];
  if (maxbits != 0u && nhit <= HIT_CAP) {
    // pass 2: the fixed-point sums from the hit list
    for (int k = threadIdx.x; k < nhit; k += PP) {
      int p = s_hp[k];
      const int t = s_oi[p];
      const float w = s_hw[k];
      for (; p < KO && s_oi[p] == t; p++)
        fix_add(&s_hi[p], &s_lo[p], w, f);
    }
  } else if (maxbits != 0u) {
    // pass 2, the list overflowed: the fixed-point sums by a re-scan
    for (int i = wp; i < KN; i += NWP) {
      const int nn = s_n[i];
      if (nn < 0 || nn >= nh) continue;
      const float hv = s_h[i];
      for (int s = lane; s < C; s += 32) {
        const int t = pb[size_t(nn) * C + s];
        int p = lower_bound_i(s_oi, KO, t);
        if (p < KO && s_oi[p] == t) {
          const float w = __fmul_rn(pw[size_t(nn) * C + s], hv);
          for (; p < KO && s_oi[p] == t; p++)
            fix_add(&s_hi[p], &s_lo[p], w, f);
        }
      }
    }
  }
  __syncthreads();
  for (int q = threadIdx.x; q < KO; q += PP)
    z[size_t(n) * KO + q] =
        maxbits != 0u ? fix_get(s_hi[q], s_lo[q], f) : 0.0f;
}

__global__ __launch_bounds__(PP) void push_pull_bwd_hyb_kernel(
    const int* __restrict__ oi, int KO, const int* __restrict__ nidx,
    const float* __restrict__ h, int KN, const float* __restrict__ dz,
    const int* __restrict__ order, const int* __restrict__ start,
    const int* __restrict__ pb, const float* __restrict__ pw, int C, int nh,
    int m_out, int mode, float* __restrict__ dh, float* __restrict__ dw) {
  extern __shared__ __align__(16) unsigned char smem_pq[];
  int* s_oi = reinterpret_cast<int*>(smem_pq);
  float* s_dz = reinterpret_cast<float*>(s_oi + KO);
  int* s_n = reinterpret_cast<int*>(s_dz + KO);
  float* s_h = reinterpret_cast<float*>(s_n + KN);
  float* s_dh = s_h + KN;
  int* s_cnt = reinterpret_cast<int*>(s_dh + KN);           // 2
  const int n = blockIdx.x;
  const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
  for (int q = threadIdx.x; q < KO; q += PP) {
    s_oi[q] = oi[size_t(n) * KO + q];
    s_dz[q] = dz[size_t(n) * KO + q];
  }
  for (int i = threadIdx.x; i < KN; i += PP) {
    s_n[i] = nidx[size_t(n) * KN + i];
    s_h[i] = h[size_t(n) * KN + i];
    s_dh[i] = 0.0f;
  }
  __syncthreads();
  if (pick_csr(mode, s_oi, KO, s_n, KN, nh, C, start, m_out, s_cnt)) {
    // the CSR walk: push_pull_bwd_kernel's arithmetic
    for (int q = threadIdx.x; q < KO; q += PP) {
      const int j = s_oi[q];
      const float g = s_dz[q];
      if (g == 0.0f || j < 0 || j >= m_out) continue;
      const int e1 = start[j + 1];
      for (int e = start[j]; e < e1; e++) {
        const int eid = order[e];
        const int nn = eid / C;
        const int p = lower_bound_i(s_n, KN, nn);
        if (p < KN && s_n[p] == nn) {
          atomicAdd(&s_dh[p], __fmul_rn(pw[eid], g));
          atomicAdd(&dw[eid], __fmul_rn(s_h[p], g));
        }
      }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < KN; i += PP)
      dh[size_t(n) * KN + i] = s_dh[i];
    return;
  }
  // the push side: a warp per kept neuron, dh by a fixed shuffle tree
  for (int i = wp; i < KN; i += NWP) {
    const int nn = s_n[i];
    float acc = 0.0f;
    if (nn >= 0 && nn < nh) {
      const float hv = s_h[i];
      for (int s = lane; s < C; s += 32) {
        const int t = pb[size_t(nn) * C + s];
        int p = lower_bound_i(s_oi, KO, t);
        if (p < KO && s_oi[p] == t) {
          const size_t e = size_t(nn) * C + s;
          const float w = pw[e];
          for (; p < KO && s_oi[p] == t; p++) {
            const float g = s_dz[p];
            if (g == 0.0f) continue;
            acc = __fadd_rn(acc, __fmul_rn(w, g));
            atomicAdd(&dw[e], __fmul_rn(hv, g));
          }
        }
      }
    }
    for (int o = 16; o; o >>= 1)
      acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
    if (lane == 0) dh[size_t(n) * KN + i] = acc;
  }
}

template <typename Kern>
void set_smem(Kern kernel, size_t bytes) {
  static std::mutex mu;
  static std::map<void*, size_t> cur;
  std::lock_guard<std::mutex> g(mu);
  size_t& c = cur[reinterpret_cast<void*>(kernel)];
  if (bytes > c) {
    TORCH_CHECK(bytes <= 227 * 1024, "push_ops: ", bytes,
                " bytes of shared memory per CTA");
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
    c = bytes;
  }
}

void check_i32(const at::Tensor& x, const char* nm) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == at::kInt && x.is_contiguous(),
              nm, ": a contiguous int32 CUDA tensor");
}
void check_f32(const at::Tensor& x, const char* nm) {
  TORCH_CHECK(x.is_cuda() && x.dtype() == at::kFloat && x.is_contiguous(),
              nm, ": a contiguous fp32 CUDA tensor");
}


// ---- push evidence through the inverse tracked table --------
// The push table's tracked evidence on the micro-batches without the race:
// for every selected output j of a token (factor dz_j) and every tracked
// slot (n, c) with target j (an inverse CSR of push_track, rebuilt per
// step), if neuron n is on the token's kept list at position p (factor
// h_p): ev[n, c] += h_p dz_j, ev2 += its square -- exactly the products
// sm_track.cu adds when it walks the kept rows' slots against the list,
// by the same fp32 atomics (whose order was never fixed). Work per token ~
// the selected outputs' tracked in-degree instead of kept x 2C slot probes
// into a hashed list. One CTA (EV_T threads) per token, one warp per
// selected output at a time.
constexpr int EV_T = 256;
__global__ __launch_bounds__(EV_T) void push_ev_csr_kernel(
    const int* __restrict__ oi, const float* __restrict__ dz,
    const int* __restrict__ nidx, const float* __restrict__ h,
    const int* __restrict__ order, const int* __restrict__ start,
    float* __restrict__ ev, float* __restrict__ ev2, int KO, int KN,
    int CT, int nh1, int m_out) {
  extern __shared__ unsigned ev_s[];
  const int NW = (nh1 + 31) >> 5;
  unsigned* bm = ev_s;                                  // kept neurons
  int* pre = reinterpret_cast<int*>(bm + NW);           // ranks per word
  float* sh = reinterpret_cast<float*>(pre + NW);       // h on the list
  const int n = blockIdx.x, t = threadIdx.x;
  for (int w = t; w < NW; w += EV_T) bm[w] = 0u;
  __syncthreads();
  for (int q = t; q < KN; q += EV_T) {
    const int c = nidx[size_t(n) * KN + q];
    sh[q] = h[size_t(n) * KN + q];
    if (unsigned(c) < unsigned(nh1)) atomicOr(&bm[c >> 5], 1u << (c & 31));
  }
  __syncthreads();
  if (t == 0) {                       // NW is small (129 at 4,097 rows)
    int run = 0;
    for (int w = 0; w < NW; w++) { pre[w] = run; run += __popc(bm[w]); }
  }
  __syncthreads();
  const int lane = t & 31, wp = t >> 5;
  for (int q = wp; q < KO; q += EV_T / 32) {
    const int j = oi[size_t(n) * KO + q];
    if (unsigned(j) >= unsigned(m_out)) continue;
    const float tv = dz[size_t(n) * KO + q];
    if (tv == 0.0f) continue;
    const int a = start[j], b = start[j + 1];
    for (int k = a + lane; k < b; k += 32) {
      const int e = order[k];
      const int r = e / CT;
      const unsigned wd = bm[r >> 5], bit = 1u << (r & 31);
      if (!(wd & bit)) continue;
      const int p = pre[r >> 5] + __popc(wd & (bit - 1u));
      const float ce = sh[p] * tv;
      if (ce != 0.0f) {
        atomicAdd(ev + e, ce);
        atomicAdd(ev2 + e, ce * ce);
      }
    }
  }
}

}  // namespace

at::Tensor pull_fwd(at::Tensor oi, at::Tensor nidx, at::Tensor h,
                    at::Tensor order, at::Tensor start, at::Tensor pw,
                    int64_t m_out) {
  check_i32(oi, "oi"); check_i32(nidx, "nidx"); check_f32(h, "h");
  check_i32(order, "order"); check_i32(start, "start"); check_f32(pw, "pw");
  const int N = oi.size(0), KO = oi.size(1), KN = nidx.size(1);
  const int C = pw.size(1);
  auto z = at::empty({N, KO}, h.options());
  if (N == 0) return z;
  const size_t smem = size_t(KN) * 8;
  set_smem(push_pull_fwd_kernel, smem);
  push_pull_fwd_kernel<<<N, 128, smem,
                         at::cuda::getCurrentCUDAStream()>>>(
      oi.data_ptr<int>(), KO, nidx.data_ptr<int>(), h.data_ptr<float>(), KN,
      order.data_ptr<int>(), start.data_ptr<int>(), pw.data_ptr<float>(), C,
      int(m_out), z.data_ptr<float>());
  C10_CUDA_CHECK(cudaGetLastError());
  return z;
}

// dw: an fp32 [nh, C] buffer to add into (zeroed by the caller or a .grad)
at::Tensor pull_bwd(at::Tensor oi, at::Tensor nidx, at::Tensor h,
                    at::Tensor dz, at::Tensor order, at::Tensor start,
                    at::Tensor pw, at::Tensor dw, int64_t m_out) {
  check_i32(oi, "oi"); check_i32(nidx, "nidx"); check_f32(h, "h");
  check_f32(dz, "dz"); check_i32(order, "order"); check_i32(start, "start");
  check_f32(pw, "push_w"); check_f32(dw, "dw");
  const int N = oi.size(0), KO = oi.size(1), KN = nidx.size(1);
  const int C = pw.size(1);
  auto dh = at::empty({N, KN}, h.options());
  if (N == 0) return dh;
  const size_t smem = size_t(KN) * 12;
  set_smem(push_pull_bwd_kernel, smem);
  push_pull_bwd_kernel<<<N, 128, smem,
                         at::cuda::getCurrentCUDAStream()>>>(
      oi.data_ptr<int>(), KO, nidx.data_ptr<int>(), h.data_ptr<float>(), KN,
      dz.data_ptr<float>(), order.data_ptr<int>(), start.data_ptr<int>(),
      pw.data_ptr<float>(), C, int(m_out), dh.data_ptr<float>(),
      dw.data_ptr<float>());
  C10_CUDA_CHECK(cudaGetLastError());
  return dh;
}

// the hybrid pull: mode 0 per token the CSR walk or the push side,
// whichever visits fewer edges; 1 always the CSR walk; 2 always the push
// side (reads no order / start: any int32 CUDA tensors will do)
at::Tensor pull_fwd_hyb(at::Tensor oi, at::Tensor nidx, at::Tensor h,
                        at::Tensor order, at::Tensor start, at::Tensor pb,
                        at::Tensor pw, int64_t m_out, int64_t mode) {
  check_i32(oi, "oi"); check_i32(nidx, "nidx"); check_f32(h, "h");
  check_i32(order, "order"); check_i32(start, "start");
  check_i32(pb, "push_b"); check_f32(pw, "push_w");
  const int N = oi.size(0), KO = oi.size(1), KN = nidx.size(1);
  const int nh = pb.size(0), C = pb.size(1);
  auto z = at::empty({N, KO}, h.options());
  if (N == 0) return z;
  // terms per selected output <= KN x C (fix_params' headroom)
  const int idx_bits = 32 - __builtin_clz(unsigned(std::max(KN * C, 1)));
  TORCH_CHECK(idx_bits <= 24, "pull_fwd_hyb: KN x C < 2^24");
  const size_t smem = size_t(KO) * 12 + size_t(KN) * 8 + (NWP + 4) * 4
                      + size_t(HIT_CAP) * 8;
  set_smem(push_pull_fwd_hyb_kernel, smem);
  push_pull_fwd_hyb_kernel<<<N, PP, smem,
                             at::cuda::getCurrentCUDAStream()>>>(
      oi.data_ptr<int>(), KO, nidx.data_ptr<int>(), h.data_ptr<float>(), KN,
      order.data_ptr<int>(), start.data_ptr<int>(), pb.data_ptr<int>(),
      pw.data_ptr<float>(), C, nh, int(m_out), idx_bits, int(mode),
      z.data_ptr<float>());
  C10_CUDA_CHECK(cudaGetLastError());
  return z;
}

at::Tensor pull_bwd_hyb(at::Tensor oi, at::Tensor nidx, at::Tensor h,
                        at::Tensor dz, at::Tensor order, at::Tensor start,
                        at::Tensor pb, at::Tensor pw, at::Tensor dw,
                        int64_t m_out, int64_t mode) {
  check_i32(oi, "oi"); check_i32(nidx, "nidx"); check_f32(h, "h");
  check_f32(dz, "dz"); check_i32(order, "order"); check_i32(start, "start");
  check_i32(pb, "push_b"); check_f32(pw, "push_w"); check_f32(dw, "dw");
  const int N = oi.size(0), KO = oi.size(1), KN = nidx.size(1);
  const int nh = pb.size(0), C = pb.size(1);
  auto dh = at::empty({N, KN}, h.options());
  if (N == 0) return dh;
  const size_t smem = size_t(KO) * 8 + size_t(KN) * 12 + 16;
  set_smem(push_pull_bwd_hyb_kernel, smem);
  push_pull_bwd_hyb_kernel<<<N, PP, smem,
                             at::cuda::getCurrentCUDAStream()>>>(
      oi.data_ptr<int>(), KO, nidx.data_ptr<int>(), h.data_ptr<float>(), KN,
      dz.data_ptr<float>(), order.data_ptr<int>(), start.data_ptr<int>(),
      pb.data_ptr<int>(), pw.data_ptr<float>(), C, nh, int(m_out), int(mode),
      dh.data_ptr<float>(), dw.data_ptr<float>());
  C10_CUDA_CHECK(cudaGetLastError());
  return dh;
}

int64_t select_bytes(int64_t K, int64_t KN, int64_t Dg, int64_t C,
                     int64_t k_out, int64_t m_out) {
  const int NW = int((m_out + 31) / 32);
  const int P = int(std::min<int64_t>(KN * C, m_out));
  return int64_t(sel_bytes(int(K), int(KN), int(K * Dg), P, int(k_out),
                           NW));
}

std::vector<at::Tensor> push_select(at::Tensor idx, at::Tensor val,
                               at::Tensor gain, at::Tensor adj,
                               at::Tensor gadj, double eps, at::Tensor nidx,
                               at::Tensor h, at::Tensor pb, at::Tensor pw,
                               at::Tensor beta, int64_t k_out,
                               int64_t m_out, int64_t stop) {
  check_i32(idx, "idx"); check_f32(val, "val"); check_f32(gain, "gain");
  check_i32(adj, "adj"); check_f32(gadj, "gadj"); check_i32(nidx, "nidx");
  check_f32(h, "h"); check_i32(pb, "push_b"); check_f32(pw, "push_w");
  check_f32(beta, "beta");
  const int N = idx.size(0), K = idx.size(1), Dg = adj.size(1);
  const int KN = nidx.size(1), nh = pb.size(0), C = pb.size(1);
  TORCH_CHECK(K <= PT, "push_select: K <= ", PT);
  TORCH_CHECK(m_out < (int64_t(1) << 30), "push_select: m_out < 2^30");
  const int KO = int(k_out);
  const int NW = int((m_out + 31) / 32);
  const int P = int(std::min<int64_t>(int64_t(KN) * C, m_out));
  auto oi = at::empty({N, KO}, idx.options());
  auto og = at::empty({N, KO}, val.options());
  auto ores = at::empty({N, KO}, val.options());
  auto okey = at::empty({N, KO}, val.options());
  if (N == 0) return {oi, og, ores, okey};
  const size_t smem = sel_bytes(K, KN, K * Dg, P, KO, NW);
#define SEL_LAUNCH(PI_)                                                      \
  {                                                                          \
    set_smem(push_select_kernel<PI_>, smem);                                 \
    push_select_kernel<PI_><<<N, PT, smem,                                   \
                              at::cuda::getCurrentCUDAStream()>>>(           \
        idx.data_ptr<int>(), val.data_ptr<float>(), K,                       \
        gain.data_ptr<float>(), adj.data_ptr<int>(), gadj.data_ptr<float>(), \
        Dg, float(eps), nidx.data_ptr<int>(), h.data_ptr<float>(), KN,       \
        pb.data_ptr<int>(), pw.data_ptr<float>(), C, nh,                     \
        beta.data_ptr<float>(), KO, int(m_out), NW, P, oi.data_ptr<int>(),   \
        og.data_ptr<float>(), ores.data_ptr<float>(),                        \
        okey.data_ptr<float>(), int(stop));                                  \
  }
  const int64_t NPt = int64_t(KN) * C;
  if (NPt <= 4 * PT) SEL_LAUNCH(4)
  else if (NPt <= 8 * PT) SEL_LAUNCH(8)
  else SEL_LAUNCH(0)
#undef SEL_LAUNCH
  C10_CUDA_CHECK(cudaGetLastError());
  return {oi, og, ores, okey};
}

// the push evidence through the inverse tracked table (kernel above);
// ev / ev2 [nh + 1, CT] fp32, updated in place
void push_ev_csr(at::Tensor oi, at::Tensor dz, at::Tensor nidx, at::Tensor h,
                 at::Tensor order, at::Tensor start, at::Tensor ev,
                 at::Tensor ev2, int64_t m_out) {
  for (auto* x : {&oi, &dz, &nidx, &h, &order, &start, &ev, &ev2})
    TORCH_CHECK(x->is_cuda() && x->is_contiguous(), "push_ev_csr: inputs");
  TORCH_CHECK(oi.dtype() == at::kInt && nidx.dtype() == at::kInt &&
              order.dtype() == at::kInt && start.dtype() == at::kInt &&
              dz.dtype() == at::kFloat && h.dtype() == at::kFloat &&
              ev.dtype() == at::kFloat && ev2.dtype() == at::kFloat);
  const int N = oi.size(0), KO = oi.size(1), KN = nidx.size(1);
  const int nh1 = ev.size(0), CT = ev.size(1);
  TORCH_CHECK(start.numel() == m_out + 1 && order.numel() == ev.numel());
  if (N == 0) return;
  const int NW = (nh1 + 31) / 32;
  const size_t smem = size_t(NW) * 8 + size_t(KN) * 4;
  push_ev_csr_kernel<<<N, EV_T, smem, at::cuda::getCurrentCUDAStream()>>>(
      oi.data_ptr<int>(), dz.data_ptr<float>(), nidx.data_ptr<int>(),
      h.data_ptr<float>(), order.data_ptr<int>(), start.data_ptr<int>(),
      ev.data_ptr<float>(), ev2.data_ptr<float>(), KO, KN, CT, nh1,
      int(m_out));
  C10_CUDA_CHECK(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("push_ev_csr", &push_ev_csr,
        "push evidence through the inverse tracked table (in place)");
  m.def("pull_fwd", &pull_fwd, "z at the selected outputs (CSR walk)");
  m.def("pull_bwd", &pull_bwd, "dh (returned) and d push_w (added)");
  m.def("pull_fwd_hyb", &pull_fwd_hyb,
        "z at the selected outputs (per token: CSR walk or push side)");
  m.def("pull_bwd_hyb", &pull_bwd_hyb,
        "dh (returned) and d push_w (added); per token: CSR walk or push "
        "side");
  m.def("select", &push_select, "the push selection (oi, og, ores, key)");
  m.def("select_bytes", &select_bytes, "push_select's shared memory");
}

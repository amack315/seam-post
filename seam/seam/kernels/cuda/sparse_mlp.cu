// sparse_scatter_topk: the rewired sparse MLP's ONE forward primitive
// (rewired_mlp_spec.md §4b), used twice per layer.
//
// Given a per-token SOURCE list (rid, sval) of width S, row tables
// A [R, D] / G [R, D], an optional NORM (rmsnorm x gain on sval), an
// optional DIRECT list (didx, dval — the residual, appended as candidates
// so the union merge is free), and gamma:
//
//   candidates: for each source, its D edges, contribution
//               gamma * G[rid, s] * x(source); directs contribute dval
//   aggregate:  exact segment sums over duplicate targets
//   select:     top-KO by |sum|, ties feature-ascending; emit ascending
//
// The engine is gate_fwd.cu's proven CTA-per-token pipeline (striped
// generate -> cub::BlockRadixSort on target bits (RB=5) -> register segment
// sums with one carry BlockScan -> 4-level histogram radix select -> emit),
// with that kernel's determinism and tie-break invariants verbatim. That
// file stays untouched for the gated path; differences here:
//   * no neuron-buffer u, no W2 scoring pass, no diag_unit
//   * KO decoupled from S (neuron TopK: KO=k_h up to 512 from S=K sources)
//   * U = S*D + Kd rounded up to THREADS*ITEMS with SENTINEL padding
//     (key = R, one past the last valid target id; sentinels sort last,
//     are excluded from histogram/emit by one compare)
//   * DEGREE-NORMALIZED SELECTION (sel_beta > 0): the radix
//     select ranks |sum| * cnt^-beta, cnt = the segment's run length (the
//     realized fan-in of that target this token), while the EMITTED value
//     stays the plain sum. The carry scan carries (tail, cnt) so a segment
//     split across threads counts correctly. beta == 0 is bitwise the old
//     path (the key is fabsf(sum) itself). Half A only in practice.
//
// Backward is in this file too: edge-major walks (S*D per token, binary
// search the KO survivors) -> atomicAdd dG (status-quo fp32-atomic caveat),
// single-owner per-source dx (bitwise deterministic, gate_bwd's dvh
// pattern), direct-entry passthrough grads via the survivor search.

// -DSEAM_POS_SEL (kernels/selmode.py "ncap"): sst_fwd's selection ranks
// by max(sum, 0) instead of |sum|.
#ifdef SEAM_POS_SEL
#define SEAM_SELF(v) ((v) > 0.0f ? (v) : 0.0f)
#else
#define SEAM_SELF(v) fabsf(v)
#endif

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

#include "tree_sum.cuh"
#include "kpad.cuh"

#include <cstdlib>
#include <map>
#include <mutex>

namespace {

__device__ __forceinline__ float sto_f32(float x) { return x; }
__device__ __forceinline__ float sto_f32(__nv_bfloat16 x) { return __bfloat162float(x); }

struct SCarry {
  float tail;
  int cnt;
  int has_head;
};

struct SCarrySeg {
  __device__ __forceinline__ SCarry operator()(const SCarry& a,
                                               const SCarry& b) const {
    SCarry o;
    o.tail = b.has_head ? b.tail : a.tail + b.tail;
    o.cnt = b.has_head ? b.cnt : a.cnt + b.cnt;
    o.has_head = a.has_head | b.has_head;
    return o;
  }
};

// selection statistic: |sum| / cnt^beta (beta == 0: exactly |sum|)
__device__ __forceinline__ float sel_key(float sum, int cnt, float beta) {
  const float a = SEAM_SELF(sum);
  if (beta == 0.0f || cnt <= 1) return a;
  if (beta == 0.5f) return a / sqrtf(float(cnt));
  if (beta == 1.0f) return a / float(cnt);
  return a * powf(float(cnt), -beta);
}

__host__ __device__ __forceinline__ size_t salign16(size_t x) {
  return (x + 15) & ~size_t(15);
}

template <int THREADS, int ITEMS, typename scalar_t>
__global__ __launch_bounds__(THREADS) void sst_fwd_kernel(
    const int* __restrict__ rid,     // [N, S] source row ids
    const float* __restrict__ sval,  // [N, S] fp32 source values
    const scalar_t* __restrict__ gain,  // [R] (used when NORM)
    const int* __restrict__ adj,        // [R, D]
    const scalar_t* __restrict__ gw,    // [R, D]
    const int* __restrict__ didx,    // [N, Kd] direct ids or nullptr
    const float* __restrict__ dval,  // [N, Kd] direct values
    const float* __restrict__ gamma, // scalar
    int* __restrict__ oi,            // [N, KO] ascending
    float* __restrict__ ov,          // [N, KO]
    int S, int D, int Kd, int KO, int rbits, int R_rows, float eps,
    int use_norm, float sel_beta) {
  constexpr int U = THREADS * ITEMS;
  using SortT = cub::BlockRadixSort<int, THREADS, ITEMS, float, 5>;
  using PairScanT = cub::BlockScan<SCarry, THREADS>;
  using IntScanT = cub::BlockScan<int, THREADS>;

  extern __shared__ char smem[];
  size_t off = salign16(sizeof(typename SortT::TempStorage));
  auto* sort_temp = reinterpret_cast<typename SortT::TempStorage*>(smem);
  const size_t scan_bytes =
      salign16(sizeof(typename PairScanT::TempStorage)) >
              salign16(sizeof(typename IntScanT::TempStorage))
          ? salign16(sizeof(typename PairScanT::TempStorage))
          : salign16(sizeof(typename IntScanT::TempStorage));
  auto* pair_temp = reinterpret_cast<typename PairScanT::TempStorage*>(smem + off);
  auto* int_temp = reinterpret_cast<typename IntScanT::TempStorage*>(smem + off);
  off += scan_bytes;
  int* s_rid = reinterpret_cast<int*>(smem + off);      off = salign16(off + size_t(S) * 4);
  float* s_x = reinterpret_cast<float*>(smem + off);    off = salign16(off + size_t(S) * 4);
  float* s_red = reinterpret_cast<float*>(smem + off);  off = salign16(off + size_t(THREADS) * 4);
  int* s_first = reinterpret_cast<int*>(smem + off);    off = salign16(off + size_t(THREADS) * 4);
  int* s_last = reinterpret_cast<int*>(smem + off);     off = salign16(off + size_t(THREADS) * 4);
  unsigned* s_hist = reinterpret_cast<unsigned*>(smem + off); off = salign16(off + 256 * 4);
  int* s_oi = reinterpret_cast<int*>(smem + off);       off = salign16(off + size_t(KO) * 4);
  float* s_og = reinterpret_cast<float*>(smem + off);   off = salign16(off + size_t(KO) * 4);
  unsigned* s_bcast = reinterpret_cast<unsigned*>(smem + off);

  const int n = blockIdx.x;
  const int t = threadIdx.x;
  const int SENT = R_rows;                // sentinel target: sorts last
  const float gam = *gamma;

  // ---- stage sources; optional rmsnorm x gain -----------------------------
  float v = 0.0f;
  if (t < S) {
    s_rid[t] = rid[size_t(n) * S + t];
    v = sval[size_t(n) * S + t];
  }
  s_red[t] = (t < S) ? v * v : 0.0f;
  const float ssq = tree_sum_exact<THREADS>(s_red);
  float x = v;
  if (use_norm) {
    const float r = 1.0f / sqrtf(fmaxf(ssq / S, 1e-30f) + eps);
    if (t < S) x = v * r * sto_f32(gain[s_rid[t]]);
  }
  __syncthreads();
  if (t < S) s_x[t] = x;
  __syncthreads();

  // ---- generate (striped) + sort ------------------------------------------
  const int UV = S * D + Kd;              // valid candidates; rest sentinel
  int keys_r[ITEMS];
  float vals_r[ITEMS];
#pragma unroll
  for (int j = 0; j < ITEMS; j++) {
    const int slot = j * THREADS + t;
    if (slot < S * D) {
      const int sp = slot / D, s = slot - sp * D;
      const long long rr = s_rid[sp];
      keys_r[j] = adj[rr * D + s];
      vals_r[j] = gam * sto_f32(gw[rr * D + s]) * s_x[sp];
    } else if (slot < UV) {
      const int k = slot - S * D;
      keys_r[j] = didx[size_t(n) * Kd + k];
      vals_r[j] = dval[size_t(n) * Kd + k];
    } else {
      keys_r[j] = SENT;
      vals_r[j] = 0.0f;
    }
  }
  __syncthreads();
  SortT(*sort_temp).Sort(keys_r, vals_r, 0, rbits);
  __syncthreads();
  s_first[t] = keys_r[0];
  s_last[t] = keys_r[ITEMS - 1];
  __syncthreads();
  const int prevk = (t > 0) ? s_last[t - 1] : -1;
  const int nextk = (t < THREADS - 1) ? s_first[t + 1] : -1;

  // ---- segment sums (and run lengths) in registers ------------------------
  int cnt_r[ITEMS];
  {
    SCarry agg;
    agg.tail = 0.0f;
    agg.cnt = 0;
    agg.has_head = 0;
#pragma unroll
    for (int j = 0; j < ITEMS; j++) {
      const int pk = (j > 0) ? keys_r[j - 1] : prevk;
      if (keys_r[j] != pk) {
        agg.has_head = 1;
        agg.tail = 0.0f;
        agg.cnt = 0;
      }
      agg.tail += vals_r[j];
      agg.cnt += 1;
    }
    SCarry carry, ident;
    ident.tail = 0.0f;
    ident.cnt = 0;
    ident.has_head = 0;
    PairScanT(*pair_temp).ExclusiveScan(agg, carry, ident, SCarrySeg());
    float run = carry.tail;
    int rc = carry.cnt;
#pragma unroll
    for (int j = 0; j < ITEMS; j++) {
      const int pk = (j > 0) ? keys_r[j - 1] : prevk;
      if (keys_r[j] != pk) { run = 0.0f; rc = 0; }
      run += vals_r[j];
      rc += 1;
      const int nk = (j < ITEMS - 1) ? keys_r[j + 1] : nextk;
      if (keys_r[j] != nk) vals_r[j] = run;   // vals_r <- run total at lasts
      cnt_r[j] = rc;
    }
  }
  __syncthreads();

  // ---- select: exact KO-th largest |sum|, sentinels excluded --------------
  // KO may exceed the number of live segments (KO up to 4096 =
  // "every driven neuron"): then no bucket reaches KO, s_bcast is never
  // written, thr stays 0 and every live segment is emitted; the tail is
  // padded with the sentinel id (never matches a target) and value 0.
  if (t == 0) { s_bcast[0] = 0u; s_bcast[1] = 0u; }
  __syncthreads();
  unsigned thr = 0, above = 0;
  for (int level = 0; level < 4; level++) {
    const int shift = 24 - 8 * level;
    if (t < 256) s_hist[t] = 0;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < ITEMS; j++) {
      const int nk = (j < ITEMS - 1) ? keys_r[j + 1] : nextk;
      if (keys_r[j] == nk || keys_r[j] >= SENT) continue;
      const unsigned rk = __float_as_uint(sel_key(vals_r[j], cnt_r[j], sel_beta));
      if (level == 0 || (rk >> (shift + 8)) == (thr >> (shift + 8)))
        atomicAdd(&s_hist[(rk >> shift) & 255], 1u);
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
        if (best < 0 && above + incl >= unsigned(KO)) {
          best = lane * 8 + q;
          best_excl = incl - s_hist[best];
        }
      }
      int wl = best >= 0 ? lane : -1;
      for (int s = 1; s < 32; s <<= 1)
        wl = max(wl, __shfl_down_sync(0xffffffffu, wl, s));
      wl = __shfl_sync(0xffffffffu, wl, 0);
      if (lane == wl && best >= 0) {
        s_bcast[0] = thr | (unsigned(best) << shift);
        s_bcast[1] = above + best_excl;
      }
    }
    __syncthreads();
    thr = s_bcast[0];
    above = s_bcast[1];
    __syncthreads();
  }

  // ---- emit ascending; ties trim largest-feature (normative) --------------
  {
    // strictly-above entries always win; only KO - above slots go to
    // threshold ties, smallest ids first (see gate_fwd.cu's emit: the
    // earlier >= thr emit let low-id ties evict entries above thr)
    int win_r[ITEMS], tie_r[ITEMS];
    int ties = 0;
#pragma unroll
    for (int j = 0; j < ITEMS; j++) {
      const int nk = (j < ITEMS - 1) ? keys_r[j + 1] : nextk;
      const bool live = (keys_r[j] != nk) && (keys_r[j] < SENT);
      const unsigned rk =
          __float_as_uint(sel_key(vals_r[j], cnt_r[j], sel_beta));
      win_r[j] = live && (rk > thr);
      tie_r[j] = live && (rk == thr);
      ties += tie_r[j];
    }
    int tbase;
    IntScanT(*int_temp).ExclusiveSum(ties, tbase);
    __syncthreads();
    const int room = KO - int(above);
    int wins = 0;
#pragma unroll
    for (int j = 0; j < ITEMS; j++) {
      if (tie_r[j]) { win_r[j] = tbase < room; tbase++; }
      wins += win_r[j];
    }
    int base, total;
    IntScanT(*int_temp).ExclusiveSum(wins, base, total);
#pragma unroll
    for (int j = 0; j < ITEMS; j++) {
      if (win_r[j]) {
        if (base < KO) {
          s_oi[base] = keys_r[j];
          s_og[base] = vals_r[j];
        }
        base++;
      }
    }
    for (int q = min(total, KO) + t; q < KO; q += THREADS) {
      s_oi[q] = SENT;
      s_og[q] = 0.0f;
    }
  }
  __syncthreads();
  for (int q = t; q < KO; q += THREADS) {
    oi[size_t(n) * KO + q] = s_oi[q];
    ov[size_t(n) * KO + q] = s_og[q];
  }
}

// ---- bitmap + rank lookup (sort-free) ----------------------------
// sst_bwd, sst_tread_fwd and sst_tread_bwd look every candidate's target up
// in the token's kept list (ascending, distinct, padded with ids >= NT). The
// position of id c in that list is the number of listed ids below c. With
// a bitmap of the listed ids over [0, NT) and, per word, the popcount of
// the words before it, that is two shared-memory loads and a popcount; the
// binary search it replaces is log2(KO) dependent loads (10 at KO = 1024),
// per candidate, in every one of these kernels. The positions are the
// same, so everything the kernels compute is unchanged (the BM template
// flag; the *_bm host functions).

__device__ __noinline__ void bm_build(const int* __restrict__ list, int KO,
                                      int NT, unsigned* bm, int* pre,
                                      int* s_w) {            // s_w: 34 ints
  const int t = threadIdx.x;
  const int BMT = blockDim.x;      // 512 or 256 (the 256-thread builds)
  const int NW = (NT + 31) >> 5;
  for (int i = t; i < NW; i += BMT) bm[i] = 0u;
  __syncthreads();
  for (int q = t; q < KO; q += BMT) {
    const int c = list[q];
    if (unsigned(c) < unsigned(NT)) atomicOr(&bm[c >> 5], 1u << (c & 31));
  }
  __syncthreads();
  const int C = (NW + BMT - 1) / BMT;
  const int c0 = min(NW, t * C), c1 = min(NW, c0 + C);
  int local = 0;
  for (int w = c0; w < c1; w++) local += __popc(bm[w]);
  const int lane = t & 31, wp = t >> 5;
  int inc = local;
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += v;
  }
  if (lane == 31) s_w[wp] = inc;
  __syncthreads();
  if (t < 32) {                           // warp 0 folds the warp totals
    const int v = t < BMT / 32 ? s_w[t] : 0;
    int f = v;
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, f, o);
      if (t >= o) f += u;
    }
    if (t < BMT / 32) s_w[17 + t] = f - v;
  }
  __syncthreads();
  int run = s_w[17 + wp] + inc - local;
  for (int w = c0; w < c1; w++) {
    pre[w] = run;
    run += __popc(bm[w]);
  }
  __syncthreads();
}

// position of id c in the list, -1 when it is not listed
__device__ __forceinline__ int bm_pos(const unsigned* bm, const int* pre,
                                      int c, int NT) {
  if (unsigned(c) >= unsigned(NT)) return -1;
  const unsigned wd = bm[c >> 5], bit = 1u << (c & 31);
  return (wd & bit) ? pre[c >> 5] + __popc(wd & (bit - 1u)) : -1;
}

// lo = position of c in LIST[LEN] (shared memory) or -1
#define SST_FIND(c, lo, LIST, LEN)                                          \
  int lo;                                                                   \
  if (BM) {                                                                 \
    lo = bm_pos(s_bm, s_pre, c, NT);                                        \
  } else {                                                                  \
    int lo_ = 0, hi_ = (LEN) - 1;                                           \
    while (lo_ < hi_) {                                                     \
      const int mid_ = (lo_ + hi_) >> 1;                                    \
      if (LIST[mid_] < c) lo_ = mid_ + 1; else hi_ = mid_;                  \
    }                                                                       \
    lo = LIST[lo_] == c ? lo_ : -1;                                         \
  }

#define SST_BM_SMEM()                                                       \
  __shared__ int s_bw[BM ? 34 : 1];                                         \
  extern __shared__ unsigned s_dyn[];                                       \
  unsigned* s_bm = s_dyn;                                                   \
  int* s_pre = reinterpret_cast<int*>(s_dyn + ((NT + 31) >> 5));

// ---- backward: edge-major dG + single-owner dsource + direct passthrough --
// DXM (with BM; D a multiple of 32): the source gradients come out of the
// dG walk instead of a second walk over every edge by the source's one
// owning thread. In the strided walk the 32 lanes of a warp hold 32
// consecutive edges of ONE source, so a warp reduction gives that chunk's
// sum and the source adds its D / 32 chunk sums in order: a fixed order,
// so still deterministic, but not the edge-by-edge order of the
// single-owner loop (values equal at fp32 rounding, not bit for bit). It
// removes a third of the kernel's lookups and its second read of the
// source's edge rows.
// SB_MINB: at least 4 CTAs of 512 threads per SM (32 registers per
// thread). Captured step-23 recipe inputs (S = 128, D = 32, KO = 1024,
// NT = 32768, bitmap lookup, fused source gradients; B200), ms per call:
// the loop reductions 0.292 as plain __launch_bounds__(512) -> 0.260 with
// the cap; tree_sum_exact (two barriers per sum instead of nine) -> 0.241.
// Uncapped the tree build took more registers and fell to 0.360. The read
// kernels below gain nothing from the cap (0.146 / 0.152 either way), and
// __launch_bounds__(512, 1) is SLOWER than plain (512) for them (0.164 /
// 0.232): leave them plain.
#ifndef SB_MINB
#define SB_MINB 4
#endif
// TH = 256 (S <= 256, KO <= 1024, S * D / 32 <= 512): half
// the threads and shared arrays sized for the recipe instead of 4096, so
// 8 blocks fit an SM instead of 4 (the kernel's time follows the blocks an
// SM holds: 4 -> 3 -> 2 blocks read 0.242 -> 0.284 -> 0.378 ms). The same
// results bit for bit: the reductions keep their 512-entry trees (the
// d gamma partials as the 512-thread layout's two per thread), the walk's
// warps hold the same 32-edge chunks.
// V4 (wide drive fan-out; needs BM, DXM): the walk takes FOUR
// consecutive edges of one source per lane from one 16-byte id load, so a
// warp covers 128 edges: a whole source row at D = 128 (two chunk sums per
// row at D = 256), or 32 / D-edge groups of lanes at D = 32 / 64. One
// warp reduction per 128 edges instead of per 32, a quarter of the id load
// instructions; gw is read on hits only, as before. Source gradients are
// still single-owner sums of chunk sums in a fixed order (deterministic),
// in a different order than the 32-edge chunks (equal at fp32 rounding);
// d gamma likewise. SEAM_SST_BWD_V4_REF=1 (read per call) keeps V4 off.
template <typename scalar_t, bool BM, bool DXM, int TH = 512,
          int KOMAX = 4096, bool V4 = false>
__global__ __launch_bounds__(TH, TH == 512 ? SB_MINB : 2048 / TH) void sst_bwd_kernel(
    const int* __restrict__ rid, const float* __restrict__ sval,
    const scalar_t* __restrict__ gain, const int* __restrict__ adj,
    const scalar_t* __restrict__ gw, const int* __restrict__ didx,
    const float* __restrict__ dov,   // [N, KO] upstream grad
    const int* __restrict__ oi,      // [N, KO] survivors
    const float* __restrict__ gamma,
    float* __restrict__ dgw,         // [R, D] atomics
    float* __restrict__ dsv,         // [N, S] d(sval)
    float* __restrict__ ddv,         // [N, Kd] d(dval) or nullptr
    float* __restrict__ dgain_c,     // [N, S] (use_norm only)
    float* __restrict__ dgamma_tok,  // [N]
    int S, int D, int Kd, int KO, float eps, int use_norm, int NT) {
  constexpr int T = TH;
  constexpr int R5 = 512;                     // the reductions' tree size
  __shared__ int s_rid[T];
  __shared__ float s_x[T];
  __shared__ float s_v[T];
  __shared__ float s_red[R5];
  __shared__ int s_oi[BM ? 1 : KOMAX];
  __shared__ float s_d[KOMAX];
  __shared__ float s_chunk[DXM ? KOMAX / 2 : 1];   // S * D / 32 chunk sums
  SST_BM_SMEM()

  const int n = blockIdx.x;
  const int t = threadIdx.x;
  const float gam = *gamma;

  float v = 0.0f;
  if (t < S) {
    s_rid[t] = rid[size_t(n) * S + t];
    v = sval[size_t(n) * S + t];
    s_v[t] = v;
  }
  s_red[t] = (t < S) ? v * v : 0.0f;
  for (int k = 1; k < R5 / T; k++) s_red[t + k * T] = 0.0f;
  for (int q = t; q < KO; q += T) {
    if (!BM) s_oi[q] = oi[size_t(n) * KO + q];
    s_d[q] = dov[size_t(n) * KO + q];
  }
  __syncthreads();
  if (BM) bm_build(oi + size_t(n) * KO, KO, NT, s_bm, s_pre, s_bw);
  const float msq = tree_sum_exact<R5>(s_red) / S;
  const float r = use_norm ? 1.0f / sqrtf(fmaxf(msq, 1e-30f) + eps) : 1.0f;
  if (t < S)
    s_x[t] = use_norm ? v * r * sto_f32(gain[s_rid[t]]) : v;
  __syncthreads();

  // dG: edge-major strided pairs; dgamma accumulation via the same hits
  // (per position p mod 512, as the 512-thread layout's threads)
  constexpr int NP = R5 / T;          // 512-layout positions per thread
  float dgp[NP];
#pragma unroll
  for (int k = 0; k < NP; k++) dgp[k] = 0.0f;
#ifndef SB_NO_WALK
  if (V4) {
    // lanes per source group (D < 128) or 128-edge chunks per source
    const int L = D >= 128 ? 32 : (D >> 2);
    for (int v = t; v < (S * D) >> 2; v += T) {
      const int p0 = v << 2;
      const int sp = p0 / D, s0 = p0 - sp * D;
      const long long rr = s_rid[sp];
      const int4 c4 = *reinterpret_cast<const int4*>(adj + rr * D + s0);
      const int cs[4] = {c4.x, c4.y, c4.z, c4.w};
      float dxc = 0.0f;
      const float xs = s_x[sp];
#pragma unroll
      for (int e = 0; e < 4; e++) {
        SST_FIND(cs[e], lo, s_oi, KO)
        if (lo >= 0) {
          const float dg = s_d[lo];
          const float g = sto_f32(gw[rr * D + s0 + e]);
#ifndef SB_NO_ATOM
          atomicAdd(dgw + rr * D + s0 + e, dg * gam * xs);
#endif
          dgp[0] += dg * g * xs;
          dxc += dg * gam * g;
        }
      }
      for (int o = L >> 1; o; o >>= 1)
        dxc += __shfl_xor_sync(0xffffffffu, dxc, o);
      // the group's first lane: chunk (source, 128-edge part) = p0 / (4 L)
      if ((t & (L - 1)) == 0) s_chunk[p0 / (L << 2)] = dxc;
    }
  } else
  for (int p = t; p < S * D; p += T) {
    const int sp = p / D, s = p - sp * D;
    const long long rr = s_rid[sp];
    const int c = adj[rr * D + s];
    SST_FIND(c, lo, s_oi, KO)
    float dxc = 0.0f;
    if (lo >= 0) {
      const float dg = s_d[lo];
      const float g = sto_f32(gw[rr * D + s]);
#ifndef SB_NO_ATOM
      atomicAdd(dgw + rr * D + s, dg * gam * s_x[sp]);
#endif
      // position p belongs to the 512-thread layout's thread p mod 512
      if (NP == 1) dgp[0] += dg * g * s_x[sp];
      else {
        const int k = (p / T) % NP;
#pragma unroll
        for (int q = 0; q < NP; q++)
          if (q == k) dgp[q] += dg * g * s_x[sp];
      }
      dxc = dg * gam * g;
    }
    if (DXM) {
      for (int o = 16; o; o >>= 1)
        dxc += __shfl_xor_sync(0xffffffffu, dxc, o);
      if ((t & 31) == 0) s_chunk[p >> 5] = dxc;
    }
  }
#endif
#pragma unroll
  for (int k = 0; k < NP; k++) s_red[t + k * T] = dgp[k];
  const float dgt = tree_sum_exact<R5>(s_red);
  if (t == 0) dgamma_tok[n] = dgt;

  // dx per source: single owner => deterministic
  float dxs = 0.0f;
  if (t < S) {
    if (DXM) {
      // chunks per source: D / 32 (32-edge chunks), V4: D / 128 at D >=
      // 128, else one group per source
      const int nc = V4 ? (D >= 128 ? D >> 7 : 1) : D >> 5;
      for (int q = 0; q < nc; q++) dxs += s_chunk[t * nc + q];
    } else {
      const long long rr = s_rid[t];
      for (int s = 0; s < D; s++) {
        const int c = adj[rr * D + s];
        SST_FIND(c, lo, s_oi, KO)
        if (lo >= 0)
          dxs += s_d[lo] * gam * sto_f32(gw[rr * D + s]);
      }
    }
  }
  // rmsnorm backward (dead-position guard as in the gated kernels)
  if (use_norm) {
    s_red[t] = (t < S) ? dxs * sto_f32(gain[s_rid[t]]) * s_v[t] : 0.0f;
    for (int k = 1; k < R5 / T; k++) s_red[t + k * T] = 0.0f;
    const float dot = tree_sum_exact<R5>(s_red);
    if (t < S) {
      const float g = sto_f32(gain[s_rid[t]]);
      const float rb = (msq > 1e-24f) ? r : 0.0f;
      dsv[size_t(n) * S + t] =
          dxs * g * rb - (rb * rb * rb / S) * dot * s_v[t];
      dgain_c[size_t(n) * S + t] = dxs * s_v[t] * rb;
    }
  } else if (t < S) {
    dsv[size_t(n) * S + t] = dxs;
  }

  // direct entries: passthrough at their selected slot (or zero)
  if (ddv != nullptr && t < Kd) {
    const int c = didx[size_t(n) * Kd + t];
    SST_FIND(c, lo, s_oi, KO)
    ddv[size_t(n) * Kd + t] = lo >= 0 ? s_d[lo] : 0.0f;
  }
}

template <int THREADS, int ITEMS, typename scalar_t>
size_t sst_smem(int S, int KO) {
  using SortT = cub::BlockRadixSort<int, THREADS, ITEMS, float, 5>;
  using PairScanT = cub::BlockScan<SCarry, THREADS>;
  using IntScanT = cub::BlockScan<int, THREADS>;
  size_t off = salign16(sizeof(typename SortT::TempStorage));
  off += std::max(salign16(sizeof(typename PairScanT::TempStorage)),
                  salign16(sizeof(typename IntScanT::TempStorage)));
  off = salign16(off + size_t(S) * 4) ;
  off = salign16(off + size_t(S) * 4);
  off = salign16(off + size_t(THREADS) * 4);
  off = salign16(off + size_t(THREADS) * 4);
  off = salign16(off + size_t(THREADS) * 4);
  off = salign16(off + 256 * 4);
  off = salign16(off + size_t(KO) * 4);
  off = salign16(off + size_t(KO) * 4);
  off += 16;
  return off;
}

template <int THREADS, int ITEMS, typename scalar_t>
void sst_launch(const at::Tensor& rid, const at::Tensor& sval,
                const at::Tensor& gain, const at::Tensor& adj,
                const at::Tensor& gw, const int* didx, const float* dval,
                const at::Tensor& gamma, at::Tensor& oi, at::Tensor& ov,
                int S, int D, int Kd, int KO, int rbits, int R_rows,
                double eps, bool use_norm, double sel_beta) {
  const int N = rid.size(0);
  const size_t smem = sst_smem<THREADS, ITEMS, scalar_t>(S, KO);
  static std::once_flag flag;
  std::call_once(flag, [&] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        sst_fwd_kernel<THREADS, ITEMS, scalar_t>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(sst_smem<THREADS, ITEMS, scalar_t>(512, 4096))));
  });
  sst_fwd_kernel<THREADS, ITEMS, scalar_t>
      <<<N, THREADS, smem, at::cuda::getCurrentCUDAStream()>>>(
          rid.data_ptr<int>(), sval.data_ptr<float>(),
          reinterpret_cast<const scalar_t*>(gain.data_ptr()),
          adj.data_ptr<int>(),
          reinterpret_cast<const scalar_t*>(gw.data_ptr()),
          didx, dval, gamma.data_ptr<float>(), oi.data_ptr<int>(),
          ov.data_ptr<float>(), S, D, Kd, KO, rbits, R_rows, float(eps),
          use_norm ? 1 : 0, float(sel_beta));
  C10_CUDA_CHECK(cudaGetLastError());
}


// ---- transpose read: tr[n,k] = sum_s G1t[idx_k,s] * h[pos(A1[idx_k,s])]
// over the KEPT neurons (nidx ascending). Forward: single-owner per source
// (thread k walks its D edges, binary search into s_nidx) -- deterministic.
// Backward: edge-major over K*D pairs; dG1t via global fp32 atomics (the
// status-quo caveat of sst_bwd), dh via SMEM atomics then one write.
//
// PAR (the default where K * D <= TRF_PAR_MAX; the env switch
// SEAM_SST_TREAD_REF=1 keeps the single-owner walk): the edges' loads and
// lookups run on all 512 threads (edge-major, coalesced rows) into shared
// memory, then each source's owner adds its matched edges in slot order
// with the same expression: the same fp32 operations in the same order,
// bit for bit. Measured on captured step-23 recipe inputs (the read at
// the selected outputs: K = 64, D = 32, KH = 1024, NT = 32768; B200,
// three layers): 0.174-0.183 -> 0.148 ms per call (4.3 -> 3.6 ms per
// micro-batch at 24 layers). What is left is mostly the per-token bitmap
// build over NT and the staging of h.
constexpr int TRF_PAR_MAX = 2048;

// TH = 256 / KHMAX = 1024 (K <= 256, KH <= 1024): half the
// threads and the h table sized for the recipe, so 8 blocks fit an SM
// instead of 4 (4 -> 3 -> 2 blocks read 0.146 -> 0.164 -> 0.208 ms). The
// same operations per output in the same order: the same bits.
template <typename scalar_t, bool BM, bool PAR, int TH = 512,
          int KHMAX = 4096>
__global__ __launch_bounds__(TH) void sst_tread_fwd_kernel(
    const int* __restrict__ idx, const int* __restrict__ a1,
    const scalar_t* __restrict__ g1t, const int* __restrict__ nidx,
    const float* __restrict__ h, float* __restrict__ tr,
    int K, int D, int KH, int NT) {
  constexpr int T = TH;
  __shared__ int s_nidx[BM ? 1 : KHMAX];
  __shared__ float s_h[KHMAX];
  __shared__ float s_g[PAR ? TRF_PAR_MAX : 1];
  __shared__ short s_lo[PAR ? TRF_PAR_MAX : 1];
  __shared__ int s_ix[PAR ? T : 1];
  SST_BM_SMEM()
  const int n = blockIdx.x, t = threadIdx.x;
  for (int q = t; q < KH; q += T) {
    if (!BM) s_nidx[q] = nidx[size_t(n) * KH + q];
    s_h[q] = h[size_t(n) * KH + q];
  }
  if (PAR && t < K) s_ix[t] = idx[size_t(n) * K + t];
  __syncthreads();
  if (BM) bm_build(nidx + size_t(n) * KH, KH, NT, s_bm, s_pre, s_bw);
  if constexpr (PAR) {
    for (int p = t; p < K * D; p += T) {
      const int k = p / D, s = p - k * D;
      const long long rr = s_ix[k];
      const int c = a1[rr * D + s];
      SST_FIND(c, lo, s_nidx, KH)
      s_lo[p] = (short)lo;
      s_g[p] = lo >= 0 ? sto_f32(g1t[rr * D + s]) : 0.0f;
    }
    __syncthreads();
    if (t < K) {
      float acc = 0.0f;
      for (int s = 0; s < D; s++) {
        const int lo = s_lo[t * D + s];
        if (lo >= 0) acc += s_g[t * D + s] * s_h[lo];
      }
      tr[size_t(n) * K + t] = acc;
    }
    return;
  }
  if (t < K) {
    const long long rr = idx[size_t(n) * K + t];
    float acc = 0.0f;
    for (int s = 0; s < D; s++) {
      const int c = a1[rr * D + s];
      SST_FIND(c, lo, s_nidx, KH)
      if (lo >= 0) acc += sto_f32(g1t[rr * D + s]) * s_h[lo];
    }
    tr[size_t(n) * K + t] = acc;
  }
}

// TH = 256 / KHMAX = 1024 (K <= 512, KH <= 1024): 8 blocks per
// SM instead of 4 (4 -> 3 blocks read 0.153 -> 0.182 ms). The same atomic
// additions (dg1t global, dh shared: neither order was fixed before).
// NEGATIVE (same day): staging h in shared memory instead of reading
// h[lo] from global per hit: 0.131 / 0.130 vs 0.132 / 0.130 ms.
template <typename scalar_t, bool BM, int TH = 512, int KHMAX = 4096>
__global__ __launch_bounds__(TH) void sst_tread_bwd_kernel(
    const int* __restrict__ idx, const int* __restrict__ a1,
    const scalar_t* __restrict__ g1t, const int* __restrict__ nidx,
    const float* __restrict__ h, const float* __restrict__ dtr,
    float* __restrict__ dg1t, float* __restrict__ dh,
    int K, int D, int KH, int NT) {
  constexpr int T = TH;
  __shared__ int s_nidx[BM ? 1 : KHMAX];
  __shared__ float s_dh[KHMAX];
  __shared__ int s_idx[512];
  __shared__ float s_dtr[512];
  SST_BM_SMEM()
  const int n = blockIdx.x, t = threadIdx.x;
  for (int q = t; q < KH; q += T) {
    if (!BM) s_nidx[q] = nidx[size_t(n) * KH + q];
    s_dh[q] = 0.0f;
  }
  const float* hn = h + size_t(n) * KH;   // h read from global (L2-hot)
  for (int q = t; q < K; q += T) {
    s_idx[q] = idx[size_t(n) * K + q];
    s_dtr[q] = dtr[size_t(n) * K + q];
  }
  __syncthreads();
  if (BM) bm_build(nidx + size_t(n) * KH, KH, NT, s_bm, s_pre, s_bw);
  for (int p = t; p < K * D; p += T) {
    const int k = p / D, s = p - k * D;
    const long long rr = s_idx[k];
    const int c = a1[rr * D + s];
    SST_FIND(c, lo, s_nidx, KH)
    if (lo >= 0) {
      const float d = s_dtr[k];
      if (d != 0.0f) {
        if (dg1t != nullptr) atomicAdd(dg1t + rr * D + s, d * hn[lo]);
        atomicAdd(&s_dh[lo], d * sto_f32(g1t[rr * D + s]));
      }
    }
  }
  __syncthreads();
  for (int q = t; q < KH; q += T) dh[size_t(n) * KH + q] = s_dh[q];
}
}  // namespace

std::vector<at::Tensor> sst_fwd(at::Tensor rid, at::Tensor sval,
                                at::Tensor gain, at::Tensor adj,
                                at::Tensor gw,
                                c10::optional<at::Tensor> didx,
                                c10::optional<at::Tensor> dval,
                                at::Tensor gamma, int64_t k_out,
                                int64_t n_targets, double eps,
                                bool use_norm, double sel_beta) {
  TORCH_CHECK(rid.is_cuda() && rid.dtype() == at::kInt && rid.dim() == 2);
  TORCH_CHECK(sel_beta >= 0.0);
  TORCH_CHECK(sval.dtype() == at::kFloat && sval.sizes() == rid.sizes());
  TORCH_CHECK(adj.dtype() == at::kInt && adj.dim() == 2);
  for (auto* tt : {&rid, &sval, &gain, &adj, &gw})
    TORCH_CHECK(tt->is_contiguous());
  const int N = rid.size(0), S = rid.size(1), D = adj.size(1);
  // SENTINEL BASIS = the TARGET-space size, NOT the table row count: half A
  // has an [m, D] table but neuron targets up to N_h (bug found when
  // N_h > m truncated sort bits and collided the sentinel with real ids)
  const int R_rows = int(n_targets);
  const int KO = int(k_out);
  int Kd = 0;
  const int* didx_p = nullptr;
  const float* dval_p = nullptr;
  if (didx.has_value()) {
    TORCH_CHECK(dval.has_value() && didx->is_contiguous() &&
                dval->is_contiguous() && didx->dtype() == at::kInt &&
                dval->dtype() == at::kFloat);
    Kd = didx->size(1);
    didx_p = didx->data_ptr<int>();
    dval_p = dval->data_ptr<float>();
  }
  TORCH_CHECK(S <= 512 && KO <= 4096 && (S & (S - 1)) == 0);
  TORCH_CHECK(gamma.dtype() == at::kFloat && gamma.numel() == 1);
  int rbits = 1;
  while ((1 << rbits) <= R_rows) rbits++;   // covers ids up to SENT = R_rows
  const int U = S * D + Kd;
  TORCH_CHECK(U <= 16384, "sst_fwd: U=", U, " exceeds 16384");

  auto oi = at::empty({N, KO}, rid.options());
  auto ov = at::empty({N, KO}, sval.options());

#define SST_DISPATCH(T, I)                                                    \
  {                                                                           \
    if (gain.scalar_type() == at::kBFloat16)                                  \
      sst_launch<T, I, __nv_bfloat16>(rid, sval, gain, adj, gw, didx_p,       \
                                      dval_p, gamma, oi, ov, S, D, Kd, KO,    \
                                      rbits, R_rows, eps, use_norm, sel_beta); \
    else                                                                      \
      sst_launch<T, I, float>(rid, sval, gain, adj, gw, didx_p, dval_p,       \
                              gamma, oi, ov, S, D, Kd, KO, rbits, R_rows,     \
                              eps, use_norm, sel_beta);                       \
  }
  const int items = (U + 511) / 512;
  switch (items) {
    case 1:  SST_DISPATCH(512, 1);  break;
    case 2:  SST_DISPATCH(512, 2);  break;
    case 3:  SST_DISPATCH(512, 3);  break;
    case 4:  SST_DISPATCH(512, 4);  break;
    case 5:  SST_DISPATCH(512, 5);  break;
    case 6:  SST_DISPATCH(512, 6);  break;
    case 8:  SST_DISPATCH(512, 8);  break;
    case 9:  SST_DISPATCH(512, 9);  break;
    case 16: SST_DISPATCH(512, 16); break;
    case 17: SST_DISPATCH(512, 17); break;
    case 32: SST_DISPATCH(512, 32); break;
    default: {
      int pick = items <= 8 ? 8 : (items <= 16 ? 16 : 32);
      TORCH_CHECK(items <= 32);
      if (pick == 8)  SST_DISPATCH(512, 8)
      else if (pick == 16) SST_DISPATCH(512, 16)
      else SST_DISPATCH(512, 32)
      break;
    }
  }
#undef SST_DISPATCH
  return {oi, ov};
}

// nt > 0: the bitmap + rank lookup over [0, nt) (the *_bm functions);
// 0: the binary search. Returns the dynamic shared memory of the launch.
template <typename K>
size_t bm_smem(K kernel, int64_t nt) {
  if (nt <= 0) return 0;
  TORCH_CHECK(nt <= (1 << 17), "bitmap lookup: n_targets <= 2^17");
  const size_t bytes = size_t((nt + 31) / 32) * 8;
  static std::mutex mu;
  static std::map<void*, size_t> cur;
  std::lock_guard<std::mutex> g(mu);
  size_t& c = cur[reinterpret_cast<void*>(kernel)];
  if (bytes > c) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
    c = bytes;
  }
  return bytes;
}

std::vector<at::Tensor> sst_bwd_impl(at::Tensor rid, at::Tensor sval,
                                     at::Tensor gain, at::Tensor adj,
                                     at::Tensor gw,
                                     c10::optional<at::Tensor> didx,
                                     at::Tensor oi, at::Tensor dov,
                                     at::Tensor gamma, double eps,
                                     bool use_norm, int64_t nt,
                                     bool fuse_dx,
                                     c10::optional<at::Tensor> dgw_out =
                                         c10::nullopt) {
  const int N = rid.size(0), S = rid.size(1), D = adj.size(1);
  const int KO = oi.size(1);
  TORCH_CHECK(S <= 512 && KO <= 4096);
  // the fused source gradients need whole 32-edge chunks per source
  const bool dxm = fuse_dx && nt > 0 && D % 32 == 0 &&
                   int64_t(S) * D / 32 <= 2048;
  int Kd = 0;
  const int* didx_p = nullptr;
  if (didx.has_value()) {
    Kd = didx->size(1);
    didx_p = didx->data_ptr<int>();
  }
  // dgw_out: the table gradient to add into (a parameter's .grad, the
  // site's direct-accumulation path), else a zeroed buffer
  at::Tensor dgw;
  if (dgw_out.has_value()) {
    dgw = *dgw_out;
    TORCH_CHECK(dgw.is_cuda() && dgw.dtype() == at::kFloat &&
                dgw.is_contiguous() && dgw.dim() == 2 &&
                dgw.size(0) == adj.size(0) && dgw.size(1) == D,
                "sst_bwd: dgw_out must be fp32 contiguous [R, D]");
  } else {
    dgw = at::zeros({adj.size(0), D}, sval.options());
  }
  auto dsv = at::empty({N, S}, sval.options());
  auto dgain_c = use_norm ? at::empty({N, S}, sval.options())
                          : at::empty({N, 0}, sval.options());
  auto dgamma_tok = at::empty({N}, sval.options());
  at::Tensor ddv;
  float* ddv_p = nullptr;
  if (Kd) {
    ddv = at::empty({N, Kd}, sval.options());
    ddv_p = ddv.data_ptr<float>();
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  // 256-thread blocks (8 per SM instead of 4) where the token fits them;
  // SEAM_SST_T512=1 (read per call) keeps 512 (the reference)
  // V4 (the kernel's note): 16-byte id loads, wide rows (D >= 64)
  // (whole warps in the walk: S * D / 4 a multiple of 32)
  const bool v4 = dxm && D >= 64 && (int64_t(S) * D / 4) % 32 == 0 &&
                  !std::getenv("SEAM_SST_BWD_V4_REF");
  const bool s256 = nt > 0 && S <= 256 && KO <= 1024 && Kd <= 256 &&
                    (!dxm || int64_t(S) * D / 32 <= 512) &&
                    !std::getenv("SEAM_SST_T512");
  // NEGATIVE (step-23 captures): 128-thread blocks (12-13
  // per SM by shared memory) read 0.221 vs 0.205 ms (sst_bwd) and 0.148 vs
  // 0.130 (sst_tread_bwd) against 256. The kernel takes TH = 128 (the
  // d gamma partials generalize to 512 / TH per thread); not launched.
#define SST_BWD_GO1(SC, BMF, DXF, THV, KMV)                                 \
  {                                                                         \
    if (v4) SST_BWD_GO2(SC, BMF, DXF, THV, KMV, true)                       \
    else SST_BWD_GO2(SC, BMF, DXF, THV, KMV, false)                         \
  }
#define SST_BWD_GO2(SC, BMF, DXF, THV, KMV, V4F)                            \
  {                                                                         \
    const size_t sm = bm_smem(sst_bwd_kernel<SC, BMF, DXF, THV, KMV, V4F>,  \
                              nt);                                          \
    const size_t smk = kpad(sst_bwd_kernel<SC, BMF, DXF, THV, KMV, V4F>,    \
                            THV, sm,                                        \
                            THV == 256 ? "sst_bwd/256" : "sst_bwd");        \
    sst_bwd_kernel<SC, BMF, DXF, THV, KMV, V4F><<<N, THV, smk, stream>>>(   \
        rid.data_ptr<int>(), sval.data_ptr<float>(),                        \
        reinterpret_cast<const SC*>(gain.data_ptr()), adj.data_ptr<int>(),  \
        reinterpret_cast<const SC*>(gw.data_ptr()), didx_p,                 \
        dov.data_ptr<float>(), oi.data_ptr<int>(), gamma.data_ptr<float>(), \
        dgw.data_ptr<float>(), dsv.data_ptr<float>(), ddv_p,                \
        use_norm ? dgain_c.data_ptr<float>() : nullptr,                     \
        dgamma_tok.data_ptr<float>(), S, D, Kd, KO, float(eps),             \
        use_norm ? 1 : 0, int(nt));                                         \
  }
#define SST_BWD_GO(SC, BMF, DXF)                                            \
  {                                                                         \
    if (BMF && s256) SST_BWD_GO1(SC, BMF, DXF, 256, 1024)                   \
    else SST_BWD_GO1(SC, BMF, DXF, 512, 4096)                               \
  }
  const bool bf = gain.scalar_type() == at::kBFloat16;
  if (bf && dxm) SST_BWD_GO(__nv_bfloat16, true, true)
  else if (bf && nt > 0) SST_BWD_GO(__nv_bfloat16, true, false)
  else if (bf) SST_BWD_GO(__nv_bfloat16, false, false)
  else if (dxm) SST_BWD_GO(float, true, true)
  else if (nt > 0) SST_BWD_GO(float, true, false)
  else SST_BWD_GO(float, false, false)
  C10_CUDA_CHECK(cudaGetLastError());
  if (!Kd) ddv = at::empty({N, 0}, sval.options());
  return {dgw, dsv, ddv, dgain_c, dgamma_tok};
}

std::vector<at::Tensor> sst_bwd(at::Tensor rid, at::Tensor sval,
                                at::Tensor gain, at::Tensor adj,
                                at::Tensor gw,
                                c10::optional<at::Tensor> didx,
                                at::Tensor oi, at::Tensor dov,
                                at::Tensor gamma, double eps, bool use_norm) {
  return sst_bwd_impl(rid, sval, gain, adj, gw, didx, oi, dov, gamma, eps,
                      use_norm, 0, false);
}

std::vector<at::Tensor> sst_bwd_bm(at::Tensor rid, at::Tensor sval,
                                   at::Tensor gain, at::Tensor adj,
                                   at::Tensor gw,
                                   c10::optional<at::Tensor> didx,
                                   at::Tensor oi, at::Tensor dov,
                                   at::Tensor gamma, double eps,
                                   bool use_norm, int64_t n_targets,
                                   bool fuse_dx) {
  return sst_bwd_impl(rid, sval, gain, adj, gw, didx, oi, dov, gamma, eps,
                      use_norm, n_targets, fuse_dx);
}

// sst_bwd_bm adding dgw into `dgw_out` (fp32 [R, D]) instead of a new
// zeroed buffer; returns it as the first output
std::vector<at::Tensor> sst_bwd_bm_into(at::Tensor rid, at::Tensor sval,
                                        at::Tensor gain, at::Tensor adj,
                                        at::Tensor gw,
                                        c10::optional<at::Tensor> didx,
                                        at::Tensor oi, at::Tensor dov,
                                        at::Tensor gamma, double eps,
                                        bool use_norm, int64_t n_targets,
                                        bool fuse_dx, at::Tensor dgw_out) {
  return sst_bwd_impl(rid, sval, gain, adj, gw, didx, oi, dov, gamma, eps,
                      use_norm, n_targets, fuse_dx, dgw_out);
}

at::Tensor sst_tread_fwd_impl(at::Tensor idx, at::Tensor a1, at::Tensor g1t,
                              at::Tensor nidx, at::Tensor h, int64_t nt) {
  const int N = idx.size(0), K = idx.size(1), D = a1.size(1), KH = nidx.size(1);
  TORCH_CHECK(K <= 512 && KH <= 4096 && idx.dtype() == at::kInt &&
              nidx.dtype() == at::kInt && h.dtype() == at::kFloat);
  for (auto* tt : {&idx, &a1, &g1t, &nidx, &h}) TORCH_CHECK(tt->is_contiguous());
  auto tr = at::empty({N, K}, h.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  const bool par = K * D <= TRF_PAR_MAX && !std::getenv("SEAM_SST_TREAD_REF");
  const bool r256 = nt > 0 && K <= 256 && KH <= 1024 &&
                    !std::getenv("SEAM_SST_T512");
#define SST_TRF_GO2(SC, BMF, PF, THV, KMV)                                  \
  {                                                                         \
    const size_t sm = bm_smem(sst_tread_fwd_kernel<SC, BMF, PF, THV, KMV>,  \
                              nt);                                          \
    const size_t smk = kpad(sst_tread_fwd_kernel<SC, BMF, PF, THV, KMV>,    \
                            THV, sm, "sst_tread_fwd");                      \
    sst_tread_fwd_kernel<SC, BMF, PF, THV, KMV><<<N, THV, smk, stream>>>(   \
        idx.data_ptr<int>(), a1.data_ptr<int>(),                            \
        reinterpret_cast<const SC*>(g1t.data_ptr()), nidx.data_ptr<int>(),  \
        h.data_ptr<float>(), tr.data_ptr<float>(), K, D, KH, int(nt));      \
  }
#define SST_TRF_GO1(SC, BMF, PF)                                            \
  {                                                                         \
    if (BMF && r256) SST_TRF_GO2(SC, BMF, PF, 256, 1024)                    \
    else SST_TRF_GO2(SC, BMF, PF, 512, 4096)                                \
  }
#define SST_TRF_GO(SC, BMF)                                                 \
  {                                                                         \
    if (par) SST_TRF_GO1(SC, BMF, true)                                     \
    else SST_TRF_GO1(SC, BMF, false)                                        \
  }
  const bool bf = g1t.scalar_type() == at::kBFloat16;
  if (bf && nt > 0) SST_TRF_GO(__nv_bfloat16, true)
  else if (bf) SST_TRF_GO(__nv_bfloat16, false)
  else if (nt > 0) SST_TRF_GO(float, true)
  else SST_TRF_GO(float, false)
  C10_CUDA_CHECK(cudaGetLastError());
  return tr;
}

at::Tensor sst_tread_fwd(at::Tensor idx, at::Tensor a1, at::Tensor g1t,
                         at::Tensor nidx, at::Tensor h) {
  return sst_tread_fwd_impl(idx, a1, g1t, nidx, h, 0);
}

at::Tensor sst_tread_fwd_bm(at::Tensor idx, at::Tensor a1, at::Tensor g1t,
                            at::Tensor nidx, at::Tensor h,
                            int64_t n_targets) {
  return sst_tread_fwd_impl(idx, a1, g1t, nidx, h, n_targets);
}

std::vector<at::Tensor> sst_tread_bwd_impl(at::Tensor idx, at::Tensor a1,
                                           at::Tensor g1t, at::Tensor nidx,
                                           at::Tensor h, at::Tensor dtr,
                                           bool want_dg, int64_t nt,
                                           c10::optional<at::Tensor> dg_out =
                                               c10::nullopt) {
  const int N = idx.size(0), K = idx.size(1), D = a1.size(1), KH = nidx.size(1);
  TORCH_CHECK(K <= 512 && KH <= 4096 && dtr.dtype() == at::kFloat);
  for (auto* tt : {&idx, &a1, &g1t, &nidx, &h, &dtr}) TORCH_CHECK(tt->is_contiguous());
  at::Tensor dg1t;
  if (want_dg && dg_out.has_value()) {
    dg1t = *dg_out;
    TORCH_CHECK(dg1t.is_cuda() && dg1t.dtype() == at::kFloat &&
                dg1t.is_contiguous() && dg1t.dim() == 2 &&
                dg1t.size(0) == a1.size(0) && dg1t.size(1) == D,
                "sst_tread_bwd: dg_out must be fp32 contiguous [R, D]");
  } else {
    dg1t = want_dg ? at::zeros({a1.size(0), D}, h.options())
                   : at::empty({0}, h.options());
  }
  float* dgp = want_dg ? dg1t.data_ptr<float>() : nullptr;
  auto dh = at::empty({N, KH}, h.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  const bool b256 = nt > 0 && KH <= 1024 && !std::getenv("SEAM_SST_T512");
#define SST_TRB_GO1(SC, BMF, THV, KMV)                                      \
  {                                                                         \
    const size_t sm = bm_smem(sst_tread_bwd_kernel<SC, BMF, THV, KMV>, nt); \
    const size_t smk = kpad(sst_tread_bwd_kernel<SC, BMF, THV, KMV>, THV,   \
                            sm, "sst_tread_bwd");                           \
    sst_tread_bwd_kernel<SC, BMF, THV, KMV><<<N, THV, smk, stream>>>(       \
        idx.data_ptr<int>(), a1.data_ptr<int>(),                            \
        reinterpret_cast<const SC*>(g1t.data_ptr()), nidx.data_ptr<int>(),  \
        h.data_ptr<float>(), dtr.data_ptr<float>(), dgp,                    \
        dh.data_ptr<float>(), K, D, KH, int(nt));                           \
  }
#define SST_TRB_GO(SC, BMF)                                                 \
  {                                                                         \
    if (BMF && b256) SST_TRB_GO1(SC, BMF, 256, 1024)                        \
    else SST_TRB_GO1(SC, BMF, 512, 4096)                                    \
  }
  const bool bf = g1t.scalar_type() == at::kBFloat16;
  if (bf && nt > 0) SST_TRB_GO(__nv_bfloat16, true)
  else if (bf) SST_TRB_GO(__nv_bfloat16, false)
  else if (nt > 0) SST_TRB_GO(float, true)
  else SST_TRB_GO(float, false)
  C10_CUDA_CHECK(cudaGetLastError());
  return {dg1t, dh};
}

std::vector<at::Tensor> sst_tread_bwd(at::Tensor idx, at::Tensor a1,
                                      at::Tensor g1t, at::Tensor nidx,
                                      at::Tensor h, at::Tensor dtr) {
  return sst_tread_bwd_impl(idx, a1, g1t, nidx, h, dtr, true, 0);
}

std::vector<at::Tensor> sst_tread_bwd_bm(at::Tensor idx, at::Tensor a1,
                                         at::Tensor g1t, at::Tensor nidx,
                                         at::Tensor h, at::Tensor dtr,
                                         int64_t n_targets) {
  return sst_tread_bwd_impl(idx, a1, g1t, nidx, h, dtr, true, n_targets);
}

// sst_tread_bwd_bm adding dg1t into `dg_out` (fp32 [R, D])
std::vector<at::Tensor> sst_tread_bwd_bm_into(at::Tensor idx, at::Tensor a1,
                                              at::Tensor g1t, at::Tensor nidx,
                                              at::Tensor h, at::Tensor dtr,
                                              int64_t n_targets,
                                              at::Tensor dg_out) {
  return sst_tread_bwd_impl(idx, a1, g1t, nidx, h, dtr, true, n_targets,
                            dg_out);
}

// segment gather-sum onto a given ascending target list (the
// where/what sparse MLP): out[n, q] = sum_{(k,s): adj[idx_k, s] = list[q]}
// w[idx_k, s] * x_k. The tread backward's dh walk with no dG.
at::Tensor sst_gather_sum(at::Tensor idx, at::Tensor adj, at::Tensor w,
                          at::Tensor list, at::Tensor x) {
  auto h = at::zeros({list.size(0), list.size(1)}, x.options());
  return sst_tread_bwd_impl(idx, adj, w, list, h, x, false, 0)[1];
}

at::Tensor sst_gather_sum_bm(at::Tensor idx, at::Tensor adj, at::Tensor w,
                             at::Tensor list, at::Tensor x,
                             int64_t n_targets) {
  auto h = at::zeros({list.size(0), list.size(1)}, x.options());
  return sst_tread_bwd_impl(idx, adj, w, list, h, x, false, n_targets)[1];
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sst_tread_fwd", &sst_tread_fwd, "transpose read forward (tr [N,K])");
  m.def("sst_tread_bwd", &sst_tread_bwd, "transpose read backward (dg1t, dh)");
  m.def("sst_gather_sum", &sst_gather_sum,
        "out[n,q] = sum_{adj[idx_k,s]=list[q]} w[idx_k,s] x_k (no dG)");
  m.def("sst_fwd", &sst_fwd, "sparse_scatter_topk forward (oi, ov)");
  m.def("sst_bwd", &sst_bwd,
        "sparse_scatter_topk backward (dgw, dsval, ddval, dgain_c, dgamma_tok)");
  // the same with the bitmap + rank lookup over [0, n_targets)
  m.def("sst_bwd_bm", &sst_bwd_bm, "sst_bwd, bitmap lookup");
  m.def("sst_tread_fwd_bm", &sst_tread_fwd_bm, "sst_tread_fwd, bitmap lookup");
  m.def("sst_tread_bwd_bm", &sst_tread_bwd_bm, "sst_tread_bwd, bitmap lookup");
  // the same adding the table gradient into a given fp32 tensor
  m.def("sst_bwd_bm_into", &sst_bwd_bm_into, "sst_bwd_bm into dgw_out");
  m.def("sst_tread_bwd_bm_into", &sst_tread_bwd_bm_into,
        "sst_tread_bwd_bm into dg_out");
  m.def("sst_gather_sum_bm", &sst_gather_sum_bm,
        "sst_gather_sum, bitmap lookup");
}

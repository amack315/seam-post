// Factorized head queries (heads.head_queries, the deduplicated form)
// fused per token: one CTA per (b, t).
//
// Forward, for token t: pool entry p (packed id -> core row, channel
// g_in(p)) with coefficient c_p proposes its W_Q targets: entry e = p * D +
// d targets core feature wq_adj[row_p, d] with weight w_e = wq_g[row_p, d]
// c_p. Entries are sorted by target (cub::BlockRadixSort on the id bits),
// equal targets form runs, and run r gets q(g', r) = sum over its entries of
// w_e A[g', g_in(e)] (fp32, sorted order). Candidate c = g' * L + r (L =
// P * D slots; unused slots and (g' > 0, target >= m_head) are invalid, key
// -1). Per channel the top `floor` candidates by (key, lowest r) with key >
// 0 get key + 1e30 (the torch path's repeated argmax). Keys are optionally
// bf16-rounded, the top Q (seam_topk::block_topk, ties to the lowest c) are
// emitted in candidate order: packed id, q (0 when invalid), channel.
// Same selection and values as the torch path up to its run sums' order
// (it sums by atomics); deterministic.
// With a value map (q_fwd_vm, cfg.head_vmap; VM = true) vmt [m_core, G - 1]
// int32 holds sigma_{g'-1}(j) at [j, g' - 1]: candidate (g' > 0, r) is
// valid where sigma_{g'-1}(target) >= 0 (instead of target < m_head) and
// reads slot m_core + (g' - 1) * m_head + sigma_{g'-1}(target); a sixth
// output carries the targets unmapped, packed with m_head = m_core (the
// W_Q evidence's ids), as heads.head_queries' map path. The backward works
// on candidate indices and needs no map. VM = false: unchanged.
//
// Backward: from the forward's runs (entry -> run, int16) and the selected
// candidates (-1: invalid), per entry dw_e = sum_g' dq(g', r) A[g', g_in];
// out: dwg_e = dw_e c_p (the caller index_adds it into W_Q's gradient),
// dc_p = sum_d dw_e wq_g, and per-token partials dA[g', g] = sum over
// entries with g_in = g of dq(g', r) w_e, all in fixed orders.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

#include "topk_select.cuh"

namespace {

constexpr int THREADS = 256;
constexpr int NW = THREADS / 32;
constexpr int ITEMS = 2;
constexpr int LMAX = THREADS * ITEMS;   // P * D <= 512
constexpr int GMAX = 16;
constexpr int PMAX = 64;
constexpr int FMAX = 4;
constexpr int QMAX = 256;

// Run walks: the entry weights and their input channels are
// kept in sorted order and A transposed ([g_in, GMAX]), so a run's walk
// reads them contiguously and each entry's channel factors as float4s:
// 0.440 -> 0.350 ms per call on a real-text capture, bit-identical (the
// same products in the same order).
// The top-Q's two candidate-bounding switches (the selection is the same
// under every setting; -DQ_ROT=0 -DTOPK_REFINE=0 is the reference build):
//  Q_ROT: block_topk bounds the candidates by the Q-th largest of the
//   threads' slice maxima. With plain striped slices (candidate c in slice
//   c % THREADS) a run's keys of all G channels share a slice, and a run
//   with a large sum is large in every channel, so the top keys sat in few
//   slices: on a real-text capture (24 layers, step 25, 8,192 tokens; 4,608
//   keys, Q = 64) 354 keys on average passed the threshold (max 469), more
//   than the 256 the ranking takes in 99.3% of tokens, which then ran the
//   4-pass radix select (0.18 of the kernel's 0.554 ms). Rotating the run
//   index by Q_ROT per channel puts them in G different slices: 72
//   candidates on average (p99 91, max 107), kernel 0.439 ms.
//  TOPK_REFINE: above this many candidates block_topk tightens the
//   threshold to the Q-th key's exact 16-bit prefix before ranking. Rarely
//   reached once rotated (25 of 8,192 tokens at 96; no time difference at
//   96 or 128); 64 refines most tokens and is slower (0.455). Without the
//   rotation it cannot help: the candidates exceed what it handles.
#ifndef Q_ROT
#define Q_ROT 29
#endif
#ifndef TOPK_REFINE
#define TOPK_REFINE 96
#endif
#ifndef Q_TRIM
#define Q_TRIM 1
#endif

using Sort = cub::BlockRadixSort<unsigned, THREADS, ITEMS, short, 5>;
using Scan = cub::BlockScan<int, THREADS>;

__device__ __forceinline__ float tof(float x) { return x; }
__device__ __forceinline__ float tof(__nv_bfloat16 x) {
  return __bfloat162float(x);
}
__device__ __forceinline__ float unord(unsigned u) {
  return __uint_as_float((u & 0x80000000u) ? (u ^ 0x80000000u) : ~u);
}

#ifndef Q_BITONIC
#define Q_BITONIC 1         // the target sort as a bitonic network (below)
#endif
// An ascending bitonic sort of the block's 512 keys (thread t holds
// positions 2t, 2t+1): stride 1 inside a thread, 2 .. 32 by warp shuffles,
// 64 .. 256 through shared memory. With unique keys (target << 9 |
// entry) the result is the stable radix sort's by target, entries in order.
__device__ __forceinline__ void bitonic512(unsigned (&k)[ITEMS],
                                           unsigned* sm) {
  static_assert(ITEMS == 2 && THREADS == 256, "512 keys");
  const int tid = threadIdx.x;
#pragma unroll
  for (int stage = 1; stage <= 9; stage++) {
#pragma unroll
    for (int jj = stage - 1; jj >= 0; jj--) {
      const int s = 1 << jj;
      if (s >= 64) {      // a warp holds 64 positions
#pragma unroll
        for (int j = 0; j < 2; j++) sm[tid * 2 + j] = k[j];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const int p = tid * 2 + j;
          const unsigned o = sm[p ^ s];
          const bool lower = (p & s) == 0;
          const bool asc = ((p >> stage) & 1) == 0;
          k[j] = (lower == asc) ? min(k[j], o) : max(k[j], o);
        }
        __syncthreads();
      } else if (s >= 2) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
          const int p = tid * 2 + j;
          const unsigned o = __shfl_xor_sync(0xffffffffu, k[j], s >> 1);
          const bool lower = (p & s) == 0;
          const bool asc = ((p >> stage) & 1) == 0;
          k[j] = (lower == asc) ? min(k[j], o) : max(k[j], o);
        }
      } else {
        const bool asc = (((tid * 2) >> stage) & 1) == 0;
        const unsigned a = k[0], c = k[1];
        if ((a > c) == asc) {
          k[0] = c;
          k[1] = a;
        }
      }
    }
  }
}

struct QRuns {
  unsigned skey[LMAX];   // sorted targets
  short sent[LMAX];      // sorted position -> entry
  short rof[LMAX];       // entry -> run
  int rstart[LMAX + 1];
  float we[LMAX];        // entry weights w_e, in SORTED order
  unsigned char sg[LMAX];  // input channel of each sorted entry
  unsigned char gin[PMAX];
  __align__(16) float A[GMAX * GMAX];   // A transposed: At[g_in * GMAX + g]
  int nr;
};

__device__ __forceinline__ void unpack(int64_t id, int64_t mc, int64_t mh,
                                       int64_t& row, int& ch) {
  if (id < mc) {
    row = id;
    ch = 0;
  } else {
    row = (id - mc) % mh;
    ch = int((id - mc) / mh) + 1;
  }
}

template <typename T>
__device__ void build_qruns(const int* __restrict__ pool_id,
                            const T* __restrict__ pool_c,
                            const int* __restrict__ wq_adj,
                            const float* __restrict__ wq_g,
                            const float* __restrict__ A, int bt, int P,
                            int D, int G, int end_bit, int64_t mc,
                            int64_t mh, QRuns& R,
                            typename Sort::TempStorage& tmp,
                            typename Scan::TempStorage& stmp) {
  const int tid = threadIdx.x;
  const int L = P * D;
  for (int i = tid; i < GMAX * GMAX; i += THREADS) {
    const int gi = i / GMAX, g = i % GMAX;
    R.A[i] = (g < G && gi < G) ? A[g * G + gi] : 0.0f;
  }
  const unsigned sentinel = (1u << end_bit) - 1u;
  unsigned keys[ITEMS];
  short vals[ITEMS];
#pragma unroll
  for (int j = 0; j < ITEMS; j++) {
    const int e = tid * ITEMS + j;
    if (e < L) {
      const int p = e / D, d = e % D;
      int64_t row;
      int ch;
      unpack(pool_id[size_t(bt) * P + p], mc, mh, row, ch);
      if (d == 0) R.gin[p] = (unsigned char)ch;
      keys[j] = unsigned(wq_adj[row * D + d]);
      R.we[e] = wq_g[row * D + d] * tof(pool_c[size_t(bt) * P + p]);
    } else {
      keys[j] = sentinel;
    }
    vals[j] = short(e);
  }
#if Q_BITONIC
  if (end_bit <= 23) {
    unsigned ck[ITEMS];
#pragma unroll
    for (int j = 0; j < ITEMS; j++)
      ck[j] = (keys[j] << 9) | unsigned(tid * ITEMS + j);
    bitonic512(ck, reinterpret_cast<unsigned*>(&tmp));
#pragma unroll
    for (int j = 0; j < ITEMS; j++) {
      keys[j] = ck[j] >> 9;
      vals[j] = short(ck[j] & 511u);
    }
  } else
#endif
  Sort(tmp).Sort(keys, vals, 0, end_bit);
  float sw[ITEMS];
  unsigned char sgi[ITEMS];
#pragma unroll
  for (int j = 0; j < ITEMS; j++) {
    const bool in = tid * ITEMS + j < L;
    sw[j] = in ? R.we[vals[j]] : 0.0f;
    sgi[j] = in ? R.gin[vals[j] / D] : 0;
  }
#pragma unroll
  for (int j = 0; j < ITEMS; j++) {
    R.skey[tid * ITEMS + j] = keys[j];
    R.sent[tid * ITEMS + j] = vals[j];
  }
  __syncthreads();
  // weights and channels in sorted order: the run walks read them
  // contiguously
#pragma unroll
  for (int j = 0; j < ITEMS; j++) {
    R.we[tid * ITEMS + j] = sw[j];
    R.sg[tid * ITEMS + j] = sgi[j];
  }
  int f[ITEMS];
  int cnt = 0;
#pragma unroll
  for (int j = 0; j < ITEMS; j++) {
    const int i = tid * ITEMS + j;
    f[j] = (i < L) && (i == 0 || keys[j] != R.skey[i - 1]);
    cnt += f[j];
  }
  int off, total;
  Scan(stmp).ExclusiveSum(cnt, off, total);
  int r = off - 1;
#pragma unroll
  for (int j = 0; j < ITEMS; j++) {
    const int i = tid * ITEMS + j;
    if (i < L) {
      if (f[j]) {
        r++;
        R.rstart[r] = i;
      }
      R.rof[vals[j]] = short(r);
    }
  }
  if (tid == 0) {
    R.nr = total;
    R.rstart[total] = L;
  }
  __syncthreads();
}

// q(g, r): the run's entries in sorted order (the same sequence wherever
// it is computed)
__device__ __forceinline__ float run_q(const QRuns& R, int r, int g, int G,
                                       int D) {
  float a = 0.0f;
  for (int i = R.rstart[r]; i < R.rstart[r + 1]; i++)
    a += R.we[i] * R.A[R.sg[i] * GMAX + g];
  return a;
}

template <typename T, bool KEY16, bool VM>
__global__ __launch_bounds__(THREADS) void q_fwd_kernel(
    const int* __restrict__ pool_id, const T* __restrict__ pool_c,
    const int* __restrict__ wq_adj, const float* __restrict__ wq_g,
    const float* __restrict__ A, const int* __restrict__ vmt,
    int64_t* __restrict__ q_raw, int64_t* __restrict__ q_ids,
    void* __restrict__ q_cout, int* __restrict__ q_ch,
    int* __restrict__ osel, short* __restrict__ rof_out, int P, int D,
    int G, int end_bit, int64_t mc, int64_t mh, int Q, int floor,
    bool out16) {
  // out16: the coefficients written as bf16 (round to nearest even, as
  // the caller's .to(bfloat16) of the fp32 values)
  extern __shared__ __align__(16) unsigned char dyn[];
  __shared__ QRuns R;
  __shared__ typename Scan::TempStorage stmp;
  __shared__ seam_topk::Scratch<THREADS> sc;
  __shared__ int sel[QMAX];
  __shared__ int marked[GMAX][FMAX];
  auto& tmp = *reinterpret_cast<typename Sort::TempStorage*>(dyn);
  unsigned* keys = reinterpret_cast<unsigned*>(dyn);   // after the sort
  const int tid = threadIdx.x;
  const int bt = blockIdx.x;
  build_qruns<T>(pool_id, pool_c, wq_adj, wq_g, A, bt, P, D, G, end_bit, mc,
                 mh, R, tmp, stmp);
  const int L = P * D, nr = R.nr;
#if Q_TRIM
  // Candidates (g, r) exist for the nr runs only (~400 of 512 on real
  // text). With nr >= Q, channel 0 alone holds nr > -1 keys, so no empty
  // slot (key -1) can be selected: the keys are laid out with a channel
  // stride of nr instead of L (c = g * nr + r: the same order), and the
  // floor scans and the selection skip the empty slots. Bit-identical;
  // osel is written in the L-stride layout the backward reads.
  const int LS = nr >= Q ? nr : L;
#else
  const int LS = L;
#endif
  const int NC = G * LS;
#if defined(Q_STOP) && Q_STOP == 1   // (bench only: stage costs)
  if (tid == 0) q_ch[size_t(bt) * Q] = nr;
  return;
#endif
  for (int e = tid; e < L; e += THREADS)
    rof_out[size_t(bt) * L + e] = R.rof[e];
  const unsigned kneg = seam_topk::ord_key(-1.0f);
  for (int r = tid; r < LS; r += THREADS) {
    if (r < nr) {
      const bool small = int64_t(R.skey[R.rstart[r]]) < mh;
      // VM: bit g = channel g > 0 has a slot for this run's target
      unsigned vb = 0;
      if (VM) {
        const int* vr = vmt + size_t(R.skey[R.rstart[r]]) * (G - 1);
        for (int g = 1; g < G; g++) vb |= unsigned(vr[g - 1] >= 0) << g;
      }
      float acc[GMAX];
#pragma unroll
      for (int g = 0; g < GMAX; g++) acc[g] = 0.0f;
      for (int i = R.rstart[r]; i < R.rstart[r + 1]; i++) {
        const float w = R.we[i];
        const float4* ar =
            reinterpret_cast<const float4*>(&R.A[R.sg[i] * GMAX]);
#pragma unroll
        for (int c4 = 0; c4 < GMAX / 4; c4++) {
          if (c4 * 4 < G) {
            const float4 a4 = ar[c4];
            const float av[4] = {a4.x, a4.y, a4.z, a4.w};
#pragma unroll
            for (int q = 0; q < 4; q++)
              if (c4 * 4 + q < G) acc[c4 * 4 + q] += w * av[q];
          }
        }
      }
#pragma unroll
      for (int g = 0; g < GMAX; g++)
        if (g < G)
          keys[g * LS + r] =
              (g == 0 || (VM ? ((vb >> g) & 1u) != 0 : small))
                  ? seam_topk::ord_key(fabsf(acc[g]))
                  : kneg;
    } else {
      for (int g = 0; g < G; g++) keys[g * LS + r] = kneg;
    }
  }
  __syncthreads();
#if defined(Q_STOP) && Q_STOP == 2
  if (tid == 0) q_ch[size_t(bt) * Q] = int(keys[0]);
  return;
#endif
  if (floor > 0) {
    // per channel: the top `floor` by (key, lowest r), one warp each.
    // (One pass keeping a sorted top-floor list per lane, merged across the
    // warp by shuffles, was SLOWER at floor 2: 0.91 -> 1.03 ms per call
    // with static-index rank merges, 1.13 with a two-pointer merge's
    // local-memory lists. All channels at once, each thread's
    // two runs' keys in registers, a round of warp-shuffle maxima per
    // channel plus a cross-warp pass: 0.350 -> 0.435 ms per call, slower
    // too. The 9th channel's scan split over all 8 warps (slices, a
    // combine and two barriers per round) instead of warp 0 scanning two
    // channels: 0.351 -> 0.362, slower.)
    const int lane = tid & 31, w = tid >> 5;
    for (int g = w; g < G; g += NW) {
      for (int f = 0; f < floor; f++) {
        unsigned bk = 0;
        int br = 0x7fffffff;
        for (int r = lane; r < LS; r += 32) {
          bool skip = false;
          for (int q = 0; q < f; q++) skip |= marked[g][q] == r;
          const unsigned k = keys[g * LS + r];
          if (!skip && (k > bk || (k == bk && r < br))) {
            bk = k;
            br = r;
          }
        }
        for (int o = 16; o > 0; o >>= 1) {
          const unsigned ok = __shfl_xor_sync(0xffffffffu, bk, o);
          const int orr = __shfl_xor_sync(0xffffffffu, br, o);
          if (ok > bk || (ok == bk && orr < br)) {
            bk = ok;
            br = orr;
          }
        }
        if (lane == 0) marked[g][f] = br;
        __syncwarp();
      }
      if (lane == 0) {
        for (int f = 0; f < floor; f++) {
          const int r = marked[g][f];
          const float a = unord(keys[g * LS + r]);
          if (a > 0.0f) keys[g * LS + r] = seam_topk::ord_key(a + 1e30f);
        }
      }
    }
    __syncthreads();
  }
#if defined(Q_STOP) && Q_STOP == 3
  if (tid == 0) q_ch[size_t(bt) * Q] = int(keys[0]);
  return;
#endif
  unsigned m = 0;
#if Q_ROT
  // block_topk's slices: candidate (g, r) belongs to thread (r + Q_ROT * g)
  // % THREADS, so the keys of one run, which are large together across the
  // channels, fall in G different slices (see the note at Q_ROT)
  for (int g = 0; g < G; g++) {
    for (int r = (tid + THREADS - (Q_ROT * g) % THREADS) % THREADS; r < LS;
         r += THREADS) {
      const int c = g * LS + r;
      unsigned k = keys[c];
      if (KEY16) {
        k = seam_topk::ord_key(__float2bfloat16(unord(k)));
        keys[c] = k;
      }
      m = max(m, k);
    }
  }
#else
  for (int c = tid; c < NC; c += THREADS) {
    unsigned k = keys[c];
    if (KEY16) {
      k = seam_topk::ord_key(__float2bfloat16(unord(k)));
      keys[c] = k;
    }
    m = max(m, k);
  }
#endif
  seam_topk::block_topk<THREADS, int, TOPK_REFINE>(keys, NC, Q, m, sel, sc);
#if defined(Q_STOP) && Q_STOP == 4
  if (tid == 0) {                    // candidates: collected, after refining
    q_ch[size_t(bt) * Q] = sc.cnt;
    q_ch[size_t(bt) * Q + 1] = sc.cnt2;
  }
  return;
#endif
  for (int j = tid; j < Q; j += THREADS) {
    const int c = sel[j], g = c / LS, r = c % LS;
    const int64_t uid = r < nr ? int64_t(R.skey[R.rstart[r]]) : 0;
    const size_t o = size_t(bt) * Q + j;
    bool ok;
    if (VM) {
      // sigma at the target (unused run slots: target 0's, as the torch
      // path's placeholder)
      const int sl = g == 0 ? 0 : vmt[size_t(uid) * (G - 1) + g - 1];
      ok = r < nr && (g == 0 || sl >= 0);
      q_ids[o] = g == 0 ? uid
                        : mc + (g - 1) * mh +
                              (sl >= 0 ? int64_t(sl) : uid % mh);
      q_raw[o] = g == 0 ? uid
                        : mc + (g - 1) * mc + (sl >= 0 ? uid : uid % mh);
    } else {
      ok = r < nr && (g == 0 || uid < mh);
      q_ids[o] = g == 0 ? uid : mc + (g - 1) * mh + uid % mh;
    }
    const float qv = ok ? run_q(R, r, g, G, D) : 0.0f;
    if (out16)
      reinterpret_cast<__nv_bfloat16*>(q_cout)[o] = __float2bfloat16(qv);
    else
      reinterpret_cast<float*>(q_cout)[o] = qv;
    q_ch[o] = g;
    osel[o] = ok ? g * L + r : -1;   // the backward's L-stride layout
  }
}

template <typename T>
__global__ __launch_bounds__(THREADS) void q_bwd_kernel(
    const int* __restrict__ pool_id, const T* __restrict__ pool_c,
    const float* __restrict__ wq_g, const float* __restrict__ A,
    const int* __restrict__ wq_adj_unused, const short* __restrict__ rof_in,
    const int* __restrict__ osel, const void* __restrict__ dq_,
    bool dq16,
    float* __restrict__ dwg, T* __restrict__ dpc,
    float* __restrict__ dA, int P, int D, int G, int64_t mc, int64_t mh,
    int Q, float* __restrict__ dwq) {
  // dwq != nullptr: the W_Q gain gradients are added into dwq [m, D] here
  // (atomics, as the index_add_ they replace) and dwg is not written
  extern __shared__ __align__(16) unsigned char dyn[];
  // the per-entry arrays the (g, p) and p loops walk along d are stored
  // transposed, [d][p] with a padded row (P + 1): lanes take consecutive p,
  // so their reads hit distinct banks (entry-major, a warp's 32 lanes read
  // with a stride of D words: 16-way conflicts at D = 16)
  __shared__ short rof[LMAX];
  __shared__ short rofT[2 * LMAX];
  __shared__ float wgsT[2 * LMAX];
  __shared__ float dwsT[2 * LMAX];
  __shared__ float cp[PMAX];
  __shared__ unsigned char gin[PMAX];
  __shared__ float As[GMAX * GMAX];
  __shared__ float sgp[GMAX * PMAX];
  __shared__ int64_t rowp[PMAX];
  float* dsel = reinterpret_cast<float*>(dyn);          // [G * L]
  const int tid = threadIdx.x;
  const int bt = blockIdx.x;
  const int L = P * D;
  for (int i = tid; i < G * G; i += THREADS) As[i] = A[i];
  for (int p = tid; p < P; p += THREADS) {
    int64_t row;
    int ch;
    unpack(pool_id[size_t(bt) * P + p], mc, mh, row, ch);
    gin[p] = (unsigned char)ch;
    cp[p] = tof(pool_c[size_t(bt) * P + p]);
    rowp[p] = row;
  }
  __syncthreads();
  for (int e = tid; e < L; e += THREADS) {
    // the entry's row from the staged rowp (the id was re-read from global
    // memory and unpacked (two 64-bit divisions) per entry)
    const int64_t row = rowp[e / D];
    const int tix = (e % D) * (P + 1) + e / D;
    wgsT[tix] = wq_g[row * D + e % D];
    const short rr = rof_in[size_t(bt) * L + e];
    rof[e] = rr;
    rofT[tix] = rr;
  }
  for (int c = tid; c < G * L; c += THREADS) dsel[c] = 0.0f;
  __syncthreads();
  for (int j = tid; j < Q; j += THREADS) {
    const size_t o = size_t(bt) * Q + j;
    const int c = osel[o];
    if (c >= 0)
      dsel[c] = dq16 ? __bfloat162float(
                           reinterpret_cast<const __nv_bfloat16*>(dq_)[o])
                     : reinterpret_cast<const float*>(dq_)[o];
  }
  __syncthreads();
  for (int e = tid; e < L; e += THREADS) {
    const int r = rof[e], gi = gin[e / D];
    float g = 0.0f;
    for (int q = 0; q < G; q++) g += dsel[q * L + r] * As[q * G + gi];
    dwsT[(e % D) * (P + 1) + e / D] = g;
    if (dwq != nullptr)
      atomicAdd(&dwq[rowp[e / D] * D + e % D], g * cp[e / D]);
    else
      dwg[size_t(bt) * L + e] = g * cp[e / D];
  }
  for (int x = tid; x < G * P; x += THREADS) {
    const int g = x / P, p = x % P;
    float a = 0.0f;
    for (int d = 0; d < D; d++) {
      const int t = d * (P + 1) + p;
      a += dsel[g * L + rofT[t]] * (wgsT[t] * cp[p]);
    }
    sgp[g * PMAX + p] = a;
  }
  __syncthreads();
  for (int p = tid; p < P; p += THREADS) {
    float a = 0.0f;
    for (int d = 0; d < D; d++) {
      const int t = d * (P + 1) + p;
      a += dwsT[t] * wgsT[t];
    }
    // in pool_c's dtype (the caller's .to(dtype): round to nearest even)
    if constexpr (std::is_same<T, float>::value)
      dpc[size_t(bt) * P + p] = a;
    else
      dpc[size_t(bt) * P + p] = __float2bfloat16(a);
  }
  for (int x = tid; x < G * G; x += THREADS) {
    const int g = x / G, gg = x % G;
    float a = 0.0f;
    for (int p = 0; p < P; p++)
      if (gin[p] == gg) a += sgp[g * PMAX + p];
    dA[size_t(bt) * G * G + x] = a;
  }
}

size_t dyn_bytes(int L, int G) {
  return std::max(sizeof(typename Sort::TempStorage), size_t(L) * G * 4);
}

template <typename K>
void set_smem(K kern, size_t dyn) {
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                       int(dyn));
}

}  // namespace

std::vector<at::Tensor> q_fwd_impl(at::Tensor pool_id, at::Tensor pool_c,
                                   at::Tensor wq_adj, at::Tensor wq_g,
                                   at::Tensor A, const at::Tensor* vmt,
                                   int64_t end_bit, int64_t mc, int64_t mh,
                                   int64_t Q, int64_t floor, bool key16,
                                   bool out16) {
  TORCH_CHECK(pool_id.is_cuda() && pool_id.dim() == 3 &&
              pool_id.is_contiguous() && pool_id.scalar_type() == at::kInt);
  TORCH_CHECK(pool_c.sizes() == pool_id.sizes() && pool_c.is_contiguous());
  TORCH_CHECK(wq_adj.scalar_type() == at::kInt && wq_adj.is_contiguous() &&
              wq_g.scalar_type() == at::kFloat && wq_g.is_contiguous() &&
              wq_g.sizes() == wq_adj.sizes() &&
              A.scalar_type() == at::kFloat && A.is_contiguous());
  const int B = pool_id.size(0), T_ = pool_id.size(1), P = pool_id.size(2);
  const int D = wq_adj.size(1), G = A.size(0);
  const int L = P * D;
  TORCH_CHECK(L <= LMAX && G <= GMAX && P <= PMAX && Q <= QMAX &&
                  Q <= G * L && floor <= FMAX && end_bit >= 1 &&
                  end_bit <= 31,
              "q_heads: shape out of range");
  if (vmt != nullptr)
    TORCH_CHECK(vmt->is_cuda() && vmt->scalar_type() == at::kInt &&
                    vmt->is_contiguous() && vmt->dim() == 2 &&
                    vmt->size(0) == mc && vmt->size(1) == G - 1,
                "q_heads: value map [m_core, n_h] int32");
  auto q_ids = at::empty({B, T_, Q}, pool_id.options().dtype(at::kLong));
  auto q_raw = vmt != nullptr ? at::empty_like(q_ids) : at::Tensor();
  auto q_c = at::empty({B, T_, Q}, pool_id.options().dtype(
                                       out16 ? at::kBFloat16 : at::kFloat));
  auto q_ch = at::empty({B, T_, Q}, pool_id.options());
  auto osel = at::empty({B, T_, Q}, pool_id.options());
  auto rof = at::empty({B, T_, L}, pool_id.options().dtype(at::kShort));
  if (B * T_ == 0) {
    if (vmt != nullptr) return {q_ids, q_c, q_ch, osel, rof, q_raw};
    return {q_ids, q_c, q_ch, osel, rof};
  }
  const size_t dyn = dyn_bytes(L, G);
  auto stream = at::cuda::getCurrentCUDAStream();
#define Q_FWD1(TT, K16, VM)                                                 \
  {                                                                         \
    auto kern = q_fwd_kernel<TT, K16, VM>;                                  \
    set_smem(kern, dyn);                                                    \
    kern<<<B * T_, THREADS, dyn, stream>>>(                                 \
        pool_id.data_ptr<int>(),                                            \
        reinterpret_cast<const TT*>(pool_c.data_ptr()),                     \
        wq_adj.data_ptr<int>(), wq_g.data_ptr<float>(), A.data_ptr<float>(), \
        VM ? vmt->data_ptr<int>() : nullptr,                                \
        VM ? q_raw.data_ptr<int64_t>() : nullptr,                           \
        q_ids.data_ptr<int64_t>(), q_c.data_ptr(),                          \
        q_ch.data_ptr<int>(), osel.data_ptr<int>(), rof.data_ptr<short>(),  \
        P, D, G, int(end_bit), mc, mh, int(Q), int(floor), out16);          \
  }
#define Q_FWD(TT, K16)                                                      \
  {                                                                         \
    if (vmt != nullptr) Q_FWD1(TT, K16, true)                               \
    else Q_FWD1(TT, K16, false)                                             \
  }
  if (pool_c.scalar_type() == at::kFloat) {
    if (key16) Q_FWD(float, true) else Q_FWD(float, false)
  } else {
    TORCH_CHECK(pool_c.scalar_type() == at::kBFloat16, "q_heads: fp32/bf16");
    if (key16) Q_FWD(__nv_bfloat16, true)
    else Q_FWD(__nv_bfloat16, false)
  }
#undef Q_FWD
#undef Q_FWD1
  C10_CUDA_CHECK(cudaGetLastError());
  if (vmt != nullptr) return {q_ids, q_c, q_ch, osel, rof, q_raw};
  return {q_ids, q_c, q_ch, osel, rof};
}

std::vector<at::Tensor> q_fwd2(at::Tensor pool_id, at::Tensor pool_c,
                              at::Tensor wq_adj, at::Tensor wq_g,
                              at::Tensor A, int64_t end_bit, int64_t mc,
                              int64_t mh, int64_t Q, int64_t floor,
                              bool key16, bool out16) {
  return q_fwd_impl(pool_id, pool_c, wq_adj, wq_g, A, nullptr, end_bit, mc,
                    mh, Q, floor, key16, out16);
}

// with a value map vmt [m_core, n_h] int32 (sigma_h(j) at [j, h]):
// {q_ids, q_c, q_ch, osel, rof, q_raw}
std::vector<at::Tensor> q_fwd_vm(at::Tensor pool_id, at::Tensor pool_c,
                                 at::Tensor wq_adj, at::Tensor wq_g,
                                 at::Tensor A, at::Tensor vmt,
                                 int64_t end_bit, int64_t mc, int64_t mh,
                                 int64_t Q, int64_t floor, bool key16,
                                 bool out16) {
  return q_fwd_impl(pool_id, pool_c, wq_adj, wq_g, A, &vmt, end_bit, mc, mh,
                    Q, floor, key16, out16);
}

std::vector<at::Tensor> q_bwd_impl(at::Tensor pool_id, at::Tensor pool_c,
                                   at::Tensor wq_g, at::Tensor A,
                                   at::Tensor rof, at::Tensor osel,
                                   at::Tensor dq, int64_t mc, int64_t mh,
                                   bool scatter) {
  const int B = pool_id.size(0), T_ = pool_id.size(1), P = pool_id.size(2);
  const int D = wq_g.size(1), G = A.size(0), Q = osel.size(2);
  const int L = P * D;
  TORCH_CHECK((dq.scalar_type() == at::kFloat ||
               dq.scalar_type() == at::kBFloat16) && dq.is_contiguous() &&
              dq.sizes() == osel.sizes() && osel.is_contiguous() &&
              rof.scalar_type() == at::kShort && rof.is_contiguous() &&
              rof.numel() == int64_t(B) * T_ * L);
  TORCH_CHECK(L <= LMAX && G <= GMAX && P <= PMAX);
  auto f32 = pool_c.options().dtype(at::kFloat);
  auto dwg = scatter ? at::zeros({wq_g.size(0), D}, f32)
                     : at::empty({B, T_, P, D}, f32);
  auto dpc = at::empty({B, T_, P}, pool_c.options());
  auto dA = at::empty({B * T_, G * G}, f32);
  if (B * T_ == 0) return {dwg, dpc, dA.sum(0)};
  const size_t dyn = size_t(G) * L * 4;
  auto stream = at::cuda::getCurrentCUDAStream();
#define Q_BWD(TT)                                                           \
  {                                                                         \
    auto kern = q_bwd_kernel<TT>;                                           \
    set_smem(kern, dyn);                                                    \
    kern<<<B * T_, THREADS, dyn, stream>>>(                                 \
        pool_id.data_ptr<int>(),                                            \
        reinterpret_cast<const TT*>(pool_c.data_ptr()),                     \
        wq_g.data_ptr<float>(), A.data_ptr<float>(), nullptr,               \
        rof.data_ptr<short>(), osel.data_ptr<int>(), dq.data_ptr(),         \
        dq.scalar_type() == at::kBFloat16,                                  \
        scatter ? nullptr : dwg.data_ptr<float>(),                         \
        reinterpret_cast<TT*>(dpc.data_ptr()),                              \
        dA.data_ptr<float>(), P, D, G, mc, mh, Q,                           \
        scatter ? dwg.data_ptr<float>() : nullptr);                         \
  }
  if (pool_c.scalar_type() == at::kFloat) Q_BWD(float)
  else Q_BWD(__nv_bfloat16)
#undef Q_BWD
  C10_CUDA_CHECK(cudaGetLastError());
  return {dwg, dpc, dA.sum(0)};
}

std::vector<at::Tensor> q_bwd(at::Tensor pool_id, at::Tensor pool_c,
                              at::Tensor wq_g, at::Tensor A, at::Tensor rof,
                              at::Tensor osel, at::Tensor dq, int64_t mc,
                              int64_t mh) {
  return q_bwd_impl(pool_id, pool_c, wq_g, A, rof, osel, dq, mc, mh, false);
}

// q_bwd with W_Q's gain gradient summed into a dense [m, D] table in the
// kernel: {dwq, dpc, dA}
std::vector<at::Tensor> q_bwd_scatter(at::Tensor pool_id, at::Tensor pool_c,
                                      at::Tensor wq_g, at::Tensor A,
                                      at::Tensor rof, at::Tensor osel,
                                      at::Tensor dq, int64_t mc, int64_t mh) {
  return q_bwd_impl(pool_id, pool_c, wq_g, A, rof, osel, dq, mc, mh, true);
}

// the coefficients in fp32 (as measured on captured calls)
std::vector<at::Tensor> q_fwd(at::Tensor pool_id, at::Tensor pool_c,
                              at::Tensor wq_adj, at::Tensor wq_g,
                              at::Tensor A, int64_t end_bit, int64_t mc,
                              int64_t mh, int64_t Q, int64_t floor,
                              bool key16) {
  return q_fwd2(pool_id, pool_c, wq_adj, wq_g, A, end_bit, mc, mh, Q, floor,
                key16, false);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("q_fwd", &q_fwd, "fused head queries forward");
  m.def("q_fwd2", &q_fwd2,
        "fused head queries forward, coefficients optionally bf16");
  m.def("q_fwd_vm", &q_fwd_vm,
        "fused head queries forward through a value map");
  m.def("q_bwd", &q_bwd, "fused head queries backward");
  m.def("q_bwd_scatter", &q_bwd_scatter,
        "fused head queries backward, W_Q gradient scattered in-kernel");
}

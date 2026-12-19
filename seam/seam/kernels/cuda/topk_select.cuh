// Block-wide exact top-k over a shared-memory array of order-preserving
// uint32 keys (see row_topk.cu for the method and its measurements).
// Ties at the k-th key go to the lowest indices; the selected indices are
// written to sel[0..k) in ascending index order. Deterministic.
#pragma once
#include <cuda_bf16.h>

namespace seam_topk {

__device__ __forceinline__ unsigned ord_bits(unsigned u) {
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ unsigned ord_key(float x) {
  return ord_bits(__float_as_uint(x));
}
__device__ __forceinline__ unsigned ord_key(__nv_bfloat16 x) {
  return ord_bits(__float_as_uint(__bfloat162float(x)));
}

constexpr int CAP = 256;   // swept: 128 slower on tie-heavy rows, 512 on small W

template <int THREADS>
struct Scratch {
  unsigned cu[CAP];
  int ci[CAP];
  int cr[CAP];
  int hist[256];
  int cnt;
  unsigned digit;
  int krem;
  int cnt2;
  int w_above[THREADS / 32], w_tie[THREADS / 32];
};

// su: [W] keys in shared memory (read only). m: this thread's maximum over
// its slice of the keys: ANY partition of su into THREADS slices, one per
// thread (su[tid], su[tid + THREADS], ... is the plain one; callers usually
// have the maximum from the load; 0 if the thread owns nothing).
// k <= THREADS, k <= W. Every thread must call it. Returns after a
// __syncthreads with sel filled.
//
// The slices only bound the candidates: the selection is the same for every
// partition. The bound is as tight as the slice maxima are independent: when
// the large keys share slices (the query kernel's keys of one run across its
// channels, the positional kernel's across its heads), the k-th largest
// maximum falls far below the k-th largest key and several times k entries
// become candidates. q_heads.cu spreads such keys over slices (Q_ROT);
// pos_heads.cu, whose maxima come from registers, refines instead.
//
// REFINE > 0: when more than REFINE candidates (and at most CAP) were
// collected, the threshold is tightened to the exact 16-bit prefix of the
// k-th key by a second bisection, over the candidates (one per thread), and
// the survivors (k plus the ties inside that prefix) are compacted in
// place before the ranking, whose two passes cost O(candidates^2). Same
// selection: every top-k entry has key >= the k-th key >= its prefix.
// Costs 16 barriers; pays off above ~100 candidates (measurements at the
// two callers). TOPK_STOP (bench only) returns after a stage: 1 the first
// bisection, 2 the collection, 3 the refinement.
__device__ __forceinline__ unsigned key_at(const unsigned* su, int i) {
  return su[i];
}
// 16-bit keys: the upper half of an order-preserving key whose lower half
// is not needed to order the row (bf16-exact values)
__device__ __forceinline__ unsigned key_at(const unsigned short* su, int i) {
  return unsigned(su[i]) << 16;
}

template <int THREADS, typename OutT, int REFINE = 0,
          typename KeyT = unsigned>
__device__ void block_topk(const KeyT* su, int W, int k, unsigned m,
                           OutT* sel, Scratch<THREADS>& sc) {
  constexpr int NW = THREADS / 32;
  static_assert(REFINE == 0 || CAP <= THREADS, "one candidate per thread");
  const int tid = threadIdx.x;
  if (tid == 0) sc.cnt = 0;
#ifdef TOPK_STOP
  if (tid == 0) sc.cnt2 = -1;
#endif
  // tau: the largest 16-bit key prefix that at least k slice maxima reach
  // (bisection by block counts; <= the k-th largest maximum, within its
  // 16-bit bucket). The top-k slice maxima are k distinct entries >= tau,
  // so every top-k entry has key >= tau.
  unsigned tau = 0;
  for (int b = 31; b >= 16; b--) {
    const unsigned c = tau | (1u << b);
    if (__syncthreads_count(m >= c) >= k) tau = c;
  }
#if defined(TOPK_STOP) && TOPK_STOP == 1   // (bench only: stage costs)
  return;
#endif
  for (int i = tid; i < W; i += THREADS) {
    const unsigned u = key_at(su, i);
    if (u >= tau) {
      const int p = atomicAdd(&sc.cnt, 1);
      if (p < CAP) {
        sc.cu[p] = u;
        sc.ci[p] = i;
      }
    }
  }
  __syncthreads();
  int cnt = sc.cnt;
#if defined(TOPK_STOP) && TOPK_STOP == 2
  return;
#endif
  if (REFINE > 0 && cnt > REFINE && cnt <= CAP) {
    const bool has = tid < cnt;
    const unsigned u = has ? sc.cu[tid] : 0u;
    const int i = has ? sc.ci[tid] : 0;
    if (tid == 0) sc.cnt2 = 0;
    unsigned t2 = 0;
    for (int b = 31; b >= 16; b--) {
      const unsigned c = t2 | (1u << b);
      if (__syncthreads_count(has && u >= c) >= k) t2 = c;
    }
    // every thread read its candidate before those barriers: in place
    const bool keep = has && u >= t2;
    const unsigned kb = __ballot_sync(0xffffffffu, keep);
    if (kb) {
      const int lane = tid & 31, lead = __ffs(kb) - 1;
      int base = 0;
      if (lane == lead) base = atomicAdd(&sc.cnt2, __popc(kb));
      base = __shfl_sync(0xffffffffu, base, lead);
      if (keep) {
        const int p = base + __popc(kb & ((1u << lane) - 1u));
        sc.cu[p] = u;
        sc.ci[p] = i;
      }
    }
    __syncthreads();
    cnt = sc.cnt2;
  }
#if defined(TOPK_STOP) && TOPK_STOP == 3
  return;
#endif
  if (cnt <= CAP) {
    for (int c = tid; c < cnt; c += THREADS) {
      const unsigned u = sc.cu[c];
      const int i = sc.ci[c];
      int r = 0;
#pragma unroll 8
      for (int j = 0; j < cnt; j++) {
        const unsigned v = sc.cu[j];
        r += (v > u) || (v == u && sc.ci[j] < i);
      }
      sc.cr[c] = r;
    }
    __syncthreads();
    for (int c = tid; c < cnt; c += THREADS) {
      if (sc.cr[c] < k) {
        const int i = sc.ci[c];
        int pos = 0;
#pragma unroll 8
        for (int j = 0; j < cnt; j++) pos += (sc.cr[j] < k) && (sc.ci[j] < i);
        sel[pos] = OutT(i);
      }
    }
    __syncthreads();
    return;
  }
  // tie-heavy rows: radix select of the k-th key over the whole array
  unsigned prefix = 0, mask = 0;
  int krem = k;
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int b = tid; b < 256; b += THREADS) sc.hist[b] = 0;
    __syncthreads();
    // warp-aggregated: arrays of equal keys (all-zero rows) would otherwise
    // serialize every atomic on one bin
    for (int i0 = 0; i0 < W; i0 += THREADS) {
      const int i = i0 + tid;
      const unsigned u = i < W ? key_at(su, i) : 0u;
      const bool in = i < W && (u & mask) == prefix;
      const unsigned act = __ballot_sync(0xffffffffu, in);
      if (in) {
        const int d = (u >> shift) & 255;
        const unsigned peers = __match_any_sync(act, d);
        if ((threadIdx.x & 31) == __ffs(peers) - 1)
          atomicAdd(&sc.hist[d], __popc(peers));
      }
    }
    __syncthreads();
    if (tid < 32) {
      // lane l owns bins 255 - 8l .. 248 - 8l (descending digits)
      int loc[8];
      int s = 0;
      for (int q = 0; q < 8; q++) {
        loc[q] = sc.hist[255 - 8 * tid - q];
        s += loc[q];
      }
      int inc = s;
      for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, inc, o);
        if (tid >= o) inc += t;
      }
      const int exc = inc - s;
      if (exc < krem && inc >= krem) {
        int a = exc;
        for (int q = 0; q < 8; q++) {
          if (a + loc[q] >= krem) {
            sc.digit = 255 - 8 * tid - q;
            sc.krem = krem - a;
            break;
          }
          a += loc[q];
        }
      }
    }
    __syncthreads();
    prefix |= sc.digit << shift;
    mask |= 255u << shift;
    krem = sc.krem;
    __syncthreads();
  }
  const unsigned thr = prefix;               // the k-th key; take krem ties
  const int lane = tid & 31, w = tid >> 5;
  const int seg = ((W + NW - 1) / NW + 31) & ~31;
  const int beg = w * seg, end = min(W, beg + seg);
  int na = 0, nt = 0;
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    const unsigned u = i < end ? key_at(su, i) : 0u;
    na += __popc(__ballot_sync(0xffffffffu, i < end && u > thr));
    nt += __popc(__ballot_sync(0xffffffffu, i < end && u == thr));
  }
  if (lane == 0) {
    sc.w_above[w] = na;
    sc.w_tie[w] = nt;
  }
  __syncthreads();
  int a0 = 0, t0 = 0;
  for (int q = 0; q < w; q++) {
    a0 += sc.w_above[q];
    t0 += sc.w_tie[q];
  }
  int sel_before = a0 + min(t0, krem);
  int tie_before = t0;
  const unsigned lt = (1u << lane) - 1u;
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    const unsigned u = i < end ? key_at(su, i) : 0u;
    const bool above = i < end && u > thr;
    const bool tie = i < end && u == thr;
    const unsigned tb = __ballot_sync(0xffffffffu, tie);
    const bool take = above || (tie && tie_before + __popc(tb & lt) < krem);
    const unsigned sb = __ballot_sync(0xffffffffu, take);
    if (take) sel[sel_before + __popc(sb & lt)] = OutT(i);
    sel_before += __popc(sb);
    tie_before += __popc(tb);
  }
  __syncthreads();
}

}  // namespace seam_topk

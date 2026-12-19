// Sort-free SpGEMM + top-k: four alternatives to sst_fwd (sparse_mlp.cu),
// on its interface (source list rid/sval with rmsnorm x gain, an [R, D]
// edge table adj/gw, ascending sentinel-padded output). OPTIONAL: the
// model calls them when cfg.sm_agg is "bitmap" / "hrank" / "hash" /
// "race" (kernels/agg_select.py drive); the default stays sst_fwd (the
// recipe uses "bitmap").
//
// One CTA of 512 threads per token. A candidate is one edge of one source:
// (target id, w = gw * x_hat). Nothing is sorted and no candidate is moved:
//
//   agg_race    one seat per bucket (approximate).
//               bucket_r(id) = mix(id ^ salt_r) & (Br - 1). Pass 1: every
//               candidate offers pack = (key << idx_bits | slot) to its
//               bucket by a 32-bit atomicMax (key = the top bits of |w|,
//               slot = the candidate's index). Pass 1b: the winning
//               candidate writes its id (single writer). Pass 2: every
//               candidate whose id won adds itself; the others race into
//               round 2's table, if there is one. APPROXIMATE: a target
//               that loses its bucket in every round is dropped. Memory
//               is 16 B per BUCKET, whatever the candidate count; with
//               ITEMS = 0 the candidates are re-gathered in every pass
//               instead of held in registers (any fan-out).
//   agg_hash    open addressing, one table of HS >= 2U slots: find the
//               id's slot or atomicCAS an empty one, then add. EXACT.
//   agg_bitmap  a bitmap over target ids: pass 1 sets the id's bit, a
//               prefix popcount gives every present id its rank, pass 2
//               adds at the rank. The sums are dense, in ascending id
//               order. EXACT; needs n_targets / 8 bytes of shared memory.
//               Streams too, with capped tables (any fan-out).
//   agg_hrank   the same over a bitmap of HASHED ids (any id width): the
//               rank is the id's slot unless another id claimed it first;
//               those few go to an overflow region of the table. EXACT.
//
// Sums are integers (fix_add: fixed point scaled by the token's largest
// |w|, a signed high word and an unsigned low word, two 32-bit atomicAdds),
// so they do not depend on arrival order: the usual objection to hash
// accumulation (fp32 atomicAdd order) does not apply.
//
// Selection (AGG_TAIL): one 256-bin histogram of the keys' prefixes below
// the largest key, a pairwise rank of the bin that crosses k_out (sst_fwd's
// 4-level radix, kth_select, when that bin is too full), then an ascending
// emit through a bitmap over the selected ids (position = the number of
// selected ids below). Exact ties at the threshold go to the smallest ids
// (sst_fwd's rule). At k_out <= 256 AGG_TAIL_SMALL needs no id bitmap.
// LIMITS: n_targets <= 2^17 unless k_out <= 256 (race / hash / hrank);
// agg_bitmap always n_targets <= 2^17; gain / gw fp32; rounds <= 2.
//
// Variants (flags): 1 = stream (race: re-gather per pass, any fan-out);
// 2 = pack the target id, not the candidate index, into the race word
// (ties to the larger id; no pass 1b and no id table: 12 B per bucket;
// ids of at most 17 bits); 256 = at k_out <= 256 use the id-bitmap tail
// instead of the small-k tail (which needs no bitmap and is the only one
// when n_targets > 2^17). fp32 atomicAdd sums (old flag 4) were SLOWER
// than the integer sums (bitmap 0.84 vs 0.78 ms, race 0.62 vs 0.58, hash
// 1.74 vs 1.81) besides not being reproducible, and are gone.
// Experiment bits: 8 = warp-aggregated level-0 histogram in the radix
// fallback (NEGATIVE); 16 = the token rms by a warp-shuffle sum (1 barrier;
// default: sst_fwd's 9-barrier tree, the same rounding as sst_fwd);
// 32 = coarse trim: keep only the keys above the threshold's histogram bin
// (at most KO, usually a few fewer; for the race, whose selection is
// approximate anyway); 64 = sst_fwd's 4-level radix select instead of the
// one-histogram + pairwise-rank select.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include "tree_sum.cuh"
#include "kpad.cuh"

#include <map>
#include <mutex>

namespace {

// Minimum CTAs per SM the compiler must leave room for: it caps the
// registers per thread at 65536 / (threads x this) and spills the rest.
// OCCUPANCY IS THE FIRST-ORDER KNOB of these kernels (B200,
// real inputs, ms per call): without a cap the race compiled to 2 CTAs
// per SM after one more double in its state (0.54 -> 1.02 at R1 B1024,
// 0.92 -> 1.73 at R2 B4096) and the bitmap kernel to 3 (0.74 -> 0.88).
// With the caps: race 4 -> 0.50 / 0.94 (3: 0.53 / 0.91), hash 3 -> 1.24
// (1: 1.55, 2: 1.56), bitmap 4 -> 0.68. Per kernel (loader: defs=).
// THREADS PER CTA (loader: threads=): 512 by default. An SM runs at most
// 2048 threads, i.e. 4 CTAs of 512; when a kernel's tables allow fewer CTAs
// than that (shared memory: ~220 KB per SM), 1024-thread CTAs put the same
// 2048 threads on 2 CTAs of up to 110 KB each.
#ifndef AGG_THREADS
#define AGG_THREADS 512
#endif
#ifndef AGG_MINB_RACE
#define AGG_MINB_RACE (AGG_THREADS > 512 ? 2 : 4)
#endif
#ifndef AGG_MINB_HASH
#define AGG_MINB_HASH (AGG_THREADS > 512 ? 2 : 3)
#endif
// Blocks per SM (-DKPAD probe, step-23 drive capture, U =
// 4096, 256 threads): 4 -> 3 -> 2 blocks read 0.321 -> 0.373 -> 0.489 ms
// (latency-bound), but raising it does not pay: registers 64 and the
// 53 KB tables both bind at 4; with a table cap of 3072 (exact: tokens
// over it are redone) and AGG_MINB_BITMAP = 5 (48 registers) 5 blocks fit
// and read 0.327, = 6 (40 registers) 0.341, against 0.321-0.323 as is.
#ifndef AGG_MINB_BITMAP
#define AGG_MINB_BITMAP (AGG_THREADS > 512 ? 2 : 4)
#endif
constexpr int AT = AGG_THREADS;   // 256, 512 or 1024
constexpr int AW = AT / 32;

__device__ __forceinline__ unsigned amix(unsigned x) {   // lowbias32
  x ^= x >> 16; x *= 0x7feb352du;
  x ^= x >> 15; x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

__device__ __forceinline__ unsigned round_salt(unsigned salt, int r) {
  return amix(salt + unsigned(r) * 0x9E3779B9u + 0x632BE5ABu);
}

// per-token salt from one seed per call (seam/kernels/agg_select.py
// token_salt is the same function)
__device__ __forceinline__ unsigned agg_token_salt(unsigned seed, int n) {
  return amix(seed ^ amix(unsigned(n) * 0x9E3779B1u + 0x85EBCA6Bu))
         & 0x7fffffffu;
}

struct Fix { int sh; int lo_bits; };   // two ints: registers decide occupancy

// maxbits: fp32 bits of (an upper bound of) the token's largest |w|
__device__ __forceinline__ Fix fix_params(unsigned maxbits, int idx_bits) {
  const int e = int(maxbits >> 23) - 127;          // |w| < 2^(e + 1)
  Fix f;
  f.lo_bits = 32 - idx_bits;
  f.sh = (62 - 2 * idx_bits) - 1 - e;
  return f;
}

// 2^k as a double, built from its bits (|k| < 1023): the scale of the
// fixed point. A multiply by it is exact; ldexp() per candidate was a
// measurable part of the add pass.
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

template <bool FIXED>
__device__ __forceinline__ void acc_add(int* hi, unsigned* lo, float w,
                                        const Fix& f) {
  if (FIXED) fix_add(hi, lo, w, f);
  else atomicAdd(reinterpret_cast<float*>(hi), w);
}

template <bool FIXED>
__device__ __forceinline__ float acc_get(int hi, unsigned lo, const Fix& f) {
  return FIXED ? fix_get(hi, lo, f) : __uint_as_float(unsigned(hi));
}

// The block-wide helpers below are NOT inlined. With all of them forced
// inline, agg_hash_kernel faulted with "misaligned address" at the first
// block_excl_scan after its select, on valid addresses, the fault moving
// with any edit (nvcc 13.0, sm_100; a debug build with this one
// function out of line ran clean). The calls cost nothing measurable.
//
// Each folds per-warp results through shared memory. The fold over the AW
// warps is done by warp 0 alone (lane q owns warp q) and broadcast: every
// thread then reads one or two words instead of looping over AW of them
// (instructions per warp are what these kernels cost).

// s_wt[q] = warp totals -> s_wt2[q] = exclusive prefix, s_wt2[AW] = total
__device__ __forceinline__ void fold_prefix(const int* s_wt, int* s_wt2) {
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    const int v = lane < AW ? s_wt[lane] : 0;
    int inc = v;
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += u;
    }
    if (lane < AW) s_wt2[lane] = inc - v;
    if (lane == 31) s_wt2[AW] = inc;
  }
}

// exclusive prefix of `local` over the block's threads
__device__ __noinline__ int block_excl_scan(int local, int* s_wt, int* s_wt2,
                                            int& total) {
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
  total = s_wt2[AW];
  const int base = s_wt2[wp];
  __syncthreads();
  return base + inc - local;
}

__device__ __noinline__ unsigned block_max(unsigned v, int* s_wt,
                                           int* s_wt2) {
  for (int o = 16; o; o >>= 1)
    v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
  if ((threadIdx.x & 31) == 0) s_wt[threadIdx.x >> 5] = int(v);
  __syncthreads();
  if (threadIdx.x < 32) {
    unsigned m = threadIdx.x < AW ? unsigned(s_wt[threadIdx.x]) : 0u;
    for (int o = 16; o; o >>= 1)
      m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (threadIdx.x == 0) s_wt2[AW] = int(m);
  }
  __syncthreads();
  const unsigned m = unsigned(s_wt2[AW]);
  __syncthreads();
  return m;
}

// block sum and block max
__device__ __noinline__ void block_sum_max(int local, unsigned lmax,
                                           int* s_wt, int* s_wt2,
                                           int& total, unsigned& gmax) {
  for (int o = 16; o; o >>= 1) {
    local += __shfl_xor_sync(0xffffffffu, local, o);
    lmax = max(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
  }
  if ((threadIdx.x & 31) == 0) {
    s_wt[threadIdx.x >> 5] = local;
    s_wt2[threadIdx.x >> 5] = int(lmax);
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    int tot = threadIdx.x < AW ? s_wt[threadIdx.x] : 0;
    unsigned m = threadIdx.x < AW ? unsigned(s_wt2[threadIdx.x]) : 0u;
    for (int o = 16; o; o >>= 1) {
      tot += __shfl_xor_sync(0xffffffffu, tot, o);
      m = max(m, __shfl_xor_sync(0xffffffffu, m, o));
    }
    if (threadIdx.x == 0) {
      s_wt[AW] = tot;
      s_wt2[AW] = int(m);
    }
  }
  __syncthreads();
  total = s_wt[AW];
  gmax = unsigned(s_wt2[AW]);
  __syncthreads();
}

// warp 0: the highest of 256 bins b whose suffix count reaches KO.
// out[0] = b, out[1] = the count in the bins above b, out[2] = hist[b].
__device__ __noinline__ void hist_cross(const unsigned* s_hist, int KO,
                                           unsigned* out) {
  if (threadIdx.x >= 32) return;
  const int lane = threadIdx.x;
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
    if (best < 0 && incl >= unsigned(KO)) {
      best = lane * 8 + q;
      best_excl = incl - s_hist[best];
    }
  }
  int wl = best >= 0 ? lane : -1;
  for (int s = 1; s < 32; s <<= 1)
    wl = max(wl, __shfl_down_sync(0xffffffffu, wl, s));
  wl = __shfl_sync(0xffffffffu, wl, 0);
  if (lane == wl && best >= 0) {
    out[0] = unsigned(best);
    out[1] = best_excl;
    out[2] = s_hist[best];
  }
}

constexpr int ACAP = 128;   // keys of the threshold bin ranked pairwise
// floats in the rms scratch, reused for s_hist[256] + s_ck / s_ci[ACAP]
constexpr int ASCR = AT > 256 + 2 * ACAP ? AT : 256 + 2 * ACAP;

// pre[w] = number of set bits in bm[0 .. w); returns the total
__device__ __noinline__ int prefix_popc(const unsigned* bm, int* pre,
                                        int NW, int* s_wt, int* s_wt2) {
  const int C = (NW + AT - 1) / AT;
  const int c0 = min(NW, int(threadIdx.x) * C), c1 = min(NW, c0 + C);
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
  const int total = s_wt2[AW];
  int run = s_wt2[wp] + inc - local;
  for (int w = c0; w < c1; w++) {
    pre[w] = run;
    run += __popc(bm[w]);
  }
  __syncthreads();
  return total;
}

// sst_fwd's threshold select on shared-memory keys su[W] (0 = no entry):
// thr = the KO-th largest key, above = the number of keys above its last
// histogram bucket. Call only when more than KO keys are nonzero.
__device__ __noinline__ void kth_select(const unsigned* su, int W, int KO,
                           unsigned* s_hist, unsigned* s_bcast,
                           unsigned& thr, unsigned& above, bool agg0,
                           int levels) {
  const int t = threadIdx.x;
  if (t == 0) { s_bcast[0] = 0u; s_bcast[1] = 0u; }
  __syncthreads();
  thr = 0; above = 0;
  for (int level = 0; level < levels; level++) {
    const int shift = 24 - 8 * level;
    if (t < 256) s_hist[t] = 0;
    __syncthreads();
    if (level == 0 && agg0) {
      // lanes with the same digit add once. NEGATIVE (B200,
      // real inputs): slower than one atomicAdd per key (bitmap 0.776 vs
      // 0.750 ms, race 1.008 vs 0.972); off unless flag 8
      for (int i0 = 0; i0 < W; i0 += AT) {
        const int i = i0 + t;
        const unsigned rk = i < W ? su[i] : 0u;
        const bool in = rk != 0u;
        const unsigned act = __ballot_sync(0xffffffffu, in);
        if (in) {
          const int d = int(rk >> 24);
          const unsigned peers = __match_any_sync(act, d);
          if ((t & 31) == __ffs(peers) - 1)
            atomicAdd(&s_hist[d], unsigned(__popc(peers)));
        }
      }
    } else {
      for (int i = t; i < W; i += AT) {
        const unsigned rk = su[i];
        if (rk == 0u) continue;
        if (level == 0 || (rk >> (shift + 8)) == (thr >> (shift + 8)))
          atomicAdd(&s_hist[(rk >> shift) & 255], 1u);
      }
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
}

__host__ __device__ __forceinline__ size_t al16(size_t x) {
  return (x + 15) & ~size_t(15);
}

// stage the sources: s_rid, s_x = rmsnorm(val) * gain (sst_fwd's order)
#define AGG_STAGE()                                                         \
  const int n = blockIdx.x;                                                 \
  const int t = threadIdx.x;                                                \
  {                                                                         \
    float v = 0.0f;                                                         \
    if (t < S) {                                                            \
      s_rid[t] = rid[size_t(n) * S + t];                                    \
      v = sval[size_t(n) * S + t];                                          \
    }                                                                       \
    float ss;                                                               \
    if (kflags & 16) {                                                      \
      float sq = (t < S) ? v * v : 0.0f;                                    \
      for (int o = 16; o; o >>= 1)                                          \
        sq += __shfl_xor_sync(0xffffffffu, sq, o);                          \
      if ((t & 31) == 0) s_red[t >> 5] = sq;                                \
      __syncthreads();                                                      \
      ss = 0.0f;                                                            \
      for (int q = 0; q < AW; q++) ss += s_red[q];                          \
    } else {                                                                \
      s_red[t] = (t < S) ? v * v : 0.0f;                                    \
      ss = tree_sum_exact<AT>(s_red);                                       \
    }                                                                       \
    const float r = 1.0f / sqrtf(fmaxf(ss / S, 1e-30f) + eps);              \
    const float x = (t < S) ? v * r * gain[s_rid[t]] : 0.0f;                \
    __syncthreads();                                                        \
    if (t < S) s_x[t] = x;                                                  \
    __syncthreads();                                                        \
  }

// candidate `slot` of this token: id, w (gathered)
#define AGG_GATHER(slot, id, w)                                             \
  {                                                                         \
    const int sp_ = dshift >= 0 ? (slot) >> dshift : (slot) / D;            \
    const int s_ = (slot) - sp_ * D;                                        \
    const long long rr_ = s_rid[sp_];                                       \
    id = adj[rr_ * D + s_];                                                 \
    w = gw[rr_ * D + s_] * s_x[sp_];                                        \
  }

// loop over this thread's candidates: registers (ITEMS > 0) or re-gather.
// A candidate with w == 0 (a zero-valued source) is still a candidate: the
// exact kernels list its target (sst_fwd does: a zero-sum target takes a
// leftover output slot, smallest id first); the race skips it (reference).
#define AGG_FOR(BODY)                                                       \
  for (int j = 0; j < (ITEMS > 0 ? ITEMS : items); j++) {                   \
    const int slot = j * AT + t;                                            \
    if (slot >= U) break;                                                   \
    int id;                                                                 \
    float w;                                                                \
    if (ITEMS > 0) {                                                        \
      id = kr[j];                                                           \
      w = vr[j];                                                            \
    } else {                                                                \
      AGG_GATHER(slot, id, w)                                               \
    }                                                                       \
    { BODY }                                                                \
  }

// flags from a threshold with ties: s_lo[i] = ABOVE or (PRED and among the
// first ROOM of the NTIES entries with PRED, by ascending IDEXPR). ABOVE and
// PRED are expressions in rk (= s_lo[i]) and i. The id order goes through
// the bitmap TBM / TPRE (TNW words, left zeroed), only when NTIES > ROOM.
#define AGG_TIES(W, ABOVE, PRED, NTIES, ROOM, IDEXPR, TBM, TPRE, TNW)       \
  if ((NTIES) > (ROOM)) {                                                   \
    for (int i = t; i < (W); i += AT) {                                     \
      const unsigned rk = s_lo[i];                                          \
      if (PRED) {                                                           \
        const int id = (IDEXPR);                                            \
        atomicOr(&TBM[id >> 5], 1u << (id & 31));                           \
      }                                                                     \
    }                                                                       \
    __syncthreads();                                                        \
    prefix_popc(TBM, TPRE, (TNW), s_wt, s_wt2);                                    \
    for (int i = t; i < (W); i += AT) {                                     \
      const unsigned rk = s_lo[i];                                          \
      bool sel = (ABOVE);                                                   \
      if (PRED) {                                                           \
        const int id = (IDEXPR);                                            \
        sel = TPRE[id >> 5] + __popc(TBM[id >> 5]                           \
                                     & ((1u << (id & 31)) - 1u)) < (ROOM);  \
      }                                                                     \
      s_lo[i] = sel ? 1u : 0u;                                              \
    }                                                                       \
    __syncthreads();                                                        \
    for (int i = t; i < (TNW); i += AT) TBM[i] = 0u;                        \
    __syncthreads();                                                        \
  } else {                                                                  \
    for (int i = t; i < (W); i += AT) {                                     \
      const unsigned rk = s_lo[i];                                          \
      s_lo[i] = ((ABOVE) || (PRED)) ? 1u : 0u;                              \
    }                                                                       \
    __syncthreads();                                                        \
  }

// THE TAIL, shared by the three kernels: sums -> values and keys, the KO
// largest keys, ascending rows. Entry i of [0, W) is live when LIVE; its
// sum is in s_hi / s_lo, its target id is IDEXPR, and MIDX is an index
// that orders the entries like their ids, over a bitmap MBM / MPRE of MNW
// words (the id itself for the race and the hash table; the entry's own
// rank for the bitmap kernel, whose entries are already in id order). The
// output position of a selected entry is the number of selected MIDX
// below it.
//
// Passes over the table are what the tail costs (each ~ a pass over the
// candidates), so they are fused:
//   1  value + key (+ count, max key);  W <= KO: nothing to trim, the
//      selected entries are marked in MBM here and passes 2-3 are skipped
//   2  one 256-bin histogram of the keys' 12-bit prefixes below the
//      largest key (16 bins per octave, 16 octaves; smaller keys share
//      bin 0) -> the bin that crosses KO
//   3  entries above that bin are selected and marked; the bin's own keys
//      (a few dozen) are collected and ranked pairwise by (key desc, MIDX
//      asc); the first `room` of them are selected and marked
//   4  prefix popcount of MBM, then every selected entry writes its row
// Exact: ties at the threshold go to the smallest ids (sst_fwd's rule),
// and when fewer than KO keys are nonzero and HASZ, live entries whose sum
// is zero take the remaining slots, smallest id first. More than ACAP keys
// in the crossing bin (tie-heavy rows) or flag 64: sst_fwd's 4-level radix
// (kth_select) and AGG_TIES. Flag 32 (coarse): keep only the bins above
// the crossing one (at most KO entries; for the race).
#define AGG_DIG(rk) max(int((rk) >> 19) - base, 0)
// bench: -DAGG_NO_RANK skips the crossing bin's pairwise rank (wrong
// selection). Step-23 drive capture (B200): 0.319 vs 0.322 ms -- the rank
// is not where the selection tail's ~0.08 ms goes (stop 6 -> 7).
// the selection key: |v|, or max(v, 0) with -DSEAM_POS_SEL (kernels/
// selmode.py "ncap": non-positive drives rank as zeros). The accumulators'
// fixed-point scale (mx) stays on |v| either way.
#ifdef SEAM_POS_SEL
#define SEAM_SELF(v) ((v) > 0.0f ? (v) : 0.0f)
#else
#define SEAM_SELF(v) fabsf(v)
#endif
#ifdef AGG_NO_RANK
#define AGG_RANK_ON false
#else
#define AGG_RANK_ON true
#endif
#define AGG_TAIL(W, HASZ, LIVE, IDEXPR, MIDX, MBM, MPRE, MNW)               \
  {                                                                         \
    const bool notrim = (W) <= KO;                                          \
    int nzl = 0;                                                            \
    unsigned lmx = 0u;                                                      \
    for (int i = t; i < (W); i += AT) {                                     \
      unsigned rk = 0u;                                                     \
      const bool live = (LIVE);                                             \
      if (live) {                                                           \
        const float v = acc_get<FIXED>(s_hi[i], s_lo[i], fx);               \
        s_hi[i] = int(__float_as_uint(v));                                  \
        rk = __float_as_uint(SEAM_SELF(v));                                      \
      }                                                                     \
      if (notrim) {                                                         \
        const bool sel = (HASZ) ? live : rk != 0u;                          \
        s_lo[i] = sel ? 1u : 0u;                                            \
        if (sel) {                                                          \
          const int mi = (MIDX);                                            \
          atomicOr(&MBM[mi >> 5], 1u << (mi & 31));                         \
        }                                                                   \
      } else {                                                              \
        s_lo[i] = rk;                                                       \
        nzl += int(rk != 0u) + (((HASZ) && live) ? 1 << 16 : 0);            \
        lmx = max(lmx, rk);                                                 \
      }                                                                     \
    }                                                                       \
    __syncthreads();                                                        \
    AGG_STOP(6)                                                             \
    if (!notrim) {                                                          \
      int tot;                                                              \
      unsigned gmx;                                                         \
      block_sum_max(nzl, lmx, s_wt, s_wt2, tot, gmx);                       \
      const int nnz = tot & 0xffff, nlive = tot >> 16;                      \
      bool marked = false;                                                  \
      if (nnz > KO) {                                                       \
        bool done = false;                                                  \
        if (!(kflags & 64)) {                                               \
          const int base = int(gmx >> 19) - 255;                            \
          if (t < 256) s_hist[t] = 0u;                                      \
          if (t == 0) s_bcast[3] = 0u;                                      \
          __syncthreads();                                                  \
          for (int i = t; i < (W); i += AT) {                               \
            const unsigned rk = s_lo[i];                                    \
            if (rk != 0u) atomicAdd(&s_hist[AGG_DIG(rk)], 1u);              \
          }                                                                 \
          __syncthreads();                                                  \
          hist_cross(s_hist, KO, s_bcast);                                  \
          __syncthreads();                                                  \
          const int tb = int(s_bcast[0]);                                   \
          const int room = KO - int(s_bcast[1]);                            \
          const int nb = int(s_bcast[2]);                                   \
          const bool rankit = !(kflags & 32);                               \
          if (!rankit || nb <= ACAP) {                                      \
            for (int i = t; i < (W); i += AT) {                             \
              const unsigned rk = s_lo[i];                                  \
              const int dg = rk != 0u ? AGG_DIG(rk) : -1;                   \
              if (dg > tb) {                                                \
                s_lo[i] = 1u;                                               \
                const int mi = (MIDX);                                      \
                atomicOr(&MBM[mi >> 5], 1u << (mi & 31));                   \
              } else {                                                      \
                if (dg == tb && rankit) {                                   \
                  const unsigned p = atomicAdd(&s_bcast[3], 1u);            \
                  s_ck[p] = rk;                                             \
                  s_ci[p] = i;                                              \
                }                                                           \
                s_lo[i] = 0u;                                               \
              }                                                             \
            }                                                               \
            __syncthreads();                                                \
            if (AGG_RANK_ON && rankit && t < nb) {                          \
              const unsigned my = s_ck[t];                                  \
              int myid;                                                     \
              { const int i = s_ci[t]; myid = (MIDX); }                     \
              int r = 0;                                                    \
              for (int j = 0; j < nb; j++) {                                \
                const unsigned o = s_ck[j];                                 \
                int oid;                                                    \
                { const int i = s_ci[j]; oid = (MIDX); }                    \
                r += (o > my) || (o == my && oid < myid);                   \
              }                                                             \
              if (r < room) {                                               \
                const int i = s_ci[t];                                      \
                s_lo[i] = 1u;                                               \
                const int mi = (MIDX);                                      \
                atomicOr(&MBM[mi >> 5], 1u << (mi & 31));                   \
              }                                                             \
            }                                                               \
            __syncthreads();                                                \
            done = marked = true;                                           \
          }                                                                 \
        }                                                                   \
        if (!done) {                                                        \
          unsigned thr = 0u, above = 0u;                                    \
          kth_select(s_lo, (W), KO, s_hist, s_bcast, thr, above,            \
                     (kflags & 8) != 0, 4);                                 \
          int tl = 0;                                                       \
          for (int i = t; i < (W); i += AT) tl += s_lo[i] == thr;           \
          int ties;                                                         \
          block_excl_scan(tl, s_wt, s_wt2, ties);                                  \
          const int room = KO - int(above);                                 \
          AGG_TIES(W, rk > thr, rk == thr, ties, room, MIDX, MBM, MPRE,     \
                   MNW)                                                     \
        }                                                                   \
      } else if (HASZ) {                                                    \
        const int room = KO - nnz;                                          \
        AGG_TIES(W, rk != 0u, rk == 0u && (LIVE), nlive - nnz, room, MIDX,  \
                 MBM, MPRE, MNW)                                            \
      } else {                                                              \
        for (int i = t; i < (W); i += AT) s_lo[i] = s_lo[i] != 0u;          \
        __syncthreads();                                                    \
      }                                                                     \
      if (!marked) {                                                        \
        for (int i = t; i < (W); i += AT)                                   \
          if (s_lo[i]) {                                                    \
            const int mi = (MIDX);                                          \
            atomicOr(&MBM[mi >> 5], 1u << (mi & 31));                       \
          }                                                                 \
        __syncthreads();                                                    \
      }                                                                     \
    }                                                                       \
    AGG_STOP(7)                                                             \
    const int nsel = prefix_popc(MBM, MPRE, (MNW), s_wt, s_wt2);                   \
    AGG_STOP(8)                                                             \
    for (int i = t; i < (W); i += AT)                                       \
      if (s_lo[i]) {                                                        \
        const int mi = (MIDX);                                              \
        const int pos = MPRE[mi >> 5]                                       \
            + __popc(MBM[mi >> 5] & ((1u << (mi & 31)) - 1u));              \
        if (pos < KO) {                                                     \
          oi[size_t(n) * KO + pos] = (IDEXPR);                              \
          ov[size_t(n) * KO + pos] = __uint_as_float(unsigned(s_hi[i]));    \
        }                                                                   \
      }                                                                     \
    for (int q = min(nsel, KO) + t; q < KO; q += AT) {                      \
      oi[size_t(n) * KO + q] = n_targets;                                   \
      ov[size_t(n) * KO + q] = 0.0f;                                        \
    }                                                                       \
  }

// THE SMALL-K TAIL (KO <= 256): the same selection as AGG_TAIL without any
// bitmap over ids, so the id range is unlimited (millions of features).
// Selected entries are appended to an unordered list of at most KO (id,
// value) pairs through an atomic counter, and each list entry then finds
// its output position by counting the smaller ids in the list (KO x KO
// compares, 4096 at KO = 64). Ties and zero-sum entries follow the same
// rules as AGG_TAIL; where AGG_TAIL orders them through its bitmap, this
// tail counts smaller ids over the table (tie-heavy rows only: slow, rare,
// exact). s_bcast[3] counts the crossing bin's keys, s_bcast[4] the list.
#define AGG_TAIL_SMALL(W, HASZ, LIVE, IDEXPR)                               \
  {                                                                         \
    const bool notrim = (W) <= KO;                                          \
    if (t == 0) { s_bcast[3] = 0u; s_bcast[4] = 0u; }                       \
    __syncthreads();                                                        \
    int nzl = 0;                                                            \
    unsigned lmx = 0u;                                                      \
    for (int i = t; i < (W); i += AT) {                                     \
      unsigned rk = 0u;                                                     \
      const bool live = (LIVE);                                             \
      if (live) {                                                           \
        const float v = acc_get<FIXED>(s_hi[i], s_lo[i], fx);               \
        s_hi[i] = int(__float_as_uint(v));                                  \
        rk = __float_as_uint(SEAM_SELF(v));                                      \
      }                                                                     \
      if (notrim) {                                                         \
        if ((HASZ) ? live : rk != 0u) { const unsigned p_ = atomicAdd(&s_bcast[4], 1u);                  \
                if (p_ < unsigned(KO)) {                                    \
                  s_oid[p_] = (IDEXPR);                                     \
                  s_oval[p_] = unsigned(s_hi[i]);                           \
                } }                                \
      } else {                                                              \
        s_lo[i] = rk;                                                       \
        nzl += int(rk != 0u) + (((HASZ) && live) ? 1 << 16 : 0);            \
        lmx = max(lmx, rk);                                                 \
      }                                                                     \
    }                                                                       \
    __syncthreads();                                                        \
    AGG_STOP(6)                                                             \
    if (!notrim) {                                                          \
      int tot;                                                              \
      unsigned gmx;                                                         \
      block_sum_max(nzl, lmx, s_wt, s_wt2, tot, gmx);                       \
      const int nnz = tot & 0xffff, nlive = tot >> 16;                      \
      if (nnz > KO) {                                                       \
        bool done = false;                                                  \
        if (!(kflags & 64)) {                                               \
          const int base = int(gmx >> 19) - 255;                            \
          if (t < 256) s_hist[t] = 0u;                                      \
          __syncthreads();                                                  \
          for (int i = t; i < (W); i += AT) {                               \
            const unsigned rk = s_lo[i];                                    \
            if (rk != 0u) atomicAdd(&s_hist[AGG_DIG(rk)], 1u);              \
          }                                                                 \
          __syncthreads();                                                  \
          hist_cross(s_hist, KO, s_bcast);                                  \
          __syncthreads();                                                  \
          const int tb = int(s_bcast[0]);                                   \
          const int room = KO - int(s_bcast[1]);                            \
          const int nb = int(s_bcast[2]);                                   \
          const bool rankit = !(kflags & 32);                               \
          if (!rankit || nb <= ACAP) {                                      \
            for (int i = t; i < (W); i += AT) {                             \
              const unsigned rk = s_lo[i];                                  \
              const int dg = rk != 0u ? AGG_DIG(rk) : -1;                   \
              if (dg > tb) {                                                \
                { const unsigned p_ = atomicAdd(&s_bcast[4], 1u);                  \
                if (p_ < unsigned(KO)) {                                    \
                  s_oid[p_] = (IDEXPR);                                     \
                  s_oval[p_] = unsigned(s_hi[i]);                           \
                } }                                                      \
              } else if (dg == tb && rankit) {                              \
                const unsigned p = atomicAdd(&s_bcast[3], 1u);              \
                s_ck[p] = rk;                                               \
                s_ci[p] = i;                                                \
              }                                                             \
            }                                                               \
            __syncthreads();                                                \
            if (AGG_RANK_ON && rankit && t < nb) {                          \
              const unsigned my = s_ck[t];                                  \
              const int i = s_ci[t];                                        \
              const int myid = (IDEXPR);                                    \
              int r = 0;                                                    \
              for (int j = 0; j < nb; j++) {                                \
                const unsigned o = s_ck[j];                                 \
                int oid;                                                    \
                { const int i = s_ci[j]; oid = (IDEXPR); }                  \
                r += (o > my) || (o == my && oid < myid);                   \
              }                                                             \
              if (r < room) { const unsigned p_ = atomicAdd(&s_bcast[4], 1u);                  \
                if (p_ < unsigned(KO)) {                                    \
                  s_oid[p_] = (IDEXPR);                                     \
                  s_oval[p_] = unsigned(s_hi[i]);                           \
                } }                                          \
            }                                                               \
            __syncthreads();                                                \
            done = true;                                                    \
          }                                                                 \
        }                                                                   \
        if (!done) {                                                        \
          unsigned thr = 0u, above = 0u;                                    \
          kth_select(s_lo, (W), KO, s_hist, s_bcast, thr, above,            \
                     (kflags & 8) != 0, 4);                                 \
          int tl = 0;                                                       \
          for (int i = t; i < (W); i += AT) tl += s_lo[i] == thr;           \
          int ties;                                                         \
          block_excl_scan(tl, s_wt, s_wt2, ties);                           \
          const int room = KO - int(above);                                 \
          for (int i = t; i < (W); i += AT) {                               \
            const unsigned rk = s_lo[i];                                    \
            bool sel = rk > thr;                                            \
            if (rk == thr) {                                                \
              sel = true;                                                   \
              if (ties > room) {                                            \
                const int myid = (IDEXPR);                                  \
                int r = 0;                                                  \
                for (int j = 0; j < (W); j++)                               \
                  if (s_lo[j] == thr) {                                     \
                    int oid;                                                \
                    { const int i = j; oid = (IDEXPR); }                    \
                    r += oid < myid;                                        \
                  }                                                         \
                sel = r < room;                                             \
              }                                                             \
            }                                                               \
            if (sel) { const unsigned p_ = atomicAdd(&s_bcast[4], 1u);                  \
                if (p_ < unsigned(KO)) {                                    \
                  s_oid[p_] = (IDEXPR);                                     \
                  s_oval[p_] = unsigned(s_hi[i]);                           \
                } }                                                 \
          }                                                                 \
          __syncthreads();                                                  \
        }                                                                   \
      } else {                                                              \
        const int room = KO - nnz;                                          \
        const int zt = (HASZ) ? nlive - nnz : 0;                            \
        for (int i = t; i < (W); i += AT) {                                 \
          bool sel = s_lo[i] != 0u;                                         \
          if (!sel && (HASZ) && (LIVE)) {                                   \
            sel = true;                                                     \
            if (zt > room) {                                                \
              const int myid = (IDEXPR);                                    \
              int r = 0;                                                    \
              for (int j = 0; j < (W); j++)                                 \
                if (s_lo[j] == 0u) {                                        \
                  bool lv;                                                  \
                  int oid;                                                  \
                  { const int i = j; lv = (LIVE); oid = (IDEXPR); }         \
                  r += lv && oid < myid;                                    \
                }                                                           \
              sel = r < room;                                               \
            }                                                               \
          }                                                                 \
          if (sel) { const unsigned p_ = atomicAdd(&s_bcast[4], 1u);                  \
                if (p_ < unsigned(KO)) {                                    \
                  s_oid[p_] = (IDEXPR);                                     \
                  s_oval[p_] = unsigned(s_hi[i]);                           \
                } }                                                   \
        }                                                                   \
        __syncthreads();                                                    \
      }                                                                     \
    }                                                                       \
    AGG_STOP(7)                                                             \
    const int nsel = min(int(s_bcast[4]), KO);                              \
    if (t < nsel) {                                                         \
      const int myid = s_oid[t];                                            \
      int pos = 0;                                                          \
      for (int j = 0; j < nsel; j++) pos += s_oid[j] < myid;                \
      oi[size_t(n) * KO + pos] = myid;                                      \
      ov[size_t(n) * KO + pos] = __uint_as_float(s_oval[t]);                \
    }                                                                       \
    for (int q = nsel + t; q < KO; q += AT) {                               \
      oi[size_t(n) * KO + q] = n_targets;                                   \
      ov[size_t(n) * KO + q] = 0.0f;                                        \
    }                                                                       \
  }

// profiling: return after stage k (timing builds only)
#define AGG_STOP(k) if (stop == (k)) return;

#define AGG_ARGS                                                            \
    const int* __restrict__ rid, const float* __restrict__ sval,            \
    const float* __restrict__ gain, const int* __restrict__ adj,            \
    const float* __restrict__ gw, int* __restrict__ oi,                     \
    float* __restrict__ ov, int S, int D, int dshift, int U, int items,     \
    int KO, int n_targets, int NW, int idx_bits, float eps, int stop,       \
    int kflags

#define AGG_CARVE(TYPE, NAME, COUNT)                                        \
  TYPE* NAME = reinterpret_cast<TYPE*>(smem + off);                         \
  off = al16(off + size_t(COUNT) * sizeof(TYPE));

#define AGG_COMMON_SMEM()                                                   \
  extern __shared__ char smem[];                                            \
  size_t off = 0;                                                           \
  AGG_CARVE(int, s_rid, S)                                                  \
  AGG_CARVE(float, s_x, S)                                                  \
  AGG_CARVE(float, s_red, ASCR)   /* rms tree; then the select's scratch */ \
  unsigned* s_hist = reinterpret_cast<unsigned*>(s_red);                    \
  unsigned* s_ck = s_hist + 256;                                            \
  int* s_ci = reinterpret_cast<int*>(s_ck + ACAP);                          \
  AGG_CARVE(int, s_wt, AW + 1)                                              \
  AGG_CARVE(int, s_wt2, AW + 1)                                             \
  AGG_CARVE(unsigned, s_bcast, 8)                                           \
  AGG_CARVE(unsigned, s_bm, NW)                                             \
  AGG_CARVE(int, s_pre, NW)

inline size_t agg_common_bytes(int S, int NW) {
  return al16(size_t(S) * 4) * 2 + al16(ASCR * 4) + al16((AW + 1) * 4) * 2
         + al16(32) + al16(size_t(NW) * 4) * 2;
}

// ---------------------------------------------------------------- race ----
template <int ITEMS, bool PACKID, bool SMALL>
__global__ __launch_bounds__(AT, AGG_MINB_RACE) void agg_race_kernel(
    AGG_ARGS, const int* __restrict__ salt, int R, int Br, int id_bits,
    unsigned seed) {
  AGG_COMMON_SMEM()
  const int B = R * Br;
  AGG_CARVE(unsigned, s_win, B)
  AGG_CARVE(int, s_wid, PACKID ? 0 : B)
  AGG_CARVE(int, s_hi, B)
  AGG_CARVE(unsigned, s_lo, B)
  AGG_CARVE(int, s_oid, SMALL ? KO : 0)
  AGG_CARVE(unsigned, s_oval, SMALL ? KO : 0)
  constexpr bool FIXED = true;
  AGG_STAGE()
  for (int i = t; i < B; i += AT) {
    s_win[i] = 0u; s_hi[i] = 0; s_lo[i] = 0u;
    if (!PACKID) s_wid[i] = -1;
  }
  for (int i = t; i < NW; i += AT) s_bm[i] = 0u;
  int kr[ITEMS > 0 ? ITEMS : 1];
  float vr[ITEMS > 0 ? ITEMS : 1];
  if (ITEMS > 0) {
#pragma unroll
    for (int j = 0; j < ITEMS; j++) {
      const int slot = j * AT + t;
      kr[j] = 0; vr[j] = 0.0f;
      if (slot < U) AGG_GATHER(slot, kr[j], vr[j])
    }
  }
  // the token's salt: the caller's [N] tensor, or (salt == nullptr) a hash
  // of the caller's seed and the token index (agg_token_salt; no tensor to
  // build on the host)
  const unsigned tsalt = salt != nullptr ? unsigned(salt[n])
                                         : agg_token_salt(seed, n);
  const unsigned salt0 = round_salt(tsalt, 0);
  const unsigned salt1 = round_salt(tsalt, 1);
  const unsigned bmask = unsigned(Br - 1);
  // the word a candidate offers: key above, then its index (or its id)
  const int lowb = PACKID ? id_bits : idx_bits;
  const unsigned lmask = (1u << lowb) - 1u;
#define RACE_PACK(id, w, slot)                                              \
  ((((__float_as_uint(fabsf(w)) >> (lowb - 1)) + 1u) << lowb)               \
   | (PACKID ? unsigned(id) : unsigned(slot)))
#define RACE_B0(id) (amix(unsigned(id) ^ salt0) & bmask)
#define RACE_B1(id) (unsigned(Br) + (amix(unsigned(id) ^ salt1) & bmask))
#define RACE_WON(b, id) \
  (PACKID ? (s_win[b] & lmask) == unsigned(id) && s_win[b] != 0u \
          : s_wid[b] == (id))
  __syncthreads();
  AGG_STOP(1)
  AGG_FOR(if (w != 0.0f)
            atomicMax(&s_win[RACE_B0(id)], RACE_PACK(id, w, slot));)
  __syncthreads();
  AGG_STOP(2)
  unsigned mx = 0u;
  for (int i = t; i < Br; i += AT) mx = max(mx, s_win[i]);
  mx = block_max(mx, s_wt, s_wt2);
  const Fix fx = fix_params((mx >> lowb) << (lowb - 1), idx_bits);
  if (!PACKID) {
    // pass 1b: the winning candidate names its target (single writer)
    AGG_FOR(
      const unsigned b = RACE_B0(id);
      if (w != 0.0f && (s_win[b] & lmask) == unsigned(slot)) s_wid[b] = id;
    )
    __syncthreads();
  }
  AGG_STOP(3)
  // pass 2: winners add; losers offer to round 2
  AGG_FOR(
    const unsigned b = RACE_B0(id);
    if (w == 0.0f) {
    } else if (RACE_WON(b, id)) {
      acc_add<FIXED>(&s_hi[b], &s_lo[b], w, fx);
    } else if (R > 1) {
      atomicMax(&s_win[RACE_B1(id)], RACE_PACK(id, w, slot));
    }
  )
  __syncthreads();
  AGG_STOP(4)
  if (R > 1) {
    if (!PACKID) {
      AGG_FOR(
        if (w != 0.0f && !RACE_WON(RACE_B0(id), id)) {
          const unsigned b = RACE_B1(id);
          if ((s_win[b] & lmask) == unsigned(slot)) s_wid[b] = id;
        }
      )
      __syncthreads();
    }
    AGG_FOR(
      if (w != 0.0f && !RACE_WON(RACE_B0(id), id)) {
        const unsigned b = RACE_B1(id);
        if (RACE_WON(b, id)) acc_add<FIXED>(&s_hi[b], &s_lo[b], w, fx);
      }
    )
    __syncthreads();
  }
#define RACE_ID(i) (PACKID ? int(s_win[i] & lmask) : s_wid[i])
  AGG_STOP(5)
  if (SMALL) {
    AGG_TAIL_SMALL(B, false, PACKID ? s_win[i] != 0u : s_wid[i] >= 0,
                   RACE_ID(i))
  } else {
    AGG_TAIL(B, false, PACKID ? s_win[i] != 0u : s_wid[i] >= 0, RACE_ID(i),
             RACE_ID(i), s_bm, s_pre, NW)
  }
}

// ---------------------------------------------------------------- hash ----
template <int ITEMS, bool SMALL>
__global__ __launch_bounds__(AT, AGG_MINB_HASH) void agg_hash_kernel(
    AGG_ARGS, int HS) {
  AGG_COMMON_SMEM()
  AGG_CARVE(int, s_key, HS)
  AGG_CARVE(int, s_hi, HS)
  AGG_CARVE(unsigned, s_lo, HS)
  AGG_CARVE(int, s_oid, SMALL ? KO : 0)
  AGG_CARVE(unsigned, s_oval, SMALL ? KO : 0)
  constexpr bool FIXED = true;
  AGG_STAGE()
  for (int i = t; i < HS; i += AT) { s_key[i] = -1; s_hi[i] = 0; s_lo[i] = 0u; }
  for (int i = t; i < NW; i += AT) s_bm[i] = 0u;
  int kr[ITEMS];
  float vr[ITEMS];
  unsigned mx = 0u;
#pragma unroll
  for (int j = 0; j < ITEMS; j++) {
    const int slot = j * AT + t;
    kr[j] = 0; vr[j] = 0.0f;
    if (slot < U) AGG_GATHER(slot, kr[j], vr[j])
    mx = max(mx, __float_as_uint(fabsf(vr[j])));
  }
  __syncthreads();
  mx = block_max(mx, s_wt, s_wt2);
  const Fix fx = fix_params(mx, idx_bits);
  AGG_STOP(1)
  AGG_FOR(
    unsigned h = unsigned((static_cast<unsigned long long>(
        amix(unsigned(id))) * unsigned(HS)) >> 32);
    for (;;) {
      const int k = s_key[h];
      if (k == id) break;
      if (k == -1) {
        const int old = atomicCAS(&s_key[h], -1, id);
        if (old == -1 || old == id) break;
      }
      h = h + 1u == unsigned(HS) ? 0u : h + 1u;
    }
    if (w != 0.0f) acc_add<FIXED>(&s_hi[h], &s_lo[h], w, fx);
  )
  __syncthreads();
  AGG_STOP(4)
  if (SMALL) {
    AGG_TAIL_SMALL(HS, true, s_key[i] >= 0, s_key[i])
  } else {
    AGG_TAIL(HS, true, s_key[i] >= 0, s_key[i], s_key[i], s_bm, s_pre, NW)
  }
}

// -------------------------------------------------------------- bitmap ----
// NEGATIVE: dropping the per-rank id array (8 instead of 10
// bytes per distinct target, no id store per candidate) and recovering the
// ids of the emitted entries from the bitmap (binary search of the prefix
// array for the rank's word, then its r-th set bit: ~85 instructions) made
// the kernel SLOWER: 0.685 -> 0.815 ms at U = 4096, 2.24 -> 2.47 at U =
// 16,384 even with one more CTA per SM. The emit loop runs over the Dn
// table entries, half of them selected, so every warp pays the lookup in
// every iteration: ~4 x 85 instructions per thread against 8 stores.
// CAP = dense table entries (one per distinct target of the token; 10
// bytes each, 12 past 65,536 ids). min(U, n_targets) can never overflow. A smaller CAP keeps more
// CTAs per SM at a large fan-out (the tables are what limits them): a token
// with more distinct targets is flagged (oi[n, 0] = -2) and redone by a
// second launch of the FB instantiation with full-size tables, whose CTAs
// return at once for every unflagged token. ITEMS = 0 streams: candidates
// are re-gathered in both passes (any fan-out), and the scale of the sums
// comes from pass 1.
template <int ITEMS, bool FB>
__global__ __launch_bounds__(AT, AGG_MINB_BITMAP) void agg_bitmap_kernel(
    AGG_ARGS, int CAP, int* __restrict__ dn_out, int* __restrict__ dn_max) {
  if (FB && oi[size_t(blockIdx.x) * KO] != -2) return;
  constexpr bool FIXED = true;
  AGG_COMMON_SMEM()
  const int NS = (CAP + 31) / 32;
  AGG_CARVE(int, s_hi, CAP)
  AGG_CARVE(unsigned, s_lo, CAP)
  AGG_CARVE(unsigned, s_sel, NS)
  AGG_CARVE(int, s_spre, NS)
  // the id of each rank (2 bytes when ids fit)
  const bool id16 = n_targets <= 65536;
  AGG_CARVE(unsigned short, s_id16, id16 ? CAP : 0)
  AGG_CARVE(int, s_id32, id16 ? 0 : CAP)
  AGG_STAGE()
  for (int i = t; i < NW; i += AT) s_bm[i] = 0u;
  for (int i = t; i < NS; i += AT) s_sel[i] = 0u;
  int kr[ITEMS > 0 ? ITEMS : 1];
  float vr[ITEMS > 0 ? ITEMS : 1];
  unsigned mx = 0u;
  if (ITEMS > 0) {
#pragma unroll
    for (int j = 0; j < ITEMS; j++) {
      const int slot = j * AT + t;
      kr[j] = 0; vr[j] = 0.0f;
      if (slot < U) AGG_GATHER(slot, kr[j], vr[j])
      mx = max(mx, __float_as_uint(fabsf(vr[j])));
    }
  }
  __syncthreads();
  if (ITEMS > 0) mx = block_max(mx, s_wt, s_wt2);
  AGG_STOP(1)
  // pass 1: mark present ids (read first: hubs repeat)
  AGG_FOR(
    const unsigned bit = 1u << (id & 31);
    if (!(s_bm[id >> 5] & bit)) atomicOr(&s_bm[id >> 5], bit);
    if (ITEMS == 0) mx = max(mx, __float_as_uint(fabsf(w)));
  )
  __syncthreads();
  if (ITEMS == 0) mx = block_max(mx, s_wt, s_wt2);
  const Fix fx = fix_params(mx, idx_bits);
  AGG_STOP(2)
  const int Dn = prefix_popc(s_bm, s_pre, NW, s_wt, s_wt2);   // distinct ids
  if (!FB && t == 0) {
    dn_out[n] = Dn;
    if (dn_max != nullptr && Dn > *dn_max) atomicMax(dn_max, Dn);
  }
  if (Dn > CAP) {
    for (int q = t; q < KO; q += AT) {
      oi[size_t(n) * KO + q] = q == 0 ? -2 : n_targets;
      ov[size_t(n) * KO + q] = 0.0f;
    }
    return;
  }
  for (int i = t; i < Dn; i += AT) { s_hi[i] = 0; s_lo[i] = 0u; }
  __syncthreads();
  AGG_STOP(3)
  // pass 2: add at the id's rank
  AGG_FOR(
    const unsigned bit = 1u << (id & 31);
    const int p = s_pre[id >> 5] + __popc(s_bm[id >> 5] & (bit - 1u));
    if (w != 0.0f) acc_add<FIXED>(&s_hi[p], &s_lo[p], w, fx);
    if (id16) s_id16[p] = static_cast<unsigned short>(id);
    else s_id32[p] = id;
  )
  __syncthreads();
  AGG_STOP(4)
  // ranks are in id order: mark and count over ranks (s_sel), ids from
  // the per-rank id array
  AGG_TAIL(Dn, true, true, (id16 ? int(s_id16[i]) : s_id32[i]), i, s_sel,
           s_spre, NS)
}

// ------------------------------------------------------------- dense ----
// agg_dense (wide drive fan-out): agg_bitmap's result, BIT FOR BIT, for a
// small target range
// (n_targets <= AGG_DENSE_MAX). The table is indexed by the target id
// itself -- one 64-bit fixed-point accumulator per id -- so there is no
// rank (prefix popcount + popc per candidate), no per-rank id array, and
// one 64-bit shared atomic per candidate instead of agg_bitmap's two
// 32-bit ones. Same integer sums (fix_add's split hi / lo words add up to
// exactly the 64-bit sum of the same terms, and neither overflows), same
// scale (the token's largest |w|), same tail over the ids in ascending
// order, so the same rows. At the push recipe's 4,096 neurons and a wide
// drive (D = 128: U = 16,384 candidates, ~98% of the ids hit) the table
// is no larger than agg_bitmap's distinct-target table.
// Candidates are read as 16-byte vectors (4 edges of one source row) when
// D % 4 == 0: pass 1 reads only the weights (the scale), pass 2 ids and
// weights; agg_bitmap's streaming form reads both twice.
#ifndef AGG_DENSE_MAX
#define AGG_DENSE_MAX 8192
#endif

__global__ __launch_bounds__(AT, AGG_MINB_BITMAP) void agg_dense_kernel(
    AGG_ARGS) {
  constexpr bool FIXED = false;       // the tail reads float bits (below)
  AGG_COMMON_SMEM()                   // s_bm = the presence bitmap
  const int NT = n_targets;
  const int NS = NW;
  // 8 bytes per id: the accumulators, later the tail's s_hi / s_lo
  AGG_CARVE(unsigned long long, s_acc, NT)
  AGG_CARVE(unsigned, s_sel, NS)
  AGG_CARVE(int, s_spre, NS)
  AGG_STAGE()
  for (int i = t; i < NT; i += AT) s_acc[i] = 0ull;
  for (int i = t; i < NW; i += AT) { s_bm[i] = 0u; s_sel[i] = 0u; }
  const bool vec = (D & 3) == 0;
  const int D4 = D >> 2, U4 = U >> 2;
  // pass 1: the token's largest |w| (the fixed-point scale)
  unsigned mx = 0u;
  if (vec) {
    for (int v = t; v < U4; v += AT) {
      const int sp = v / D4, j = (v - sp * D4) << 2;
      const long long rr = s_rid[sp];
      const float4 g = *reinterpret_cast<const float4*>(gw + rr * D + j);
      const float x = s_x[sp];
      mx = max(mx, __float_as_uint(fabsf(g.x * x)));
      mx = max(mx, __float_as_uint(fabsf(g.y * x)));
      mx = max(mx, __float_as_uint(fabsf(g.z * x)));
      mx = max(mx, __float_as_uint(fabsf(g.w * x)));
    }
  } else {
    for (int slot = t; slot < U; slot += AT) {
      int id; float w;
      AGG_GATHER(slot, id, w)
      mx = max(mx, __float_as_uint(fabsf(w)));
    }
  }
  mx = block_max(mx, s_wt, s_wt2);
  const Fix fx = fix_params(mx, idx_bits);
  const double sc = exp2i(fx.sh);
  // pass 2: presence + the sums
#define DENSE_ADD(id_, w_)                                                  \
  {                                                                         \
    const int id = (id_);                                                   \
    const float w = (w_);                                                   \
    const unsigned bit = 1u << (id & 31);                                   \
    if (!(s_bm[id >> 5] & bit)) atomicOr(&s_bm[id >> 5], bit);              \
    if (w != 0.0f)                                                          \
      atomicAdd(&s_acc[id], static_cast<unsigned long long>(                \
                               llrint(double(w) * sc)));                    \
  }
  if (vec) {
    for (int v = t; v < U4; v += AT) {
      const int sp = v / D4, j = (v - sp * D4) << 2;
      const long long rr = s_rid[sp];
      const int4 a = *reinterpret_cast<const int4*>(adj + rr * D + j);
      const float4 g = *reinterpret_cast<const float4*>(gw + rr * D + j);
      const float x = s_x[sp];
      DENSE_ADD(a.x, g.x * x)
      DENSE_ADD(a.y, g.y * x)
      DENSE_ADD(a.z, g.z * x)
      DENSE_ADD(a.w, g.w * x)
    }
  } else {
    for (int slot = t; slot < U; slot += AT) {
      int id; float w;
      AGG_GATHER(slot, id, w)
      DENSE_ADD(id, w)
    }
  }
#undef DENSE_ADD
  __syncthreads();
  // the sums as fp32 bits (fix_get's arithmetic on the same integer), in
  // the tail's layout: s_hi[i] = value bits, s_lo[i] its scratch. Read
  // every entry this thread owns before anyone overwrites the table.
  int* s_hi = reinterpret_cast<int*>(s_acc);
  unsigned* s_lo = reinterpret_cast<unsigned*>(s_acc) + NT;
  {
    constexpr int PER = (AGG_DENSE_MAX + AT - 1) / AT;
    float vals[PER];
#pragma unroll
    for (int q = 0; q < PER; q++) {
      const int i = t + q * AT;
      vals[q] = i < NT ? float(double(static_cast<long long>(s_acc[i]))
                               * exp2i(-fx.sh)) : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int q = 0; q < PER; q++) {
      const int i = t + q * AT;
      if (i < NT) s_hi[i] = int(__float_as_uint(vals[q]));
    }
  }
  __syncthreads();
  AGG_TAIL(NT, true, ((s_bm[i >> 5] >> (i & 31)) & 1u), i, i, s_sel,
           s_spre, NS)
}

// --------------------------------------------------------- hashed rank ----
// agg_hrank: the bitmap kernel for ids of ANY width (EXACT). The bitmap is
// over M = 2^mb hashed ids, bit(id) = (id * 0x9E3779B1) >> (32 - mb), and
// the rank of an id's bit is its slot in a dense table, as in agg_bitmap:
// no probing, and the tail runs over the Dn ranks instead of a sparse
// table. Two ids can share a bit (n^2 / 2M pairs for n distinct ids: ~1.5%
// of a token's ids at M = 16 U, n = U / 2). The first id to reach a slot
// claims it (atomicCAS on the slot's id word); an id that finds its slot
// claimed by another goes to the OVERFLOW region [Dn, U) of the same table:
// open addressing from a second hash that starts inside the first OVW
// slots. The table has U slots and a token at most U distinct ids, of
// which Dn have a rank slot, so the overflow region always has room: no
// input can break it, a hostile one only makes it probe. The tail covers
// [0, Dn + OVW) (all of [0, U) if a probe left the window).
template <int ITEMS, bool SMALL>
__global__ __launch_bounds__(AT, AGG_MINB_HASH) void agg_hrank_kernel(
    AGG_ARGS, int mb, int OVW) {
  constexpr bool FIXED = true;
  AGG_COMMON_SMEM()
  const int MW = (1 << mb) >> 5;
  AGG_CARVE(unsigned, s_hb, MW)
  AGG_CARVE(int, s_hp, MW)
  AGG_CARVE(int, s_key, U)
  AGG_CARVE(int, s_hi, U)
  AGG_CARVE(unsigned, s_lo, U)
  AGG_CARVE(int, s_oid, SMALL ? KO : 0)
  AGG_CARVE(unsigned, s_oval, SMALL ? KO : 0)
  AGG_STAGE()
  for (int i = t; i < MW; i += AT) s_hb[i] = 0u;
  for (int i = t; i < U; i += AT) { s_key[i] = -1; s_hi[i] = 0; s_lo[i] = 0u; }
  for (int i = t; i < NW; i += AT) s_bm[i] = 0u;
  if (t == 0) s_bcast[5] = 0u;
  int kr[ITEMS > 0 ? ITEMS : 1];
  float vr[ITEMS > 0 ? ITEMS : 1];
  unsigned mx = 0u;
  if (ITEMS > 0) {
#pragma unroll
    for (int j = 0; j < ITEMS; j++) {
      const int slot = j * AT + t;
      kr[j] = 0; vr[j] = 0.0f;
      if (slot < U) AGG_GATHER(slot, kr[j], vr[j])
      mx = max(mx, __float_as_uint(fabsf(vr[j])));
    }
  }
  __syncthreads();
  if (ITEMS > 0) mx = block_max(mx, s_wt, s_wt2);
  AGG_STOP(1)
  const int hsh = 32 - mb;
#define HRANK_BIT(id) ((unsigned(id) * 0x9E3779B1u) >> hsh)
  AGG_FOR(
    const unsigned hb = HRANK_BIT(id);
    const unsigned bit = 1u << (hb & 31);
    if (!(s_hb[hb >> 5] & bit)) atomicOr(&s_hb[hb >> 5], bit);
    if (ITEMS == 0) mx = max(mx, __float_as_uint(fabsf(w)));
  )
  __syncthreads();
  if (ITEMS == 0) mx = block_max(mx, s_wt, s_wt2);
  const Fix fx = fix_params(mx, idx_bits);
  AGG_STOP(2)
  const int Dn = prefix_popc(s_hb, s_hp, MW, s_wt, s_wt2);
  const int ovn = U - Dn;                 // overflow slots
  const unsigned ovw = unsigned(min(ovn, OVW));
  AGG_STOP(3)
  AGG_FOR(
    const unsigned hb = HRANK_BIT(id);
    const unsigned bit = 1u << (hb & 31);
    int p = s_hp[hb >> 5] + __popc(s_hb[hb >> 5] & (bit - 1u));
    int k = s_key[p];
    if (k == -1) k = atomicCAS(&s_key[p], -1, id);
    if (k != -1 && k != id) {
      unsigned q = unsigned((static_cast<unsigned long long>(
          amix(unsigned(id))) * ovw) >> 32);
      for (;;) {
        p = Dn + int(q);
        k = s_key[p];
        if (k == id) break;
        if (k == -1) {
          k = atomicCAS(&s_key[p], -1, id);
          if (k == -1 || k == id) break;
        }
        q = q + 1u == unsigned(ovn) ? 0u : q + 1u;
      }
      if (q >= ovw) s_bcast[5] = 1u;
    }
    if (w != 0.0f) acc_add<FIXED>(&s_hi[p], &s_lo[p], w, fx);
  )
  __syncthreads();
  AGG_STOP(4)
  const int Wt = s_bcast[5] ? U : Dn + int(ovw);
  if (SMALL) {
    AGG_TAIL_SMALL(Wt, true, s_key[i] >= 0, s_key[i])
  } else {
    AGG_TAIL(Wt, true, s_key[i] >= 0, s_key[i], s_key[i], s_bm, s_pre, NW)
  }
}

// ---- the floor: stage + gather into registers, nothing else ---------------
template <int ITEMS>
__global__ __launch_bounds__(AT) void agg_null_kernel(AGG_ARGS) {
  AGG_COMMON_SMEM()
  AGG_STAGE()
  unsigned acc = 0u;
#pragma unroll
  for (int j = 0; j < ITEMS; j++) {
    const int slot = j * AT + t;
    int id = 0;
    float w = 0.0f;
    if (slot < U) AGG_GATHER(slot, id, w)
    acc ^= unsigned(id) ^ __float_as_uint(w);
  }
  for (int q = t; q < KO; q += AT) {
    oi[size_t(n) * KO + q] = int(acc & 0x7fffu);
    ov[size_t(n) * KO + q] = 0.0f;
  }
}

// ---------------------------------------------------------------- host ----
struct Shape {
  int N, S, D, dshift, U, items, KO, NW, idx_bits;
  bool small;
};

// small: the tail without an id bitmap (KO <= 256). Forced when the ids
// do not fit a bitmap (n_targets > 2^17); flag 256 picks the bitmap tail
// where both work.
Shape agg_shape(const at::Tensor& rid, const at::Tensor& sval,
                const at::Tensor& gain, const at::Tensor& adj,
                const at::Tensor& gw, int64_t k_out, int64_t n_targets,
                int64_t flags, bool can_small) {
  TORCH_CHECK(rid.is_cuda() && rid.dtype() == at::kInt && rid.dim() == 2);
  TORCH_CHECK(sval.dtype() == at::kFloat && sval.sizes() == rid.sizes());
  TORCH_CHECK(adj.dtype() == at::kInt && adj.dim() == 2);
  TORCH_CHECK(gain.dtype() == at::kFloat && gw.dtype() == at::kFloat,
              "agg_select: fp32 gain / gw");
  for (auto* tt : {&rid, &sval, &gain, &adj, &gw})
    TORCH_CHECK(tt->is_contiguous());
  Shape s;
  s.N = rid.size(0); s.S = rid.size(1); s.D = adj.size(1);
  TORCH_CHECK(s.S <= AT);
  s.dshift = -1;
  for (int b = 0; b < 20; b++) if ((1 << b) == s.D) s.dshift = b;
  s.U = s.S * s.D;
  s.items = (s.U + AT - 1) / AT;
  s.KO = int(k_out);
  const bool fits = n_targets <= (1 << 17);
  s.small = can_small && s.KO <= 256 && (!fits || !(flags & 256));
  TORCH_CHECK(fits || s.small, "agg_select: n_targets > 2^17 needs "
              "k_out <= 256 (race / hash; no id bitmap)");
  TORCH_CHECK(n_targets < (1ll << 31));
  s.NW = s.small ? 0 : int((n_targets + 31) / 32);
  s.idx_bits = 1;
  while ((1 << s.idx_bits) < s.U) s.idx_bits++;
  TORCH_CHECK(s.idx_bits <= 20, "agg_select: U <= 2^20");
  return s;
}

template <typename K>
void agg_set_smem(K kernel, size_t bytes) {
  static std::mutex mu;
  static std::map<void*, size_t> cur;
  std::lock_guard<std::mutex> g(mu);
  size_t& c = cur[reinterpret_cast<void*>(kernel)];
  if (bytes > c) {
    TORCH_CHECK(bytes <= 227 * 1024, "agg_select: ", bytes,
                " bytes of shared memory per CTA (a kernel's tables must "
                "fit 227 KB: fewer buckets / slots, or agg_bitmap's cap)");
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
    c = bytes;
  }
}

#define AGG_CALL_ARGS                                                       \
  rid.data_ptr<int>(), sval.data_ptr<float>(), gain.data_ptr<float>(),      \
  adj.data_ptr<int>(), gw.data_ptr<float>(), oi.data_ptr<int>(),            \
  ov.data_ptr<float>(), s.S, s.D, s.dshift, s.U, s.items, s.KO,             \
  int(n_targets), s.NW, s.idx_bits, float(eps), int(stop), int(flags)

#define AGG_OUT()                                                           \
  auto oi = at::empty({s.N, s.KO}, rid.options());                          \
  auto ov = at::empty({s.N, s.KO}, sval.options());                         \
  auto stream_ = at::cuda::getCurrentCUDAStream();

// candidates per thread held in registers: the smallest instantiated count
// >= items (the loops stop at U), 0 = none (the race then streams)
inline int agg_items(int items) {
  for (int c : {1, 2, 3, 4, 6, 8, 9, 12, 16, 24, 32, 64})
    if (c >= items && (c <= 32 || AT == 256)) return c;
  return 0;
}

#define AGG_SWITCH(LAUNCH, STREAM_OK)                                       \
  switch (agg_items(s.items)) {                                             \
    case 1: LAUNCH(1) break;                                                \
    case 2: LAUNCH(2) break;                                                \
    case 3: LAUNCH(3) break;                                                \
    case 4: LAUNCH(4) break;                                                \
    case 6: LAUNCH(6) break;                                                \
    case 8: LAUNCH(8) break;                                                \
    case 9: LAUNCH(9) break;                                                \
    case 12: LAUNCH(12) break;                                              \
    case 16: LAUNCH(16) break;                                              \
    case 24: LAUNCH(24) break;                                              \
    case 32: LAUNCH(32) break;                                              \
    case 64: LAUNCH(64) break;                                              \
    default: TORCH_CHECK(STREAM_OK, "agg_select: U / threads = ", s.items,  \
                         " candidates per thread");                         \
  }

// flags: 1 stream, 2 pack the id (needs n_targets <= 2^17), 32 coarse trim,
// 64 radix select, 16 shuffle rms, 256 bitmap tail at k_out <= 256
// salt: [N] int32 per-token salts, or None: the kernel then hashes `seed`
// (one number per call) with the token index.
std::vector<at::Tensor> agg_race(at::Tensor rid, at::Tensor sval,
                                 at::Tensor gain, at::Tensor adj,
                                 at::Tensor gw,
                                 c10::optional<at::Tensor> salt,
                                 int64_t k_out, int64_t n_targets,
                                 double eps, int64_t rounds,
                                 int64_t buckets_per_round, int64_t flags,
                                 int64_t stop, int64_t seed) {
  Shape s = agg_shape(rid, sval, gain, adj, gw, k_out, n_targets, flags,
                      true);
  const int R = int(rounds), Br = int(buckets_per_round);
  TORCH_CHECK(R >= 1 && R <= 2 && Br >= 1 && (Br & (Br - 1)) == 0);
  const int* salt_p = nullptr;
  if (salt.has_value()) {
    TORCH_CHECK(salt->is_cuda() && salt->dtype() == at::kInt &&
                salt->numel() == s.N && salt->is_contiguous());
    salt_p = salt->data_ptr<int>();
  }
  TORCH_CHECK(!(flags & 4), "fp32 sums were slower than the integer sums "
              "and are gone");
  int id_bits = 1;
  while ((1ll << id_bits) < n_targets) id_bits++;
  const bool packid = (flags & 2) && id_bits <= 17;
  // registers past 16 candidates per thread spill (the launch bound caps
  // them): at U = 16,384 the register race ran 2.30 ms, streaming 1.40
  const bool stream = (flags & 1) || agg_items(s.items) == 0 || s.U > 8192;
  AGG_OUT()
  const size_t smem = agg_common_bytes(s.S, s.NW)
                      + (packid ? 3 : 4) * al16(size_t(R) * Br * 4)
                      + (s.small ? 2 * al16(size_t(s.KO) * 4) : 0);
#define RACE_GO(I, P, M)                                                    \
  {                                                                         \
    agg_set_smem(agg_race_kernel<I, P, M>, smem);                           \
    agg_race_kernel<I, P, M><<<s.N, AT, smem, stream_>>>(                   \
        AGG_CALL_ARGS, salt_p, R, Br, id_bits, unsigned(seed));             \
  }
#define RACE_LAUNCH(I)                                                      \
  {                                                                         \
    if (packid && s.small) RACE_GO(I, true, true)                           \
    else if (packid) RACE_GO(I, true, false)                                \
    else if (s.small) RACE_GO(I, false, true)                               \
    else RACE_GO(I, false, false)                                           \
  }
  if (stream) RACE_LAUNCH(0)
  else AGG_SWITCH(RACE_LAUNCH, false)
  C10_CUDA_CHECK(cudaGetLastError());
  return {oi, ov};
}

std::vector<at::Tensor> agg_hash(at::Tensor rid, at::Tensor sval,
                                 at::Tensor gain, at::Tensor adj,
                                 at::Tensor gw, int64_t k_out,
                                 int64_t n_targets, double eps,
                                 int64_t hash_slots, int64_t flags,
                                 int64_t stop) {
  Shape s = agg_shape(rid, sval, gain, adj, gw, k_out, n_targets, flags,
                      true);
  const int HS = int(hash_slots);
  TORCH_CHECK(HS > s.U, "agg_hash: more slots than candidates");
  TORCH_CHECK(!(flags & 4), "fp32 sums are gone (slower)");
  AGG_OUT()
  const size_t smem = agg_common_bytes(s.S, s.NW) + 3 * al16(size_t(HS) * 4)
                      + (s.small ? 2 * al16(size_t(s.KO) * 4) : 0);
#define HASH_GO(I, M)                                                       \
  {                                                                         \
    agg_set_smem(agg_hash_kernel<I, M>, smem);                              \
    agg_hash_kernel<I, M><<<s.N, AT, smem, stream_>>>(AGG_CALL_ARGS, HS);   \
  }
#define HASH_LAUNCH(I)                                                      \
  { if (s.small) HASH_GO(I, true) else HASH_GO(I, false) }
  AGG_SWITCH(HASH_LAUNCH, false)
  C10_CUDA_CHECK(cudaGetLastError());
  return {oi, ov};
}

// flags: 1 stream (default above 8192 candidates). cap: dense table
// entries per token; 0 = min(U, n_targets) (cannot overflow) when that
// fits. With a smaller cap, tokens with more distinct targets are redone
// by a second launch with the largest tables that fit (~21k entries); a
// token past those too keeps oi[n, 0] = -2. Returns (oi, ov, dn): dn [N] =
// each token's distinct targets; dn_max (optional int32 [1], kept by the
// caller across calls) receives their running maximum by atomicMax, so a
// caller can size the cap without an extra launch per call.
std::vector<at::Tensor> agg_bitmap(at::Tensor rid, at::Tensor sval,
                                   at::Tensor gain, at::Tensor adj,
                                   at::Tensor gw, int64_t k_out,
                                   int64_t n_targets, double eps,
                                   int64_t flags, int64_t stop,
                                   int64_t cap,
                                   c10::optional<at::Tensor> dn_max) {
  Shape s = agg_shape(rid, sval, gain, adj, gw, k_out, n_targets, flags,
                      false);
  TORCH_CHECK(!(flags & 4), "fp32 sums are gone (slower)");
  int* dnm = nullptr;
  if (dn_max.has_value()) {
    TORCH_CHECK(dn_max->is_cuda() && dn_max->dtype() == at::kInt &&
                dn_max->numel() >= 1);
    dnm = dn_max->data_ptr<int>();
  }
  AGG_OUT()
  // every token's number of distinct targets (what a cap has to cover)
  auto dn = at::empty({s.N}, rid.options());
  auto bytes = [&](int c) {
    return agg_common_bytes(s.S, s.NW) + 2 * al16(size_t(c) * 4)
           + 2 * al16(size_t((c + 31) / 32) * 4)
           + al16(size_t(c) * (n_targets <= 65536 ? 2 : 4));
  };
  const int full = int(std::min<int64_t>(s.U, n_targets));
  int fit = full;                       // the largest table that fits
  while (bytes(fit) > 227 * 1024) fit -= 256;
  const int CAP = cap > 0 ? int(std::min<int64_t>(cap, fit)) : fit;
  const bool stream = (flags & 1) || agg_items(s.items) == 0 || s.U > 8192;
  const size_t smem = bytes(CAP);
#define BITMAP_LAUNCH(I)                                                    \
  {                                                                         \
    agg_set_smem(agg_bitmap_kernel<I, false>, smem);                        \
    const size_t smk = kpad(agg_bitmap_kernel<I, false>, AT, smem,          \
                            "agg_bitmap");                                  \
    agg_bitmap_kernel<I, false><<<s.N, AT, smk, stream_>>>(                 \
        AGG_CALL_ARGS, CAP, dn.data_ptr<int>(), dnm);                       \
  }
  if (stream) BITMAP_LAUNCH(0)
  else AGG_SWITCH(BITMAP_LAUNCH, false)
  if (CAP < fit && stop == 0) {
    const size_t smem2 = bytes(fit);
    agg_set_smem(agg_bitmap_kernel<0, true>, smem2);
    agg_bitmap_kernel<0, true><<<s.N, AT, smem2, stream_>>>(
        AGG_CALL_ARGS, fit, dn.data_ptr<int>(), dnm);
  }
  C10_CUDA_CHECK(cudaGetLastError());
  return {oi, ov, dn};
}

// agg_bitmap's (oi, ov) for n_targets <= AGG_DENSE_MAX (the kernel above)
std::vector<at::Tensor> agg_dense(at::Tensor rid, at::Tensor sval,
                                  at::Tensor gain, at::Tensor adj,
                                  at::Tensor gw, int64_t k_out,
                                  int64_t n_targets, double eps,
                                  int64_t flags, int64_t stop) {
  Shape s = agg_shape(rid, sval, gain, adj, gw, k_out, n_targets, flags,
                      false);
  TORCH_CHECK(n_targets <= AGG_DENSE_MAX, "agg_dense: n_targets <= ",
              AGG_DENSE_MAX);
  AGG_OUT()
  const size_t smem = agg_common_bytes(s.S, s.NW)
                      + al16(size_t(n_targets) * 8) + 2 * al16(size_t(s.NW) * 4);
  agg_set_smem(agg_dense_kernel, smem);
  const size_t smk = kpad(agg_dense_kernel, AT, smem, "agg_dense");
  agg_dense_kernel<<<s.N, AT, smk, stream_>>>(AGG_CALL_ARGS);
  C10_CUDA_CHECK(cudaGetLastError());
  return {oi, ov};
}

// hash_bits: log2 of the hashed bitmap (0 -> 16 U bits, 8 U when the tail
// also needs its id bitmap); ovw: the overflow window (0 -> U / 16, >= 64).
// flags: 1 stream, 256 the id-bitmap tail at k_out <= 256.
std::vector<at::Tensor> agg_hrank(at::Tensor rid, at::Tensor sval,
                                  at::Tensor gain, at::Tensor adj,
                                  at::Tensor gw, int64_t k_out,
                                  int64_t n_targets, double eps,
                                  int64_t hash_bits, int64_t ovw,
                                  int64_t flags, int64_t stop) {
  Shape s = agg_shape(rid, sval, gain, adj, gw, k_out, n_targets, flags,
                      true);
  const int mb = hash_bits > 0 ? int(hash_bits)
                               : s.idx_bits + (s.small ? 4 : 3);
  TORCH_CHECK(mb >= 5 && mb <= 22);
  const int OVW = ovw > 0 ? int(ovw) : std::max(64, s.U / 16);
  const bool stream = (flags & 1) || agg_items(s.items) == 0 || s.U > 8192;
  AGG_OUT()
  const size_t smem = agg_common_bytes(s.S, s.NW)
                      + 2 * al16((size_t(1) << mb) / 8)
                      + 3 * al16(size_t(s.U) * 4)
                      + (s.small ? 2 * al16(size_t(s.KO) * 4) : 0);
#define HRANK_GO(I, M)                                                      \
  {                                                                         \
    agg_set_smem(agg_hrank_kernel<I, M>, smem);                             \
    agg_hrank_kernel<I, M><<<s.N, AT, smem, stream_>>>(AGG_CALL_ARGS, mb,   \
                                                       OVW);                \
  }
#define HRANK_LAUNCH(I)                                                     \
  { if (s.small) HRANK_GO(I, true) else HRANK_GO(I, false) }
  if (stream) HRANK_LAUNCH(0)
  else AGG_SWITCH(HRANK_LAUNCH, false)
  C10_CUDA_CHECK(cudaGetLastError());
  return {oi, ov};
}

std::vector<at::Tensor> agg_null(at::Tensor rid, at::Tensor sval,
                                 at::Tensor gain, at::Tensor adj,
                                 at::Tensor gw, int64_t k_out,
                                 int64_t n_targets, double eps,
                                 int64_t flags) {
  Shape s = agg_shape(rid, sval, gain, adj, gw, k_out, n_targets, 256,
                      false);
  const int stop = 0;
  AGG_OUT()
  const size_t smem = agg_common_bytes(s.S, s.NW);
#define NULL_LAUNCH(I)                                                      \
  {                                                                         \
    agg_set_smem(agg_null_kernel<I>, smem);                                 \
    agg_null_kernel<I><<<s.N, AT, smem, stream_>>>(AGG_CALL_ARGS);          \
  }
  AGG_SWITCH(NULL_LAUNCH, false)
  C10_CUDA_CHECK(cudaGetLastError());
  return {oi, ov};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("agg_race", &agg_race, "one-seat bucket race (oi, ov)");
  m.def("agg_hash", &agg_hash, "open-addressed exact aggregation (oi, ov)");
  m.def("agg_bitmap", &agg_bitmap, "bitmap + rank exact aggregation (oi, ov)");
  m.def("agg_dense", &agg_dense,
        "agg_bitmap's rows from an id-indexed table (small id range)");
  m.def("agg_hrank", &agg_hrank,
        "hashed bitmap + rank, any id width, exact (oi, ov)");
  m.def("agg_null", &agg_null, "stage + gather only (the floor)");
}

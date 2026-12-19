// Tracked-shadow evidence + shared-draw race for the GatedSparseMLP's edge
// tables (cfg.sm_rewire = "track"): the gate / K/Q rewiring recipe applied
// to a1s (drive) and a2s (read). One CTA per token.
//
// Both tables are FEATURE rows over NEURON targets, and the gradient of a
// would-be edge (row r -> neuron n, weight 0) is a product of a row factor
// and a target factor:
//     a1:  dL/dg1[i, n] = x_hat_i * du_n     rows = the K active inputs
//     a2:  dL/dg2[j, n] = dz_j   * h_n       rows = the K_out selected outputs
// and the target factor is nonzero only on the token's kept neuron list
// (sst_fwd's emit: at most sm_ncap neurons, sorted ascending, sentinel
// id >= n_targets padded; capped-out neurons have u = 0 and zero gradient).
// So per token this kernel sees R rows x T sorted targets, as the gate
// backward does with K rows x K_out survivors, only with T up to 1024.
//
//   evidence  for every (row, tracked slot): look the slot's target up in
//             the token's list: ids below 2^16 through a bitmap of the
//             listed ids + rank (a miss is one load, no probe
//             loop), larger ids through a shared-memory hash id -> list
//             position (open addressing, 4096 slots for <= 1024 ids); on a
//             hit set the row's tracked bit for that position, and for a
//             SHADOW slot ev += rv * tv, ev2 += (rv * tv)^2.
//   race      (rw_race.cuh) one Exp draw per (token, target):
//             q = |tv| / E; each row offers |rv| * q for the best untracked
//             target of each bucket mix32(id ^ salt(window)) % P. Buckets
//             are built by a counting sort; one warp per bucket extracts its
//             ST_TOPL best targets by (q desc, list position asc), and a row
//             takes the first it does not track (an exact scan of the bucket
//             in the ~1e-6 case that all ST_TOPL are tracked).
//             NEGATIVE RESULT: fully ranking each bucket
//             (O(sum_b n_b^2)) cost 0.68 of 1.78 ms/call at N=16384,
//             T=1024, P=32; the top-L extraction replaces it. Batching
//             each thread's global loads ahead of the evidence / row-bucket
//             tests (8 / 4 in flight) measured 1.80 vs 1.55 ms.
//
// Cost on captured training inputs (one layer at step 35 of nh32k-rw:
// N=16384 tokens, R=128, T=1024 valid, C=64, P=32; B200): 63% of live
// slots and ~36% of shadow slots hit the token's list, and rows are
// heavy-tailed (the top 1% of rows carry 62% of the (token, row) pairs;
// hub rows sit in ~every token). 1.27 ms/call (from 1.74), measured by
// running one stage twice: stage + draws ~0.25, evidence ~0.52, top-L
// ~0.28, row x bucket ~0.21.
//   - per-hit binary search over the sorted list: ~0.46 ms; the hash
//     lookup that replaces it costs ~0.2;
//   - top-L rounds as 64-bit max-reduces (10 shuffles each): 0.45 ms; as
//     a 32-bit warp max of q bits then a warp min of the position: 0.28;
//   - one 16-byte read for two buckets' reservoir slots: -0.04 ms;
//   - the fp32 evidence atomics are free at this rate (skipping them:
//     1.73 vs 1.75 ms).
// NEGATIVE RESULTS (these inputs): 4 tracked slots per thread
// via one 16-byte load, 2.20 vs 1.71 ms (each lane then runs 4 divergent
// lookups in sequence); 2 or 4 tracked-id loads issued ahead of their
// lookups, 1.34 vs 1.27; ST_TOPL 2 / 3 / 6: 1.53-1.67 / 1.23-1.26 / 1.39
// (3 is -0.03 at step 35, but leans on the exact scan, which costs a
// whole warp, as tracked hit rates rise later in training); 16-byte
// shared-memory init stores, -0.006 (not kept). Uniform random rows with
// random tracked ids (the first bench: 1.54 ms for the 1.74 kernel) miss
// the hit rate and the skew: benchmark on captured inputs.
//
// LOOKUP SWITCH AND THE EVIDENCE-ONLY KERNEL (lookup = 1 from
// cfg.sm_lookup = bitmap / bitmap-fused, lookup = 0 is the hash above and
// stays the reference). Measured on a capture of this recipe (4 layers,
// step 35, N = 8192 tokens, T = 1024, C = 64, P = 32; a1: R = 128, 62% of
// live and 52% of shadow slots hit; a2: R = 64, 51% / 50%; B200), ms per
// call a1 / a2:
//   with the race      hash 0.682 / 0.489   bitmap + rank 0.627 / 0.457
//   without the race   hash 0.348 / 0.205   sm_ev_kernel  0.216 / 0.158
// The recipe races on 2 of 8 micro-batches (cfg.sm_race_every = 4), so a
// layer's two tables average 0.71 -> 0.55 ms per micro-batch (17.0 -> 13.2
// ms over 24 layers). sm_ev_kernel is the evidence stage alone: no per-row
// bitmap of tracked positions, no race state, 256 threads and ~23 KB of
// shared memory per token. Its parts (a1): staging + bitmap + rank tables
// 0.047, tracked-id loads + lookups 0.127, the two atomics per hit 0.042.
// NEGATIVE RESULTS (same capture, sm_ev_kernel, a1 / a2):
//   - 512 threads 0.233 / 0.152, 128 threads 0.271 / 0.172 (256: 0.216 /
//     0.158);
//   - four tracked slots per thread from one 16-byte load (ST_EV_VEC4):
//     0.578 / 0.418. Without the atomics the loads + lookups do get faster
//     (0.125 vs 0.174), but a lane then issues four rounds of atomics into
//     the same two cache lines of ev and of ev2 and they serialize; one
//     slot per lane puts a warp's 32 atomics of a round on 32 consecutive
//     slots, once;
//   - the live half from the gradient kernels instead (sst_bwd / the read
//     backward walk the same live edges): NOT BUILT. Its upper bound is the
//     kernel run on the shadow half only (ST_EV_C0 = 32): 0.129 / 0.088,
//     i.e. 0.16 ms per layer on 6 of 8 micro-batches = 2.8 ms per
//     micro-batch at 24 layers before the cost of two more atomics per live
//     hit in those kernels; and the in-kernel x_hat of sst_bwd is not the
//     site's x_hat to the bit.
// THE RACE KERNEL'S STAGES (step-23 recipe capture, race
// micro-batch, layer 12, N = 8192, T = 1024, C = 64, P = 32; B200), ms per
// call a1 / a2, from stage-skipping builds (-DST_NO_EVID / ST_NO_TOPL /
// ST_NO_PART3 / ST_NO_DRAW, bench only):
//   as built 0.594 / 0.420; without the Exp draws 0.567 / 0.397; with
//   evidence, top-L and row x bucket offers all off 0.158 / 0.156, and
//   without the draws too 0.131 / 0.129 (staging, the bitmap + rank
//   tables, the bucket counting sort). Evidence 0.236 / 0.111, top-L
//   0.172 / 0.133 (this includes most of the offers' cost: with no lists
//   every offer stops at its first entry), offers 0.113 / 0.051.
// Treated as at its floor for this sprint: the evidence stage costs what
// the evidence-only kernel costs (0.213 / 0.152 standalone, staging
// included), and its two levers are measured negatives (4-in-flight
// loads, 16-byte loads, above); blocks per SM: 4 as built, 3 and a
// register cap both slower (ST_MINB below); the draws are 5% (double
// log per (token, target), needed to the bit). Not tried: a half-warp
// per bucket for the top-L (one shuffle level fewer, more lanes idle on
// the 64-entry buckets).
// The a1 and a2 calls of a layer read the same list: one launch for both
// would build the lookup once (0.047 ms per layer on evidence-only
// micro-batches); not done (it needs the site's two calls merged).
//
// Every tracked slot accumulates evidence, live slots included: the swap
// test (seam/swap_test.py) prices dropping a live edge by its saliency
// w^2 F / 2, which needs the live slot's ev2.
//
// Determinism: the hash's slot layout depends on insertion order but a
// lookup's answer does not; per-target quantities are pure functions; the
// bucket lists are a total order (ranked after the atomic scatter), the
// reservoir merge is atomicMax; ev/ev2 are fp32 atomics (the accepted
// class, gate_bwd.cu).

#include <torch/extension.h>
#include <cstdlib>
#include <ATen/cuda/CUDAContext.h>

#include "rw_race.cuh"
#include "kpad.cuh"

#ifndef ST_THREADS
#define ST_THREADS 512
#endif

namespace {

constexpr int ST_T = ST_THREADS; // threads
constexpr int ST_MAXT = 1024;  // targets per token: the recipe's list
// The kernels below are templates on MT, the capacity of the
// per-token target list: 1024 (every array as before, so that
// instantiation is the code that was here, and cfg.sm_ncap <= 1024 runs
// it), 2048 and 4096 (cfg.sm_ncap up to 4096, or 0 = every driven neuron
// at K x sm_delta = 4096). The launchers pick the smallest MT >= T. The
// larger lists need the bitmap + rank lookup (lookup = 1, ids < 2^16: the
// hash packs a list position into 10 bits). Shared memory per token: the
// race kernel ~50 KB at 1024, ~86 KB at 2048, ~157 KB at 4096 (its
// per-row bitmap of tracked list positions is R x MT bits), so 4 / 2 / 1
// blocks per SM; the evidence pair ~23 / 37 / 63 KB.
// MEASURED (the recipe at 4 layers on one B200, 8 micro-batches
// of 65,536 tokens, median s/step over steps 20-500): sm_ncap 1024 2.24
// (power-law a1 init) / 2.20 (uniform); 2048 2.32 / 2.32 (+3.5% / +5%);
// 0 = every driven neuron (a 4,096-entry list) 2.49 / 2.48 (+11% / +13%).
// That is the whole site (drive, read, both backwards on a longer list),
// not these kernels alone; they were not timed in isolation at MT > 1024.
// As a MODEL change the longer list did nothing for the a1 table's hub
// concentration and nothing for val loss at 500 steps. Equivalence:
// tests/test_sm_track_wide.py (a
// 1,024 list padded to 2,048 / 4,096 gives bit-identical reservoirs and
// the same evidence; full wide lists against sm_rewire.track_ref).
constexpr int ST_MAXT_BIG = 4096;
constexpr int ST_MAXR = 128;   // rows per token
constexpr int ST_PMAX = 64;       // buckets per row (this kernel)
constexpr int ST_TOPL = 4;        // candidates kept per bucket
constexpr int ST_HSZ = 4096;       // id -> list position hash (load <= 1/4)
constexpr unsigned ST_HEMPTY = 0xFFFFFFFFu;
constexpr int ST_HIDMAX = 1 << 22;  // entry = id << 10 | position
constexpr int ST_BMMAX = 1 << 16;   // ids below this: bitmap + rank lookup
constexpr int ST_BMW = ST_BMMAX / 32;
static_assert(ST_MAXT <= 1024, "list position packs into 10 bits (hash)");
static_assert(ST_HSZ == 1 << 12, "st_hash takes the top 12 bits");

__device__ __forceinline__ unsigned st_warp_max(unsigned v) {
#if __CUDA_ARCH__ >= 800
  return __reduce_max_sync(0xffffffffu, v);
#else
  for (int o = 16; o; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
#endif
}

__device__ __forceinline__ unsigned st_warp_min(unsigned v) {
#if __CUDA_ARCH__ >= 800
  return __reduce_min_sync(0xffffffffu, v);
#else
  for (int o = 16; o; o >>= 1) v = min(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
#endif
}

__device__ __forceinline__ unsigned st_hash(int j) {
  return ((unsigned)j * 2654435761u) >> (32 - 12);   // log2(ST_HSZ)
}

template <int MT>
struct StSmem {
  int tgt[MT];
  float tv[MT];
  float q[MT];
  unsigned char bk[2][MT];   // P <= 256
  union {                          // hk / bm: evidence phase only;
    int ul[2][MT];            // ul: the bucket scatter, after it
    unsigned hk[ST_HSZ];
    struct {                       // bitmap of the listed ids, the listed
      unsigned bm[ST_BMW];         // ids before each word, and the list
      unsigned short pre[ST_BMW];  // position of each rank
      unsigned short pos[MT];
    } b;
  };
  int top[2][ST_PMAX][ST_TOPL];   // per bucket: best ST_TOPL by (q, -k)
  int bst[2][ST_PMAX + 1];
  int cur[2][ST_PMAX];
  unsigned trk[ST_MAXR * (MT / 32)];
  int row[ST_MAXR];
  float rv[ST_MAXR];
  unsigned char sig[ST_MAXR];
};

// bench: -DST_MINB=n asks for n CTAs per SM (a register cap)
// NEGATIVE (step-23 capture, a1 / a2 ms): 4 -> 0.594 / 0.422 (as built 0.594 / 0.420), 3 -> 0.627 / 0.442
#ifdef ST_MINB
#define ST_MINB_ARG , ST_MINB
#else
#define ST_MINB_ARG
#endif
template <int MT>
__global__ __launch_bounds__(ST_T ST_MINB_ARG) void sm_track_kernel(
    const int* __restrict__ rows, const float* __restrict__ rval,
    const int* __restrict__ tgt, const float* __restrict__ tval,
    const int* __restrict__ trk, float* __restrict__ ev,
    float* __restrict__ ev2, long long* __restrict__ res, int R, int T,
    int C, int D, int P, int n_targets, bool vec2, bool use_bm,
    RaceArgs ra) {
  extern __shared__ __align__(16) unsigned char st_raw[];
  constexpr int ST_TW = MT / 32;
  StSmem<MT>& s = *reinterpret_cast<StSmem<MT>*>(st_raw);
  const int n = blockIdx.x;
  const int t = threadIdx.x;
  const bool race = res != nullptr && ra.mode != 0;

  // ---- stage ------------------------------------------------------------
  for (int k = t; k < R; k += ST_T) {
    s.row[k] = rows[size_t(n) * R + k];
    s.rv[k] = rval[size_t(n) * R + k];
  }
  for (int k = t; k < T; k += ST_T) {
    s.tgt[k] = tgt[size_t(n) * T + k];
    s.tv[k] = tval[size_t(n) * T + k];
  }
  for (int w = t; w < R * ST_TW; w += ST_T) s.trk[w] = 0u;
  // id -> list position. Ids below 2^16: a bitmap of the
  // listed ids; an id's rank among them (the listed ids in the words
  // before its word + a popcount) indexes the position table. A miss is
  // one load and a bit test, a hit three loads, and there is no probe
  // loop for a warp to wait on. Larger ids: an open-addressing hash (linear
  // probing; ids < 2^22), else the binary search below. The list needs no
  // order for any of them; ids are distinct.
  const bool bmok = use_bm && n_targets <= ST_BMMAX;
  const bool hashed = !bmok && n_targets <= ST_HIDMAX;
  const int nwb = (n_targets + 31) >> 5;
  if (bmok)
    for (int w = t; w < nwb; w += ST_T) s.b.bm[w] = 0u;
  if (hashed)
    for (int w = t; w < ST_HSZ; w += ST_T) s.hk[w] = ST_HEMPTY;
  if (race)
    for (int b = t; b < 2 * P; b += ST_T) s.cur[b / P][b % P] = 0;
  __syncthreads();
  if (bmok) {
    for (int k = t; k < T; k += ST_T) {
      const int j = s.tgt[k];
      if (j >= 0 && j < n_targets)
        atomicOr(&s.b.bm[j >> 5], 1u << (j & 31));
    }
    __syncthreads();
    // prefix popcount per word (bst is free until the race's lists)
    const int cw = (nwb + ST_T - 1) / ST_T;
    const int c0 = min(nwb, t * cw), c1 = min(nwb, c0 + cw);
    int local = 0;
    for (int w = c0; w < c1; w++) local += __popc(s.b.bm[w]);
    const int lane = t & 31, wp = t >> 5;
    int inc = local;
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, inc, o);
      if (lane >= o) inc += v;
    }
    if (lane == 31) s.bst[0][wp] = inc;
    __syncthreads();
    if (t < 32) {
      const int v = t < ST_T / 32 ? s.bst[0][t] : 0;
      int f = v;
      for (int o = 1; o < 32; o <<= 1) {
        const int u = __shfl_up_sync(0xffffffffu, f, o);
        if (t >= o) f += u;
      }
      if (t < ST_T / 32) s.bst[1][t] = f - v;
    }
    __syncthreads();
    int run = s.bst[1][wp] + inc - local;
    for (int w = c0; w < c1; w++) {
      s.b.pre[w] = (unsigned short)run;
      run += __popc(s.b.bm[w]);
    }
    __syncthreads();
    for (int k = t; k < T; k += ST_T) {
      const int j = s.tgt[k];
      if (j >= 0 && j < n_targets) {
        const unsigned wd = s.b.bm[j >> 5];
        s.b.pos[s.b.pre[j >> 5] + __popc(wd & ((1u << (j & 31)) - 1u))] =
            (unsigned short)k;
      }
    }
  }
  if (hashed)
    for (int k = t; k < T; k += ST_T) {
      const int j = s.tgt[k];
      if (j >= 0 && j < n_targets) {
        const unsigned e = ((unsigned)j << 10) | (unsigned)k;
        unsigned h = st_hash(j);
        while (atomicCAS(&s.hk[h], ST_HEMPTY, e) != ST_HEMPTY)
          h = (h + 1) & (ST_HSZ - 1);
      }
    }
  __syncthreads();                   // lookup complete before the evidence

  // ---- race part 1: draws, bucket counts ---------------------------------
  long long wl = 0;
  if (race) {
    wl = rw_window_min(ra);
    const unsigned salt0 = rw_salt(ra, wl), salt1 = rw_salt(ra, wl + 1);
    for (int k = t; k < T; k += ST_T) {
      const int j = s.tgt[k];
      const float v = s.tv[k];
      const bool ok = j >= 0 && j < n_targets && v != 0.0f;
#ifdef ST_NO_DRAW                     // bench probe: no Exp draws
      s.q[k] = ok ? fabsf(v) : 0.0f;
#else
      s.q[k] = ok ? rw_draw_q(ra, n, (unsigned)j, v) : 0.0f;
#endif
      if (ok && s.q[k] > 0.0f) {
        const int b0 = rw_bucket((unsigned)j, salt0, P);
        const int b1 = rw_bucket((unsigned)j, salt1, P);
        s.bk[0][k] = (unsigned char)b0;
        s.bk[1][k] = (unsigned char)b1;
        atomicAdd(&s.cur[0][b0], 1);
        atomicAdd(&s.cur[1][b1], 1);
      }
    }
    for (int k = t; k < R; k += ST_T)
      s.sig[k] = (unsigned char)(rw_window(ra, s.row[k]) - wl);
  }

  // ---- evidence + tracked bitmap -----------------------------------------
  // (independent of the race lists: runs before their barrier)
#ifdef ST_NO_EVID                     // bench: stage-skipping builds
  if (false)
#endif
  for (int p = t; p < R * C; p += ST_T) {
    const int r = p / C, c = p - (p / C) * C;
    const long long i = s.row[r];
    if (i < 0) continue;
    const int j = trk[i * C + c];
    if (j < 0 || j >= n_targets) continue;
    int lo;
    if (bmok) {
      const unsigned wd = s.b.bm[j >> 5], bit = 1u << (j & 31);
      if (!(wd & bit)) continue;      // not in this token's list
      lo = s.b.pos[s.b.pre[j >> 5] + __popc(wd & (bit - 1u))];
    } else if (hashed) {
      lo = -1;
      for (unsigned h = st_hash(j);; h = (h + 1) & (ST_HSZ - 1)) {
        const unsigned e = s.hk[h];
        if (e == ST_HEMPTY) break;
        if ((e >> 10) == (unsigned)j) { lo = (int)(e & 1023u); break; }
      }
      if (lo < 0) continue;          // not in this token's list
    } else {
      lo = 0;
      int w = T;
      while (w > 1) { const int h = w >> 1; if (s.tgt[lo + h] <= j) lo += h; w -= h; }
      if (s.tgt[lo] != j) continue;
    }
    atomicOr(&s.trk[r * ST_TW + (lo >> 5)], 1u << (lo & 31));
    if (ev != nullptr) {
      const float ce = s.rv[r] * s.tv[lo];
      if (ce != 0.0f) {
        atomicAdd(ev + i * C + c, ce);
        atomicAdd(ev2 + i * C + c, ce * ce);
      }
    }
  }
  if (!race) return;
  __syncthreads();

  // ---- race part 2: bucket lists ----------------------------------------
  if (t < 2) {
    int acc = 0;
    for (int b = 0; b < P; b++) {
      s.bst[t][b] = acc;
      const int c = s.cur[t][b];
      s.cur[t][b] = acc;
      acc += c;
    }
    s.bst[t][P] = acc;
  }
  __syncthreads();
  for (int k = t; k < T; k += ST_T) {
    if (s.q[k] > 0.0f) {
      s.ul[0][atomicAdd(&s.cur[0][s.bk[0][k]], 1)] = k;
      s.ul[1][atomicAdd(&s.cur[1][s.bk[1][k]], 1)] = k;
    }
  }
  __syncthreads();
  // per bucket, its ST_TOPL best targets in the total order (q desc,
  // list position asc): one warp per (window, bucket), ST_TOPL rounds of
  // (warp max of q bits, then warp min of the position among the lanes at
  // that max) over the entries after the previous round's winner -- the
  // rows only ever need the best target they do not already track, almost
  // always among the first few. q > 0 for every listed entry, so q bits
  // order as unsigned and 0 means "none left".
#ifdef ST_NO_TOPL
  for (int x = t; x < 2 * ST_PMAX * ST_TOPL; x += ST_T)
    (&s.top[0][0][0])[x] = -1;
  if (false)
#endif
  {
    const int lane = t & 31, warp = t >> 5;
    for (int task = warp; task < 2 * P; task += ST_T / 32) {
      const int sg = task / P, b = task - (task / P) * P;
      const int st = s.bst[sg][b], en = s.bst[sg][b + 1];
      unsigned pq = 0xFFFFFFFFu, pk = 0u;      // previous winner
#ifndef ST_TOPL_SHARED
      if (en - st <= 64) {
        // the bucket's entries read ONCE into two registers
        // per lane (entry st + lane, then st + lane + 32: the loop's
        // order), the rounds then run on registers: the same candidates,
        // compares and reductions as the loop below, so the same lists
        // bit for bit. An absent entry has q bits 0 and is never taken.
        // Step-23 recipe capture (race micro-batch, layer 12; T = 1024,
        // P = 32, C = 64; B200), ms per call a1 / a2: 0.608 / 0.453 ->
        // 0.594 / 0.420 (the top-L stage was ~0.19 / 0.17 of them, the
        // evidence 0.24 / 0.12, the row x bucket offers 0.11 / 0.05:
        // -DST_NO_EVID / ST_NO_TOPL / ST_NO_PART3 builds).
        unsigned q0 = 0u, k0 = 0xFFFFFFFFu, q1 = 0u, k1 = 0xFFFFFFFFu;
        if (st + lane < en) {
          k0 = (unsigned)s.ul[sg][st + lane];
          q0 = __float_as_uint(s.q[k0]);
        }
        if (st + lane + 32 < en) {
          k1 = (unsigned)s.ul[sg][st + lane + 32];
          q1 = __float_as_uint(s.q[k1]);
        }
        for (int l = 0; l < ST_TOPL; l++) {
          unsigned bq = 0u, bk = 0xFFFFFFFFu;
          if ((q0 < pq || (q0 == pq && k0 > pk)) &&
              (q0 > bq || (q0 == bq && k0 < bk))) { bq = q0; bk = k0; }
          if ((q1 < pq || (q1 == pq && k1 > pk)) &&
              (q1 > bq || (q1 == bq && k1 < bk))) { bq = q1; bk = k1; }
          const unsigned mq = st_warp_max(bq);
          const unsigned mk = st_warp_min(bq == mq ? bk : 0xFFFFFFFFu);
          if (lane == 0) s.top[sg][b][l] = mq ? (int)mk : -1;
          if (!mq) {
            for (int r2 = l + 1; r2 < ST_TOPL; r2++)
              if (lane == 0) s.top[sg][b][r2] = -1;
            break;
          }
          pq = mq;
          pk = mk;
        }
        continue;
      }
#endif
      for (int l = 0; l < ST_TOPL; l++) {
        unsigned bq = 0u, bk = 0xFFFFFFFFu;
        for (int c = st + lane; c < en; c += 32) {
          const unsigned k = (unsigned)s.ul[sg][c];
          const unsigned qb = __float_as_uint(s.q[k]);
          const bool after = qb < pq || (qb == pq && k > pk);
          if (after && (qb > bq || (qb == bq && k < bk))) { bq = qb; bk = k; }
        }
        const unsigned mq = st_warp_max(bq);
        const unsigned mk = st_warp_min(bq == mq ? bk : 0xFFFFFFFFu);
        if (lane == 0) s.top[sg][b][l] = mq ? (int)mk : -1;
        if (!mq) {
          for (int r2 = l + 1; r2 < ST_TOPL; r2++)
            if (lane == 0) s.top[sg][b][r2] = -1;
          break;
        }
        pq = mq;
        pk = mk;
      }
    }
  }
  __syncthreads();

  // ---- race part 3: one test-then-atomicMax per (row, bucket) -----------
  // offer(r, b): the row's pack for bucket b (0 = none)
  auto offer = [&](int r, int b) -> long long {
    const float x = s.rv[r];
    const float xa = fabsf(x);
    if (xa == 0.0f) return 0;
    const int sg = s.sig[r];
    const unsigned* tb = s.trk + r * ST_TW;
    int pick = -1;
    bool exhausted = false;
    for (int l = 0; l < ST_TOPL; l++) {
      const int k = s.top[sg][b][l];
      if (k < 0) { exhausted = true; break; }
      if (!((tb[k >> 5] >> (k & 31)) & 1u)) { pick = k; break; }
    }
    if (pick < 0 && !exhausted) {
      // every one of the top ST_TOPL is tracked by this row: exact scan
      unsigned long long best = 0ull;
      for (int c = s.bst[sg][b]; c < s.bst[sg][b + 1]; c++) {
        const int k = s.ul[sg][c];
        if ((tb[k >> 5] >> (k & 31)) & 1u) continue;
        const unsigned long long key =
            ((unsigned long long)__float_as_uint(s.q[k]) << 32)
            | (unsigned long long)(0xFFFFFFFFu - (unsigned)k);
        if (key > best) best = key;
      }
      if (best) pick = (int)(0xFFFFFFFFu - (unsigned)best);
    }
    if (pick < 0) return 0;
    const float key = __fmul_rn(xa, s.q[pick]);
    if (!(key > 0.0f)) return 0;
    return ((long long)__float_as_uint(key) << 31)
           | ((long long)(((s.tv[pick] < 0.0f) != (x < 0.0f)) ? 1 : 0) << 30)
           | (long long)s.tgt[pick];
  };
#ifdef ST_NO_PART3
  return;
#endif
  if (vec2) {
    // two buckets per thread: one 16-byte read of the reservoir pair
    const int P2 = P >> 1;
    for (int p = t; p < R * P2; p += ST_T) {
      const int r = p / P2, b = (p - r * P2) << 1;
      const long long i = s.row[r];
      if (i < 0) continue;
      const long long o0 = offer(r, b), o1 = offer(r, b + 1);
      if (!(o0 | o1)) continue;
      long long* slot = res + i * P + b;
      const longlong2 cur = __ldcg(reinterpret_cast<const longlong2*>(slot));
      if (o0 > cur.x)
        atomicMax(reinterpret_cast<unsigned long long*>(slot),
                  (unsigned long long)o0);
      if (o1 > cur.y)
        atomicMax(reinterpret_cast<unsigned long long*>(slot + 1),
                  (unsigned long long)o1);
    }
  } else {
    for (int p = t; p < R * P; p += ST_T) {
      const int r = p / P, b = p - (p / P) * P;
      const long long i = s.row[r];
      if (i < 0) continue;
      const long long o = offer(r, b);
      if (!o) continue;
      long long* slot = res + i * P + b;
      if (o > *slot)
        atomicMax(reinterpret_cast<unsigned long long*>(slot),
                  (unsigned long long)o);
    }
  }
}

// EVIDENCE ONLY (res == nullptr: the micro-batches without the race, 6 of
// the recipe's 8), bitmap + rank lookup. The same evidence as the kernel
// above: every (row, tracked slot) whose target is in the token's list
// adds rv * tv and its square, the same fp32 products, by the same atomics.
// It keeps no per-row bitmap of tracked list positions (only the race reads
// it) and no race state, so a token needs ~20 KB of shared memory instead
// of ~50 and more tokens are in flight per SM.
#ifndef ST_EV_THREADS
#define ST_EV_THREADS 256
#endif
#ifndef ST_EV_C0
#define ST_EV_C0 0
#endif
template <int BMW, int MT = ST_MAXT>
struct EvSmemT {
  int tgt[MT];
  float tv[MT];
  unsigned bm[BMW];
  unsigned short pre[BMW];
  unsigned short pos[MT];
  int row[ST_MAXR];
  float rv[ST_MAXR];
  int wsum[32], woff[32];
};
// PAIR: the a1 and a2 tables of one layer in ONE launch. Both
// look their tracked targets up in the same per-token neuron list (the
// site's kept neurons), so the bitmap + rank lookup is built once; each
// table brings its own rows, row values, target values, tracked ids and
// evidence. The same products by the same atomics as two single calls
// (sm_rewire.accumulate_pair; SEAM_SM_EV_PAIR_REF=1 makes the two calls).
template <int MT>
struct EvPairSmemT {
  float tv2[MT];
  int row2[ST_MAXR];
  float rv2[ST_MAXR];
};

// V4 (wide drive fan-out: C = 256 tracked slots per row):
// the ST_EV_VEC4 walk (four slots per lane from one 16-byte load) chosen
// at run time for wide rows. ST_EV_VEC4 was NEGATIVE at C = 64 with a
// 1,024-entry list (a lane's four rounds of atomics serialize); at the push
// recipe's 256-entry list over 4,096 neurons ~1 slot in 16 hits, so the
// atomics are rare and the load instructions are what is left. The same
// products by the same atomics (order not fixed either way).
// SEAM_SM_EV_V4_REF=1 (read per call) keeps the one-slot walk.
template <bool PAIR, int BMW = ST_BMW, int MT = ST_MAXT, bool V4 = false>
// bench: -DST_EV_MINB=n asks for n CTAs per SM (a register cap)
// NEGATIVE (same capture, no race): 8 -> 0.213 / 0.156 (as built 0.213 / 0.152), 6 -> 0.223 / 0.156
#ifdef ST_EV_MINB
#define ST_EV_MINB_ARG , ST_EV_MINB
#else
#define ST_EV_MINB_ARG
#endif
__global__ __launch_bounds__(ST_EV_THREADS ST_EV_MINB_ARG) void sm_ev_kernel(
    const int* __restrict__ rows, const float* __restrict__ rval,
    const int* __restrict__ tgt, const float* __restrict__ tval,
    const int* __restrict__ trk, float* __restrict__ ev,
    float* __restrict__ ev2, int R, int T, int C, int c0, int n_targets,
    const int* __restrict__ rows_b, const float* __restrict__ rval_b,
    const float* __restrict__ tval_b, const int* __restrict__ trk_b,
    float* __restrict__ ev_b, float* __restrict__ ev2_b, int R_b,
    int C_b) {
  constexpr int TH = ST_EV_THREADS;
  extern __shared__ __align__(16) unsigned char ev_raw[];
  EvSmemT<BMW, MT>& s = *reinterpret_cast<EvSmemT<BMW, MT>*>(ev_raw);
  EvPairSmemT<MT>& s2 = *reinterpret_cast<EvPairSmemT<MT>*>(
      ev_raw + sizeof(EvSmemT<BMW, MT>));
  const int n = blockIdx.x;
  const int t = threadIdx.x;
  const int nwb = (n_targets + 31) >> 5;
  for (int k = t; k < R; k += TH) {
    s.row[k] = rows[size_t(n) * R + k];
    s.rv[k] = rval[size_t(n) * R + k];
  }
  for (int k = t; k < T; k += TH) {
    s.tgt[k] = tgt[size_t(n) * T + k];
    s.tv[k] = tval[size_t(n) * T + k];
  }
  if (PAIR) {
    for (int k = t; k < R_b; k += TH) {
      s2.row2[k] = rows_b[size_t(n) * R_b + k];
      s2.rv2[k] = rval_b[size_t(n) * R_b + k];
    }
    for (int k = t; k < T; k += TH) s2.tv2[k] = tval_b[size_t(n) * T + k];
  }
  for (int w = t; w < nwb; w += TH) s.bm[w] = 0u;
  __syncthreads();
  for (int k = t; k < T; k += TH) {
    const int j = s.tgt[k];
    if (j >= 0 && j < n_targets) atomicOr(&s.bm[j >> 5], 1u << (j & 31));
  }
  __syncthreads();
  // listed ids before each word: per-thread chunk counts, a warp scan, a
  // scan over the warps' totals
  const int cw = (nwb + TH - 1) / TH;
  const int w0 = min(nwb, t * cw), w1 = min(nwb, w0 + cw);
  int local = 0;
  for (int w = w0; w < w1; w++) local += __popc(s.bm[w]);
  const int lane = t & 31, wp = t >> 5;
  int inc = local;
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += v;
  }
  if (lane == 31) s.wsum[wp] = inc;
  __syncthreads();
  if (t < 32) {
    const int v = t < TH / 32 ? s.wsum[t] : 0;
    int f = v;
    for (int o = 1; o < 32; o <<= 1) {
      const int u = __shfl_up_sync(0xffffffffu, f, o);
      if (t >= o) f += u;
    }
    if (t < TH / 32) s.woff[t] = f - v;
  }
  __syncthreads();
  int run = s.woff[wp] + inc - local;
  for (int w = w0; w < w1; w++) {
    s.pre[w] = (unsigned short)run;
    run += __popc(s.bm[w]);
  }
  __syncthreads();
  for (int k = t; k < T; k += TH) {
    const int j = s.tgt[k];
    if (j >= 0 && j < n_targets) {
      const unsigned wd = s.bm[j >> 5];
      s.pos[s.pre[j >> 5] + __popc(wd & ((1u << (j & 31)) - 1u))] =
          (unsigned short)k;
    }
  }
  __syncthreads();
  if constexpr (PAIR) {
    // table a's slots, then table b's, as one strided range
    const int na = R * C, nb = R_b * C_b;
    for (int p = t; p < na + nb; p += TH) {
      const bool a = p < na;
      const int q = a ? p : p - na;
      const int Cq = a ? C : C_b;
      const int r = q / Cq, c = q - r * Cq;
      const long long i = a ? s.row[r] : s2.row2[r];
      if (i < 0) continue;
      const int j = (a ? trk : trk_b)[i * Cq + c];
      if (j < 0 || j >= n_targets) continue;
      const unsigned wd = s.bm[j >> 5], bit = 1u << (j & 31);
      if (!(wd & bit)) continue;
      const int lo = s.pos[s.pre[j >> 5] + __popc(wd & (bit - 1u))];
      const float ce = a ? s.rv[r] * s.tv[lo] : s2.rv2[r] * s2.tv2[lo];
      if (ce != 0.0f) {
        atomicAdd((a ? ev : ev_b) + i * Cq + c, ce);
        atomicAdd((a ? ev2 : ev2_b) + i * Cq + c, ce * ce);
      }
    }
    return;
  }
  const int Cs = C - c0;
#ifdef ST_EV_NOATOM               // (bench only: the kernel without its writes)
  float sink = 0.0f;
#endif
#ifndef ST_EV_VEC4
  if (V4)
#endif
  {
  // four slots per thread from one 16-byte load (C, c0 multiples of 4)
  for (int p = t; p < R * (Cs >> 2); p += TH) {
    const int r = p / (Cs >> 2), c4 = c0 + ((p - r * (Cs >> 2)) << 2);
    const long long i = s.row[r];
    if (i < 0) continue;
    const int4 jj = __ldg(reinterpret_cast<const int4*>(trk + i * C + c4));
    const int js[4] = {jj.x, jj.y, jj.z, jj.w};
    const float rv = s.rv[r];
    for (int q = 0; q < 4; q++) {
      const int j = js[q];
      if (j < 0 || j >= n_targets) continue;
      const unsigned wd = s.bm[j >> 5], bit = 1u << (j & 31);
      if (!(wd & bit)) continue;
      const int lo = s.pos[s.pre[j >> 5] + __popc(wd & (bit - 1u))];
      const float ce = rv * s.tv[lo];
#ifdef ST_EV_NOATOM
      sink += ce;
#else
      if (ce != 0.0f) {
        atomicAdd(ev + i * C + c4 + q, ce);
        atomicAdd(ev2 + i * C + c4 + q, ce * ce);
      }
#endif
    }
  }
  }
#ifndef ST_EV_VEC4
  else
  for (int p = t; p < R * Cs; p += TH) {
    const int r = p / Cs, c = c0 + (p - r * Cs);
    const long long i = s.row[r];
    if (i < 0) continue;
    const int j = trk[i * C + c];
    if (j < 0 || j >= n_targets) continue;
    const unsigned wd = s.bm[j >> 5], bit = 1u << (j & 31);
    if (!(wd & bit)) continue;        // not in this token's list
    const int lo = s.pos[s.pre[j >> 5] + __popc(wd & (bit - 1u))];
    const float ce = s.rv[r] * s.tv[lo];
#ifdef ST_EV_NOATOM
    sink += ce;
#else
    if (ce != 0.0f) {
      atomicAdd(ev + i * C + c, ce);
      atomicAdd(ev2 + i * C + c, ce * ce);
    }
#endif
  }
#endif
#ifdef ST_EV_NOATOM
  if (sink == 1.2345e30f) ev[0] = sink;
#endif
}

}  // namespace

// lookup: 0 = the shared-memory hash (the reference path); 1 = bitmap +
// rank for id spaces up to 65,536 (cfg.sm_lookup = bitmap / bitmap-fused),
// and the evidence-only kernel when there is no race.
template <int MT>
static void sm_track_go(at::Tensor rows, at::Tensor rval, at::Tensor tgt,
                        at::Tensor tval, at::Tensor trk, at::Tensor ev,
                        at::Tensor ev2, c10::optional<at::Tensor> res,
                        int64_t D, int64_t n_targets,
                        std::vector<int64_t> race, int64_t lookup) {
  using EvSmem = EvSmemT<ST_BMW, MT>;
  TORCH_CHECK(rows.is_cuda() && rows.dtype() == at::kInt && rows.dim() == 2);
  TORCH_CHECK(rval.dtype() == at::kFloat && rval.sizes() == rows.sizes());
  TORCH_CHECK(tgt.dtype() == at::kInt && tgt.dim() == 2 &&
              tgt.size(0) == rows.size(0));
  TORCH_CHECK(tval.dtype() == at::kFloat && tval.sizes() == tgt.sizes());
  TORCH_CHECK(trk.dtype() == at::kInt && ev.dtype() == at::kFloat &&
              ev2.dtype() == at::kFloat);
  for (auto* x : {&rows, &rval, &tgt, &tval, &trk, &ev, &ev2})
    TORCH_CHECK(x->is_contiguous(), "sm_track: inputs must be contiguous");
  TORCH_CHECK(ev.sizes() == trk.sizes() && ev2.sizes() == trk.sizes());
  const int N = rows.size(0), R = rows.size(1), T = tgt.size(1);
  const int C = trk.size(1);
  TORCH_CHECK(R <= ST_MAXR && T <= MT, "sm_track: R <= 128, T <= ", MT);
  TORCH_CHECK(MT <= ST_MAXT || (lookup == 1 && n_targets <= ST_BMMAX),
              "sm_track: a target list over 1024 needs the bitmap lookup "
              "(lookup = 1, n_targets <= 65536)");
  TORCH_CHECK(D >= 0 && D <= C);
  int P = 0;
  long long* res_p = nullptr;
  if (res.has_value()) {
    TORCH_CHECK(res->dtype() == at::kLong && res->is_contiguous() &&
                res->size(0) == trk.size(0));
    P = res->size(1);
    res_p = reinterpret_cast<long long*>(res->data_ptr<int64_t>());
  }
  TORCH_CHECK(P <= ST_PMAX, "sm_track: reservoir width must be <= 64");
  const RaceArgs ra = rw_race_args(race, P > 0 ? P : 1);
  if (N == 0) return;
  const bool use_bm = lookup == 1 && n_targets <= ST_BMMAX;
  if (use_bm && (res_p == nullptr || ra.mode == 0)) {
    // the 16-byte walk for wide rows (sm_ev_kernel's V4 note)
    const bool v4 = C >= 128 && C % 4 == 0 && ST_EV_C0 % 4 == 0 &&
                    !std::getenv("SEAM_SM_EV_V4_REF");
#define SM_EV_GO(V4F)                                                         \
    {                                                                         \
      static bool attr_ev = false;                                            \
      if (!attr_ev) {                                                         \
        C10_CUDA_CHECK(cudaFuncSetAttribute(                                  \
            sm_ev_kernel<false, ST_BMW, MT, V4F>,                             \
            cudaFuncAttributeMaxDynamicSharedMemorySize,                      \
            int(sizeof(EvSmem))));                                            \
        attr_ev = true;                                                       \
      }                                                                       \
      const size_t evk = kpad(sm_ev_kernel<false, ST_BMW, MT, V4F>,           \
                              ST_EV_THREADS, sizeof(EvSmem), "sm_ev");        \
      sm_ev_kernel<false, ST_BMW, MT, V4F><<<N, ST_EV_THREADS, evk,           \
                            at::cuda::getCurrentCUDAStream()>>>(              \
          rows.data_ptr<int>(), rval.data_ptr<float>(), tgt.data_ptr<int>(),  \
          tval.data_ptr<float>(), trk.data_ptr<int>(), ev.data_ptr<float>(),  \
          ev2.data_ptr<float>(), R, T, C, ST_EV_C0, int(n_targets), nullptr,  \
          nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0);                 \
    }
    if (v4) SM_EV_GO(true) else SM_EV_GO(false)
#undef SM_EV_GO
    C10_CUDA_CHECK(cudaGetLastError());
    return;
  }
  const bool vec2 = P % 2 == 0 && res_p != nullptr &&
      (reinterpret_cast<uintptr_t>(res_p) & 15) == 0;
  const size_t smem = sizeof(StSmem<MT>);
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        sm_track_kernel<MT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(smem)));
    attr = true;
  }
  const size_t smk = kpad(sm_track_kernel<MT>, ST_T, smem, "sm_track (race)");
  sm_track_kernel<MT><<<N, ST_T, smk, at::cuda::getCurrentCUDAStream()>>>(
      rows.data_ptr<int>(), rval.data_ptr<float>(), tgt.data_ptr<int>(),
      tval.data_ptr<float>(), trk.data_ptr<int>(), ev.data_ptr<float>(),
      ev2.data_ptr<float>(), res_p, R, T, C, int(D), P, int(n_targets),
      vec2, use_bm, ra);
  C10_CUDA_CHECK(cudaGetLastError());
}

// the smallest list capacity that holds T (the kernels' template MT)
#define ST_PICK_MT(T, CALL)                                                   \
  do {                                                                        \
    TORCH_CHECK((T) <= ST_MAXT_BIG, "sm_track: T <= 4096, got ", (T));        \
    if ((T) <= ST_MAXT) { CALL(ST_MAXT); }                                    \
    else if ((T) <= 2048) { CALL(2048); }                                     \
    else { CALL(ST_MAXT_BIG); }                                               \
  } while (0)

void sm_track(at::Tensor rows, at::Tensor rval, at::Tensor tgt,
              at::Tensor tval, at::Tensor trk, at::Tensor ev, at::Tensor ev2,
              c10::optional<at::Tensor> res, int64_t D, int64_t n_targets,
              std::vector<int64_t> race, int64_t lookup) {
  TORCH_CHECK(tgt.dim() == 2);
  const int64_t T = tgt.size(1);
#define ST_CALL(M) sm_track_go<M>(rows, rval, tgt, tval, trk, ev, ev2, res,  \
                                  D, n_targets, race, lookup)
  ST_PICK_MT(T, ST_CALL);
#undef ST_CALL
}

// The evidence of two tables over the same per-token target list in one
// launch (sm_ev_kernel<true>): no race, bitmap lookup (n_targets <= 2^16).
template <int MT>
static void sm_ev_pair_go(at::Tensor tgt, at::Tensor rows_a,
                          at::Tensor rval_a, at::Tensor tval_a,
                          at::Tensor trk_a, at::Tensor ev_a, at::Tensor ev2_a,
                          at::Tensor rows_b, at::Tensor rval_b,
                          at::Tensor tval_b, at::Tensor trk_b,
                          at::Tensor ev_b, at::Tensor ev2_b,
                          int64_t n_targets) {
  using EvSmem = EvSmemT<ST_BMW, MT>;
  using EvPairSmem = EvPairSmemT<MT>;
  TORCH_CHECK(tgt.is_cuda() && tgt.dtype() == at::kInt && tgt.dim() == 2);
  const int N = tgt.size(0), T = tgt.size(1);
  for (auto* x : {&tgt, &rows_a, &rval_a, &tval_a, &trk_a, &ev_a, &ev2_a,
                  &rows_b, &rval_b, &tval_b, &trk_b, &ev_b, &ev2_b})
    TORCH_CHECK(x->is_contiguous(), "sm_ev_pair: inputs must be contiguous");
  TORCH_CHECK(rows_a.dtype() == at::kInt && rows_b.dtype() == at::kInt &&
              trk_a.dtype() == at::kInt && trk_b.dtype() == at::kInt);
  for (auto* x : {&rval_a, &tval_a, &ev_a, &ev2_a, &rval_b, &tval_b, &ev_b,
                  &ev2_b})
    TORCH_CHECK(x->dtype() == at::kFloat);
  TORCH_CHECK(rows_a.size(0) == N && rows_b.size(0) == N &&
              rval_a.sizes() == rows_a.sizes() &&
              rval_b.sizes() == rows_b.sizes() &&
              tval_a.sizes() == tgt.sizes() && tval_b.sizes() == tgt.sizes());
  TORCH_CHECK(ev_a.sizes() == trk_a.sizes() && ev2_a.sizes() == trk_a.sizes()
              && ev_b.sizes() == trk_b.sizes() &&
              ev2_b.sizes() == trk_b.sizes());
  const int Ra = rows_a.size(1), Rb = rows_b.size(1);
  TORCH_CHECK(Ra <= ST_MAXR && Rb <= ST_MAXR && T <= MT &&
              n_targets <= ST_BMMAX, "sm_ev_pair: R <= 128, T <= ", MT,
              ", n_targets <= 65536");
  if (N == 0) return;
  // ids below 2^15 (the recipe's 32,768 neurons): the bitmap and its rank
  // table at half the 2^16 size, ~23 KB per block instead of ~29: 8 blocks
  // per SM instead of 7 (the -DKPAD probe: sm_ev's time follows the
  // blocks, 8 -> 7 -> 5 read 0.213 -> 0.221 -> 0.252 ms for a1).
  // SEAM_SM_EV_PAIR_WIDE=1 (read per call) keeps the 2^16 tables.
  if (n_targets <= ST_BMMAX / 2 && !std::getenv("SEAM_SM_EV_PAIR_WIDE")) {
    const size_t sm2 = sizeof(EvSmemT<ST_BMW / 2, MT>) + sizeof(EvPairSmem);
    static bool attr2 = false;
    if (!attr2) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          sm_ev_kernel<true, ST_BMW / 2, MT>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, int(sm2)));
      attr2 = true;
    }
    const size_t smq = kpad(sm_ev_kernel<true, ST_BMW / 2, MT>, ST_EV_THREADS,
                            sm2, "sm_ev pair/32k");
    sm_ev_kernel<true, ST_BMW / 2, MT><<<N, ST_EV_THREADS, smq,
                                     at::cuda::getCurrentCUDAStream()>>>(
        rows_a.data_ptr<int>(), rval_a.data_ptr<float>(),
        tgt.data_ptr<int>(), tval_a.data_ptr<float>(), trk_a.data_ptr<int>(),
        ev_a.data_ptr<float>(), ev2_a.data_ptr<float>(), Ra, T,
        trk_a.size(1), 0, int(n_targets), rows_b.data_ptr<int>(),
        rval_b.data_ptr<float>(), tval_b.data_ptr<float>(),
        trk_b.data_ptr<int>(), ev_b.data_ptr<float>(),
        ev2_b.data_ptr<float>(), Rb, int(trk_b.size(1)));
    C10_CUDA_CHECK(cudaGetLastError());
    return;
  }
  const size_t smem = sizeof(EvSmem) + sizeof(EvPairSmem);
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        sm_ev_kernel<true, ST_BMW, MT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        int(smem)));
    attr = true;
  }
  const size_t smp = kpad(sm_ev_kernel<true, ST_BMW, MT>, ST_EV_THREADS, smem,
                          "sm_ev pair");
  sm_ev_kernel<true, ST_BMW, MT><<<N, ST_EV_THREADS, smp,
                       at::cuda::getCurrentCUDAStream()>>>(
      rows_a.data_ptr<int>(), rval_a.data_ptr<float>(), tgt.data_ptr<int>(),
      tval_a.data_ptr<float>(), trk_a.data_ptr<int>(), ev_a.data_ptr<float>(),
      ev2_a.data_ptr<float>(), Ra, T, trk_a.size(1), 0, int(n_targets),
      rows_b.data_ptr<int>(), rval_b.data_ptr<float>(),
      tval_b.data_ptr<float>(), trk_b.data_ptr<int>(), ev_b.data_ptr<float>(),
      ev2_b.data_ptr<float>(), Rb, int(trk_b.size(1)));
  C10_CUDA_CHECK(cudaGetLastError());
}

void sm_ev_pair(at::Tensor tgt, at::Tensor rows_a, at::Tensor rval_a,
                at::Tensor tval_a, at::Tensor trk_a, at::Tensor ev_a,
                at::Tensor ev2_a, at::Tensor rows_b, at::Tensor rval_b,
                at::Tensor tval_b, at::Tensor trk_b, at::Tensor ev_b,
                at::Tensor ev2_b, int64_t n_targets) {
  TORCH_CHECK(tgt.dim() == 2);
  const int64_t T = tgt.size(1);
#define ST_CALL(M) sm_ev_pair_go<M>(tgt, rows_a, rval_a, tval_a, trk_a,      \
                                    ev_a, ev2_a, rows_b, rval_b, tval_b,     \
                                    trk_b, ev_b, ev2_b, n_targets)
  ST_PICK_MT(T, ST_CALL);
#undef ST_CALL
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sm_ev_pair", &sm_ev_pair,
        "evidence of two tables over one target list (no race), one launch");
  m.def("sm_track", &sm_track,
        "MLP edge-table tracked evidence + shared-draw race (a1s / a2s)",
        py::arg("rows"), py::arg("rval"), py::arg("tgt"), py::arg("tval"),
        py::arg("trk"), py::arg("ev"), py::arg("ev2"), py::arg("res"),
        py::arg("D"), py::arg("n_targets"),
        py::arg("race") = std::vector<int64_t>{}, py::arg("lookup") = 0);
}

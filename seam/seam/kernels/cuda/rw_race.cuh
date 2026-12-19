// Shared-draw race nomination (rewiring v2; docs/ARCHITECTURE.md
// section 8, "Learning the wiring").
//
// Legacy nomination (gate_bwd.cu term C, qk_fwd.cu ares_pack) draws one
// Exp(1) per (source lane, target) OBSERVATION and does one atomicMax per
// observation, after cutting each token to its 32 largest |delta| targets
// (gate). The race here keeps the SAME per-row law -- every reservoir
// bucket of row i ends a window holding target j with probability
//     W_ij / sum_{j' in bucket} W_ij',   W_ij = sum_tokens |x_i| |delta_j|
// -- with one draw per (token, TARGET), shared by every source row:
//     priority(i, j) = |x_i| * q_j,   q_j = |delta_j| / E_j,  E_j ~ Exp(1).
// Per row the observations still race independently (each (token, j) has
// its own E), so the exponential-race argument is unchanged; rows of one
// token are correlated, which no per-row decision can see. Because |x_i|
// is a common factor within a token, row i's best target in bucket b is
// the bucket's largest-q survivor -- the SAME for every row -- except
// where that survivor is already tracked by row i (live or shadow: it
// would be discarded at admission, so it is skipped and the next one
// competes). Hence per token: KO draws (not K x 32), one sort of the
// survivors by (bucket, q), and at most one test-then-atomicMax per
// (row, bucket) instead of per observation; and every survivor competes
// (no top-32 |delta| cut).
//
// Buckets: bucket(j) = mix(j ^ salt(w)) % P, salt re-drawn per admission
// WINDOW w of the row (the number of the row's admissions before this
// step), so a target's bucket mates change every window and the legacy
// rule's lattice artifact ((j * 0x9E3779B1) % P == odd-multiple-of-j % P:
// embedding offsets reached 1/4 of the buckets, explainer Appendix A) is
// gone. Rows of one token are at different phases, but a row's offset is
// < one admission period, so a token sees at most TWO windows: two bucket
// orderings are built per token. The salt is a function of (window, layer,
// side) only -- identical across ranks and micro-batches, as the
// rank-MAX all-reduce of the reservoir requires; the draws hash
// (step, micro-batch, rank, layer, side) on the host plus (token, j) here,
// so no two observations share an Exp draw (legacy repeated draws across
// micro-batches and ranks).
//
// Determinism: per-survivor quantities are pure functions of the inputs;
// list order is a total order (q desc, survivor index asc); reservoir
// merge is atomicMax. Bitwise reproducible, and the torch reference
// (seam/rw_race.py) reproduces the reservoir up to log() ulp ties.
#pragma once

#include <vector>

#define RW_NW 8        // tracked-bitmap words per row: KO <= 256
#define RW_PMAX 256    // buckets per row

struct RaceArgs {
  int mode;            // 0 legacy; 1 gate phases; 2 K/Q batched phases
  unsigned hseed;      // draw seed: (step, micro, rank, layer, side)
  unsigned bseed;      // bucket seed: (layer, side) -- rank/micro FREE
  long long step;
  int R;               // refresh period in steps
  int A;               // mode 1: admission every A refreshes; mode 2: batch
};

__device__ __forceinline__ unsigned rw_mix(unsigned x) {   // lowbias32
  x ^= x >> 16; x *= 0x7feb352du;
  x ^= x >> 15; x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

// the row's refresh offset within a period, mirroring the python schedules:
// mode 1 = model._gate_rewire_step's (i * 2654435761) % R == step % R with
// admission when (step // R) % A == 0; mode 2 = qk_rewire_step's batched
// cadence (rows of the last A steps refreshed at steps with (s+1) % A == 0)
__device__ __forceinline__ long long rw_off(const RaceArgs& a, long long i) {
  if (a.mode == 1)
    return (long long)(((unsigned long long)i * 2654435761ull)
                       % (unsigned long long)a.R);
  return (i % a.R) | (long long)(a.A - 1);
}

__device__ __forceinline__ long long rw_period(const RaceArgs& a) {
  return a.mode == 1 ? (long long)a.R * a.A : (long long)a.R;
}

// admissions of row i strictly before this step's refresh (admission at
// step s runs AFTER step s's backward, so step s observes the old window)
__device__ __forceinline__ long long rw_window(const RaceArgs& a,
                                               long long i) {
  const long long p = rw_period(a);
  return (a.step - rw_off(a, i) + p - 1) / p;
}

__device__ __forceinline__ long long rw_window_min(const RaceArgs& a) {
  const long long p = rw_period(a);
  return (a.step - (long long)(a.R - 1) + p - 1) / p;
}

__device__ __forceinline__ unsigned rw_salt(const RaceArgs& a, long long w) {
  return rw_mix(a.bseed ^ rw_mix((unsigned)w * 0x9E3779B9u + 0x632BE5ABu));
}

__device__ __forceinline__ int rw_bucket(unsigned j, unsigned salt, int P) {
  return (int)(rw_mix(j ^ salt) % (unsigned)P);
}

// q_j = |delta_j| / E_j; u in (0, 1) from 24 hash bits, -log in double
// (exact u, no clamp), the division IEEE-rounded
__device__ __forceinline__ float rw_draw_q(const RaceArgs& a, int n,
                                           unsigned j, float d) {
  unsigned h = rw_mix(a.hseed ^ rw_mix((unsigned)n * 0x9E3779B9u
                                       + 0x85EBCA6Bu));
  h = rw_mix(h ^ (j * 0xC2B2AE35u + 0x27D4EB2Fu));
  const double u = ((double)(h >> 8) + 0.5) * (1.0 / 16777216.0);
  const float e = (float)(-log(u));
  return __fdiv_rn(fabsf(d), e);
}

// Per token: s_q[jp] (0 = never nominated: delta == 0), and for the two
// windows sg in {0, 1} (w_min, w_min + 1) the survivors of each bucket in
// s_bl[sg][s_bst[sg][b] .. s_bst[sg][b+1]) ordered by (q desc, jp asc).
// Ends with __syncthreads.
template <int T>
__device__ void rw_race_lists(const RaceArgs& a, int n, int KO, int P,
                              const int* s_oi, const float* s_ddg,
                              float* s_q, int (*s_bl)[T],
                              int (*s_bst)[RW_PMAX + 1]) {
  __shared__ int s_bk[2][T];
  __shared__ int s_cnt[2][RW_PMAX];
  const int t = threadIdx.x;
  const long long wl = rw_window_min(a);
  const unsigned salt0 = rw_salt(a, wl), salt1 = rw_salt(a, wl + 1);
  for (int b = t; b < 2 * P; b += T) s_cnt[b / P][b % P] = 0;
  if (t < KO) {
    const unsigned j = (unsigned)s_oi[t];
    s_q[t] = rw_draw_q(a, n, j, s_ddg[t]);
    s_bk[0][t] = rw_bucket(j, salt0, P);
    s_bk[1][t] = rw_bucket(j, salt1, P);
  }
  __syncthreads();
  int r0 = 0, r1 = 0;
  const bool live = t < KO && s_q[t] > 0.0f;
  if (live) {
    const float qt = s_q[t];
    const int b0 = s_bk[0][t], b1 = s_bk[1][t];
    for (int u = 0; u < KO; u++) {
      const float qu = s_q[u];
      const bool before = qu > qt || (qu == qt && u < t);
      r0 += before && s_bk[0][u] == b0;
      r1 += before && s_bk[1][u] == b1;
    }
    atomicAdd(&s_cnt[0][b0], 1);
    atomicAdd(&s_cnt[1][b1], 1);
  }
  __syncthreads();
  if (t < 2) {
    int acc = 0;
    for (int b = 0; b < P; b++) {
      s_bst[t][b] = acc;
      acc += s_cnt[t][b];
    }
    s_bst[t][P] = acc;
  }
  __syncthreads();
  if (live) {
    s_bl[0][s_bst[0][s_bk[0][t]] + r0] = t;
    s_bl[1][s_bst[1][s_bk[1][t]] + r1] = t;
  }
  __syncthreads();
}

// host: [mode, hseed, bseed, step, R, A] (empty -> legacy)
inline RaceArgs rw_race_args(const std::vector<int64_t>& v, int P) {
  RaceArgs a{0, 0u, 0u, 0, 1, 1};
  if (v.empty() || v[0] == 0) return a;
  TORCH_CHECK(v.size() == 6, "race args: [mode, hseed, bseed, step, R, A]");
  TORCH_CHECK(P >= 1 && P <= RW_PMAX, "race: P must be in [1, 256]");
  a.mode = int(v[0]);
  a.hseed = unsigned(v[1] & 0xffffffffLL);
  a.bseed = unsigned(v[2] & 0xffffffffLL);
  a.step = v[3];
  a.R = int(v[4]);
  a.A = int(v[5]);
  TORCH_CHECK(a.R >= 1 && a.A >= 1 && a.step >= 0, "race: bad schedule");
  if (a.mode == 2)
    TORCH_CHECK((a.A & (a.A - 1)) == 0 && a.R % a.A == 0,
                "race mode 2: batch must be a power of two dividing R");
  return a;
}

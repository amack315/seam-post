// Fused gated-MLP backward walk: dgadj + dvh + tracked evidence + nomination
// in ONE CTA-per-token launch, replacing three Triton launches (_bwd_gate,
// gate_evidence, _nominate) that each re-staged the token and re-walked slots.
//
// The quantity, for every column set, is the same sparse-sparse intersection:
//     acc[i, s] += delta_j * x_hat_i   whenever j = A(i)[s] SURVIVED selection.
// The intersection is tiny (~KO(1+eps) hits per token out of K*(Delta+C)
// slots), so the enumeration strategy is everything:
//
//   term A  forward edges [m, Delta]: edge-major walk (K*Delta slots, binary
//           search each target against the shared survivor list). At Delta<=64
//           this is ~57k register ops/token and not worth outsmarting; it
//           yields dgadj, the LIVE columns' evidence (adj_track[:, :D] mirrors
//           adj column-for-column -- see block.py and its init-alignment
//           note), and dvh.
//   term B  shadow evidence [m, D:C]: SURVIVOR-MAJOR. The shadow region of
//           each tracked row is kept SORTED BY TARGET ID (gate_rewire keeps
//           the invariant; rows only change at refresh/admission), so each
//           (active row, survivor) pair is one binary search: K*KO*log(C-D)
//           -- LOGARITHMIC in C, vs the linear K*C edge-major walk this
//           replaces. C=2048 costs ~11% more than C=128 instead of 16x.
//           Duplicate targets within a row are contiguous runs after sorting;
//           the search finds the first and walks the run.
//   term C  nomination: same math as _nominate (Efraimidis-Spirakis A-Res
//           with the same per-observation hash), fused so it reuses the
//           staged delta/x_hat. The top-p_d truncation of |delta| is done
//           in-kernel by rank counting (O(KO^2) register compares, KO=128),
//           replacing the torch.topk pre-pass.
//
// Determinism: dvh is summed per-row by a single owning thread (bitwise
// reproducible, like the Triton version). dgadj/ev/ev2 use fp32 atomicAdd --
// order-nondeterministic in the last bits, the SAME accepted caveat as the
// Triton kernels they replace (recorded in gate_evidence's docstring). The
// reservoir uses atomicMax on packed int64 keys: max is order-free, so
// nomination is bitwise reproducible.

#include <torch/extension.h>
#include <cstdlib>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

namespace {

__device__ __forceinline__ float bto_f32(float x) { return x; }
__device__ __forceinline__ float bto_f32(__nv_bfloat16 x) { return __bfloat162float(x); }

}  // namespace
#include "rw_race.cuh"
#include "tree_sum.cuh"
#include "kpad.cuh"
namespace {

// V2 (alg 1): the live walk records each (row, slot) match in
// shared memory so dvh is a short per-row sum, and the shadow region is
// matched PER SLOT (one lower-bound search of the survivor list per tracked
// shadow slot, all 256 threads) instead of the per-row merge-scan; see
// "V2" below. GB_KD_MAX bounds K * D for it (the host falls back to V1).
#define GB_KD_MAX 1024

template <typename scalar_t, typename gate_t, bool V2, int TB = 256>
__global__ __launch_bounds__(TB) void gate_bwd_kernel(
    const int* __restrict__ idx,        // [N, K] ascending
    const float* __restrict__ val,      // [N, K] fp32
    const scalar_t* __restrict__ gain,  // [m]
    const gate_t* __restrict__ gadj,    // [m, D]
    const int* __restrict__ adj,        // [m, D]
    const int* __restrict__ oi,         // [N, KO] int32 ascending survivors
    const float* __restrict__ ddg,      // [N, KO] fp32 delta
    float* __restrict__ dgadj,          // [m, D] fp32, zero-init, atomics
    float* __restrict__ dvh,            // [N, K] fp32
    const int* __restrict__ adj_track,  // [m, C] or nullptr; [D:C) sorted asc
    float* __restrict__ ev,             // [m, C] or nullptr
    float* __restrict__ ev2,            // [m, C] or nullptr
    const int* __restrict__ filt,       // [m, W] blocked-bloom words or nullptr
    long long* __restrict__ res,        // [m, P] or nullptr
    int K, int KO, int D, int C, int W, int P, int pd, long long seed,
    float eps, int diag_unit, RaceArgs ra) {
  constexpr int T = TB;   // 256 (128: a probe, see launch_bwd)
  __shared__ int s_idx[T];
  __shared__ float s_xhat[T];
  __shared__ float s_red[T];
  __shared__ int s_oi[T];
  __shared__ float s_ddg[T];
  __shared__ int s_sel[T];   // nomination: |delta| rank < pd
  __shared__ int s_selj[T];  // compacted selected-survivor indices
  __shared__ int s_nsel;
  // shared-draw race (ra.mode != 0, rewiring v2): per-row tracked bitmap
  // over the survivor list, the per-survivor draw, per-window bucket lists
  // V2 keeps 4 bitmap words per row (KO <= 127, host-checked) and 1-byte
  // match positions: ~26 KB of shared memory, 8 CTAs per SM (V1: ~31 KB)
  constexpr int TW = V2 ? 4 : RW_NW;
  __shared__ unsigned s_trk[T * TW];
  __shared__ float s_q[T];
  __shared__ int s_bl[2][T];
  __shared__ int s_bst[2][RW_PMAX + 1];
  __shared__ unsigned char s_sig[T];
  __shared__ signed char s_hl[V2 ? GB_KD_MAX : 1];   // V2: live match / -1
  __shared__ float s_gw[V2 ? GB_KD_MAX : 1];   // V2: its gate weight
  const bool race = res != nullptr && ra.mode != 0;

  const int n = blockIdx.x;
  const int t = threadIdx.x;

  // ---- stage the token ----------------------------------------------------
  float v = 0.0f;
  if (t < K) {
    s_idx[t] = idx[size_t(n) * K + t];
    v = val[size_t(n) * K + t];
  }
  s_red[t] = v * v;
  if (t < KO) {
    s_oi[t] = oi[size_t(n) * KO + t];
    s_ddg[t] = ddg[size_t(n) * KO + t];
  }
  const float r = 1.0f / sqrtf(fmaxf(tree_sum_exact<T>(s_red) / K, 1e-30f)
                               + eps);
  __syncthreads();
  if (t < K) s_xhat[t] = v * r * bto_f32(gain[s_idx[t]]);
  if (!race && res != nullptr && t < KO) {
    // rank of |delta_t| among the KO survivors, ties by lower index first --
    // the same selection torch.topk made for the old pre-truncation
    const float at = fabsf(s_ddg[t]);
    int cnt = 0;
    for (int q = 0; q < KO; q++) {
      const float aq = fabsf(s_ddg[q]);
      cnt += (aq > at) || (aq == at && q < t);
    }
    s_sel[t] = cnt < pd;
  }
  // compact the selected survivors: term C previously walked
  // ALL K*KO slots and `continue`d on 15/16 of them — the masked iterations,
  // not the observation math, were the bulk of its 16.6 ms/layer (the
  // "MATH-bound" note below mismeasured that split). Visit order changes;
  // the result does not (keys are order-free functions of (kp, j, seed, n)
  // and the reservoir merge is atomicMax) — bitwise-identical reservoirs.
  if (t == 0) s_nsel = 0;
  __syncthreads();
  if (!race && res != nullptr && t < KO && s_sel[t]) {
    const int q = atomicAdd(&s_nsel, 1);
    s_selj[q] = t;
  }
  __syncthreads();
#ifndef GB_NO_LISTS
  if (race) {
    // shared-draw race, part 1 (rw_race.cuh): per-survivor draws and the
    // two windows' bucket lists, built BEFORE the walks so the per-row
    // part runs in each row's owner thread right after its merge-scan
    // with no further block barrier
    rw_race_lists<T>(ra, n, KO, P, s_oi, s_ddg, s_q, s_bl, s_bst);
    if (t < K) {
      s_sig[t] = (unsigned char)(rw_window(ra, s_idx[t])
                                 - rw_window_min(ra));
      for (int w = 0; w < TW; w++) s_trk[t * TW + w] = 0u;
    }
  }
#endif  // GB_NO_LISTS

  if constexpr (V2) {
    // ---- V2 -------------------------------------------------------------
    // Measured on captured step-23 inputs of the recipe (N = 8192, K = 128, KO = 64,
    // D = 8, C = 32, P = 24, race on; B200), ms per call: V1 0.52-0.53,
    // V2 0.41 (12.6 -> 9.8 ms per micro-batch at 24 layers). V1's stages
    // (stage-skipping builds, -DGB_NO_*): the per-row merge-scan 0.24 (one
    // thread walking up to CS + KO compare steps with a dependent global
    // load per shadow slot, half the block idle), the race's part 2 0.21,
    // the per-row dvh walk 0.07, term A 0.05, the race lists ~0, the
    // staging ~0.03. V2: shadow 0.125, race part 2 0.19 (unchanged).
    // NEGATIVE RESULTS (same captures): batching GB_U items' global loads
    // per thread before using them (term A, term B, and the reservoir
    // loads of part 2): U = 1 0.417, 2 0.443, 4 0.487, 8 0.558 -- the
    // extra registers cut the CTAs per SM (32 -> 42 / 52 registers) and
    // that costs more than the overlapped loads gain; part 2's atomicMax
    // without the test load (-DGB_RACE2_NOTEST) 0.397 vs 0.409: kept the
    // test (atomics on rows shared by many tokens).
    // Shared memory (same captures): V2's tracked bitmap at 4
    // words per row and 1-byte match positions (KO <= 127) bring the CTA
    // from ~31 to ~26 KB, 7 -> 8 CTAs per SM: 0.400 -> 0.391 ms.
    // NEGATIVE (three step-23 captures): the survivors looked
    // up through a 256-slot shared hash (id << 7 | position, built per
    // token) instead of the binary search: 0.397-0.408 vs 0.386-0.387 ms
    // (the build's barriers and the probe loop's divergence cost more than
    // the six-step search over 64 survivors).
    // The same additions as V1 into the same slots: dvh bit for bit (each
    // row's matches summed by its owner thread in slot order, the same
    // expression); dgadj / ev / ev2 are fp32 atomics in a different
    // arrival order (V1's order is not fixed either); the tracked bitmap
    // (race) holds the same bits, so the reservoirs are bit-identical.
    if (race) __syncthreads();       // the rows' tracked bitmaps are zeroed
#ifndef GB_NO_A
    // term A with the match recorded: (row, slot) -> survivor position
    for (int p = t; p < K * D; p += T) {
      const int kp = p / D, s = p - kp * D;
      const long long i = s_idx[kp];
      const int c = adj[i * D + s];
      int lo = 0, hi = KO - 1;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (s_oi[mid] < c) lo = mid + 1; else hi = mid;
      }
      signed char hl = -1;
      float gw = 0.0f;
      if (s_oi[lo] == c) {
        hl = (signed char)lo;
        gw = (diag_unit && s == 0) ? 0.0f : bto_f32(gadj[i * D + s]);
        if (race) atomicOr(&s_trk[kp * TW + (lo >> 5)], 1u << (lo & 31));
        const float dg = s_ddg[lo];
        const float xs = (diag_unit && s == 0) ? 1.0f : s_xhat[kp];
        atomicAdd(dgadj + i * D + s, dg * xs);
        if (ev != nullptr) {
          const float ce = dg * s_xhat[kp];
          atomicAdd(ev + i * C + s, ce);
          atomicAdd(ev2 + i * C + s, ce * ce);
        }
      }
      s_hl[p] = hl;
      s_gw[p] = gw;
    }
#endif
#ifndef GB_NO_B
    // term B per shadow slot: every slot whose target is a survivor gets
    // the addition the merge-scan gave it (a duplicate target in a row
    // matched the same survivor there too)
    if (ev != nullptr && C > D) {
      const int CS = C - D;
      for (int p = t; p < K * CS; p += T) {
        const int kp = p / CS, a = p - kp * CS;
        const long long i = s_idx[kp];
        const int j = adj_track[i * C + D + a];
        int lo = 0, hi = KO - 1;
        while (lo < hi) {
          const int mid = (lo + hi) >> 1;
          if (s_oi[mid] < j) lo = mid + 1; else hi = mid;
        }
        if (s_oi[lo] == j) {
          if (race)
            atomicOr(&s_trk[kp * TW + (lo >> 5)], 1u << (lo & 31));
          const float dg = s_ddg[lo];
          if (dg != 0.0f) {
            const float ce = dg * s_xhat[kp];
            atomicAdd(ev + i * C + D + a, ce);
            atomicAdd(ev2 + i * C + D + a, ce * ce);
          }
        }
      }
    }
#endif
    __syncthreads();
#ifndef GB_NO_DVH
    if (t < K) {
      float acc = 0.0f;
      for (int s = 0; s < D; s++) {
        const int lo = s_hl[t * D + s];
        if (lo >= 0) acc += s_ddg[lo] * s_gw[t * D + s];
      }
      dvh[size_t(n) * K + t] = acc;
    }
#endif
  } else {
#ifndef GB_NO_A
  // ---- term A: forward edges -> dgadj, live evidence ----------------------
  for (int p = t; p < K * D; p += T) {
    const int kp = p / D, s = p - kp * D;
    const long long i = s_idx[kp];
    const int c = adj[i * D + s];
    int lo = 0, hi = KO - 1;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (s_oi[mid] < c) lo = mid + 1; else hi = mid;
    }
    if (s_oi[lo] == c) {
      const float dg = s_ddg[lo];
      const float xs = (diag_unit && s == 0) ? 1.0f : s_xhat[kp];
      atomicAdd(dgadj + i * D + s, dg * xs);
      if (ev != nullptr) {
        // live-column evidence: adj_track[:, :D] mirrors adj, and evidence
        // always uses the PLAIN x_hat (gate_evidence ran DIAG_UNIT=False)
        const float ce = dg * s_xhat[kp];
        atomicAdd(ev + i * C + s, ce);
        atomicAdd(ev2 + i * C + s, ce * ce);
      }
    }
  }

#endif  // GB_NO_A
#ifndef GB_NO_DVH
  // ---- dvh: one owning thread per input row => bitwise deterministic ------
  if (t < K) {
    const long long i = s_idx[t];
    float acc = 0.0f;
    for (int s = 0; s < D; s++) {
      const int c = adj[i * D + s];
      int lo = 0, hi = KO - 1;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (s_oi[mid] < c) lo = mid + 1; else hi = mid;
      }
      if (s_oi[lo] == c) {
        if (race) s_trk[t * TW + (lo >> 5)] |= 1u << (lo & 31);
        // only FORWARD slots feed dx_hat; the diagonal is excluded under
        // diag_unit because the forward used x=1 there (no x_hat path)
        const float gw = (diag_unit && s == 0) ? 0.0f
                                               : bto_f32(gadj[i * D + s]);
        acc += s_ddg[lo] * gw;
      }
    }
    dvh[size_t(n) * K + t] = acc;
  }

#endif  // GB_NO_DVH
#ifndef GB_NO_B
  // ---- term B: shadow evidence, MERGE-SCAN over sorted rows ---------------
  // (restructured; was survivor-major: K*KO pairs each doing a
  // bloom probe + binary search = ~6 global touches -> ~400 KB/token. Both
  // the shadow region and the survivor list are SORTED ASCENDING, so one
  // thread per input row merge-scans them in (C-D) + KO steps, reading the
  // row's shadow ONCE sequentially (2 cache lines at C=32): ~30x less
  // global traffic, bloom not needed on this path. Additions and their
  // per-slot values are IDENTICAL (dup-target runs advance the shadow
  // pointer while the survivor pointer holds); only the (already
  // atomic-nondeterministic) arrival order changes.
  // Merge-scan is O(CS + KO) per row and wins when the shadow is narrow
  // (CS = 24 at the production C = 32); the survivor-major bloom+search
  // walk is O(KO log CS) per row-share and stays the path for wide-C
  // configs (titration ladders at C ~ 2048).
  if (ev != nullptr && C > D && (C - D) <= 256) {
    if (t < K) {
      const long long i = s_idx[t];
      const int* row = adj_track + i * C + D;
      const int CS = C - D;
      int a = 0, b = 0;
      int av = row[0];
      while (b < KO) {
        const int sv = s_oi[b];
        if (av < sv) {
          if (++a >= CS) break;
          av = row[a];
        } else if (av > sv) {
          b++;
        } else {
          if (race) s_trk[t * TW + (b >> 5)] |= 1u << (b & 31);
          const float dg = s_ddg[b];
          if (dg != 0.0f) {
            const float ce = dg * s_xhat[t];
            atomicAdd(ev + i * C + D + a, ce);
            atomicAdd(ev2 + i * C + D + a, ce * ce);
          }
          // advance the shadow: a duplicate target in the next slot
          // matches the SAME survivor again (runs stay contiguous)
          if (++a >= CS) break;
          av = row[a];
        }
      }
    }
  } else if (ev != nullptr && C > D) {
    const int CS = C - D;
    for (int p = t; p < K * KO; p += T) {
      const int kp = p / KO, jp = p - kp * KO;
      const float dg = s_ddg[jp];
      if (dg == 0.0f) continue;
      const int j = s_oi[jp];
      const long long i = s_idx[kp];
      if (filt != nullptr) {
        const unsigned h0 = (unsigned)j * 0x9E3779B9u;
        const unsigned h = h0 ^ (h0 >> 16);
        const unsigned bits = (1u << (h & 31)) | (1u << ((h >> 5) & 31));
        if (((unsigned)filt[i * W + ((h >> 10) & (W - 1))] & bits) != bits)
          continue;
      }
      const int* row = adj_track + i * C + D;
      int lo = 0, hi = CS - 1;
      while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (row[mid] < j) lo = mid + 1; else hi = mid;
      }
      if (row[lo] == j) {
        const float ce = dg * s_xhat[kp];
        for (int c = lo; c < CS && row[c] == j; c++) {
          atomicAdd(ev + i * C + D + c, ce);
          atomicAdd(ev2 + i * C + D + c, ce * ce);
        }
      }
    }
  }

#endif  // GB_NO_B
  }  // V1
#ifndef GB_NO_RACE2
  // ---- term C' (rewiring v2): shared-draw race, part 2 -----------------
  // Each row's tracked bitmap was written by its owner thread (dvh: live
  // slots; merge-scan: shadow), so ONE barrier makes them visible; then
  // every (row, bucket) pair takes the bucket's best survivor the row does
  // not track. NEGATIVE RESULT: running each row's P buckets
  // serially in its owner thread right after the merge-scan (no barrier)
  // measured 1.36 vs 1.13 ms/call at the recipe shape (N=16384, P=24) --
  // per-thread serial row reads lose to the block-parallel loop.
  if (race) {
    __syncthreads();
    // NEGATIVE RESULTS (step-23 captures, V2 kernel 0.401 ms):
    // a warp per row with a lane per bucket (warp-uniform row loads, no
    // division) 0.445; this loop without its reservoir loads and atomics
    // (-DGB_RACE2_NOGLOBAL) 0.385, so the part's ~0.18 ms is the bucket
    // walk in shared memory, not the reservoir traffic. Of the V2 kernel's
    // 0.387 ms the barrier before this part (waiting for every warp's
    // walks) is ~0.05 and the part itself ~0.11 (a build returning right
    // after the barrier: 0.278); a compile-time P (division by a
    // constant) 0.374. A warp per input row for the WHOLE kernel (its live
    // and shadow slots on the warp's lanes, then its dvh and race offers
    // after a __syncwarp, no block barrier): 0.62 ms, same outputs -- the
    // lanes split between the live and shadow branches and each warp walks
    // 16 rows in sequence.
    for (int p = t; p < K * P; p += T) {
      const int kp = p / P, b = p - kp * P;
      const float xs = s_xhat[kp];
      const float xa = fabsf(xs);
      if (xa == 0.0f) continue;      // zero-valued entry: no evidence
      const int sg = s_sig[kp];
      const unsigned* trk = s_trk + kp * TW;
      for (int c = s_bst[sg][b]; c < s_bst[sg][b + 1]; c++) {
        const int jp = s_bl[sg][c];
        if ((trk[jp >> 5] >> (jp & 31)) & 1u) continue;   // tracked
        const float key = __fmul_rn(xa, s_q[jp]);
        if (key > 0.0f) {
          const long long i = s_idx[kp];
          const long long pack =
              ((long long)__float_as_uint(key) << 31)
              | ((long long)(((s_ddg[jp] < 0.0f) != (xs < 0.0f)) ? 1 : 0)
                 << 30)
              | (long long)s_oi[jp];
#if defined(GB_RACE2_NOGLOBAL)        // bench: the choice without its writes
          if (pack == 0x7fffffffffffffffLL) res[0] = pack;
#elif defined(GB_RACE2_NOTEST)
          atomicMax(reinterpret_cast<unsigned long long*>(res + i * P + b),
                    (unsigned long long)pack);
#else
          if (pack > res[i * P + b])
            atomicMax(reinterpret_cast<unsigned long long*>(res + i * P + b),
                      (unsigned long long)pack);
#endif
        }
        break;                       // the bucket's best untracked survivor
      }
    }
  }

#endif  // GB_NO_RACE2
  // ---- term C: weighted-reservoir nomination (A-Res, _nominate's hash) ----
  if (res != nullptr && !race) {
    const int nsel = s_nsel;
    for (int p = t; p < K * nsel; p += T) {
      const int kp = p / nsel, jp = s_selj[p - kp * nsel];
      const float dg = s_ddg[jp];
      const int j = s_oi[jp];
      const long long i = s_idx[kp];
      const float g = dg * s_xhat[kp];
      const float w = fabsf(g);
      // a weight-0 observation (zero-valued stream entry, or no gradient)
      // is no evidence: its key-0 pack would still beat an EMPTY reservoir
      // slot (pack = target id > 0). Skipped, as sst_nominate does.
      if (w == 0.0f) continue;
      const long long slot0 = (((long long)j * 0x9E3779B1LL) & 0x7FFFFFFFLL)
                              % (long long)P;
      // NEGATIVE RESULT: an exact early-out on the key BOUND
      // (key <= w * 3.36e7, from e >= -log(u_max)) never fires -- A-Res
      // reservoir keys grow like sum(w)/Exp(1), 7 orders above the bound's
      // slack -- and nomination is MATH-bound (the int64 hash), not
      // atomic-bound (test-then-max below changed nothing either). 5.7
      // ms/layer at N=65536 is the observation count itself (K*p_d); cutting
      // it means sampling fewer observations, a statistics change.
      const long long cur = res[i * P + slot0];
      // BITWISE-COMPATIBLE with _nominate: in the Triton kernel `seed` and
      // `n` are i32 scalars, so their products WRAP in int32 before the i64
      // promotion (kb and j are .to(int64) first, so those multiply in i64).
      // Any fixed hash samples correctly; matching Triton's exactly keeps the
      // reservoirs statistically identical (keys differ in the last ulp).
      const int hs = (int)((unsigned)seed * 805459861u);
      const int hn = (int)((unsigned)n * 2097593u);
      long long h = (long long)kp * 2654435761LL + (long long)j * 40503LL
                    + (long long)hs + (long long)hn;
      h = (h ^ (h >> 16)) * 73244475LL;
      h = h ^ (h >> 16);
      // rn intrinsics block fmad contraction, but tl.log and logf still
      // differ in the LAST ULP, so the two implementations' keys are
      // statistically identical yet not bitwise-equal -- near-tie winners can
      // differ between them. Each implementation IS bitwise deterministic
      // run-to-run (max-merge is order-free), which is the property that
      // matters; tests compare reservoirs tie-aware.
      float u = __fadd_rn(__fmul_rn((float)(h % 16777216LL), 5.9604645e-08f),
                          2.9802322e-08f);
      if (u <= 0.0f) u = 1e-7f;   // % of a negative h is negative in C too
      // (__logf tried: -1.6 ms, but its relative error explodes
      // as u -> 1 and breaks the 1e-5 CUDA-vs-Triton key-agreement contract
      // the suite pins. Full logf stays.)
      const float key = __fdiv_rn(w, -logf(u));
      const long long pack =
          ((long long)__float_as_uint(key) << 31)
          | ((long long)(g < 0.0f ? 1 : 0) << 30) | (long long)j;
      if (pack > 0 && pack > cur)
        atomicMax(reinterpret_cast<unsigned long long*>(res + i * P + slot0),
                  (unsigned long long)pack);
    }
  }
}

__global__ __launch_bounds__(256) void filter_build_kernel(
    const int* __restrict__ adj_track, int* __restrict__ filt,
    const long long* __restrict__ rows, int D, int C, int W) {
  __shared__ unsigned s_f[1024];              // W <= 1024 enforced host-side
  const long long r = rows ? rows[blockIdx.x] : (long long)blockIdx.x;
  const int t = threadIdx.x;
  for (int w = t; w < W; w += 256) s_f[w] = 0u;
  __syncthreads();
  for (int c = t; c < C - D; c += 256) {
    const int j = adj_track[r * C + D + c];
    const unsigned h0 = (unsigned)j * 0x9E3779B9u;
    const unsigned h = h0 ^ (h0 >> 16);
    const unsigned bits = (1u << (h & 31)) | (1u << ((h >> 5) & 31));
    atomicOr(&s_f[(h >> 10) & (W - 1)], bits);
  }
  __syncthreads();
  for (int w = t; w < W; w += 256) filt[r * W + w] = (int)s_f[w];
}

template <typename scalar_t, typename gate_t>
void launch_bwd(const at::Tensor& idx, const at::Tensor& val,
                const at::Tensor& gain, const at::Tensor& gadj,
                const at::Tensor& adj, const at::Tensor& oi,
                const at::Tensor& ddg, at::Tensor& dgadj, at::Tensor& dvh,
                const int* adj_track, float* ev, float* ev2, const int* filt,
                long long* res, int K, int KO, int D, int C, int W, int P,
                int pd, int64_t seed, double eps, bool diag_unit,
                RaceArgs ra, bool v2, bool t128) {
  const int N = idx.size(0);
  // t128 (probe only, see the NEGATIVE at its switch): V2 in 128-thread
  // blocks (K, KO <= 128). The same results: the token's rms tree is the
  // 256-thread one with its zero half dropped (the same sums), every other
  // per-thread order only moves atomics.
  auto kern = t128 ? gate_bwd_kernel<scalar_t, gate_t, true, 128>
              : v2 ? gate_bwd_kernel<scalar_t, gate_t, true, 256>
                   : gate_bwd_kernel<scalar_t, gate_t, false, 256>;
  const int thr = t128 ? 128 : 256;
  const size_t dyn = kpad(kern, thr, 0, t128 ? "gate_bwd V2/128"
                                       : v2 ? "gate_bwd V2" : "gate_bwd V1");
  kern<<<N, thr, dyn, at::cuda::getCurrentCUDAStream()>>>(
          idx.data_ptr<int>(), val.data_ptr<float>(),
          reinterpret_cast<const scalar_t*>(gain.data_ptr()),
          reinterpret_cast<const gate_t*>(gadj.data_ptr()),
          adj.data_ptr<int>(), oi.data_ptr<int>(), ddg.data_ptr<float>(),
          dgadj.data_ptr<float>(), dvh.data_ptr<float>(), adj_track, ev, ev2,
          filt, res, K, KO, D, C, W, P, pd, (long long)seed, float(eps),
          diag_unit ? 1 : 0, ra);
  C10_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

std::vector<at::Tensor> gate_bwd(
    at::Tensor idx, at::Tensor val, at::Tensor gain, at::Tensor gadj,
    at::Tensor adj, at::Tensor oi, at::Tensor ddg,
    c10::optional<at::Tensor> adj_track, c10::optional<at::Tensor> ev,
    c10::optional<at::Tensor> ev2, c10::optional<at::Tensor> filt,
    c10::optional<at::Tensor> res, int64_t seed, int64_t p_d, double eps,
    bool diag_unit, std::vector<int64_t> race, int64_t alg,
    c10::optional<at::Tensor> dgadj_out) {
  TORCH_CHECK(idx.is_cuda() && idx.dtype() == at::kInt && idx.dim() == 2);
  TORCH_CHECK(val.dtype() == at::kFloat && val.sizes() == idx.sizes());
  TORCH_CHECK(ddg.dtype() == at::kFloat && ddg.sizes() == oi.sizes());
  for (auto* tt : {&idx, &val, &gain, &gadj, &adj, &oi, &ddg})
    TORCH_CHECK(tt->is_contiguous(), "gate_bwd: inputs must be contiguous");
  const int N = idx.size(0), K = idx.size(1), KO = oi.size(1);
  const int D = adj.size(1);
  TORCH_CHECK(K <= 256 && KO <= 256, "gate_bwd: K, KO must be <= 256");
  int C = 0, W = 0, P = 0;
  const int* tr_p = nullptr;
  float *ev_p = nullptr, *ev2_p = nullptr;
  const int* filt_p = nullptr;
  long long* res_p = nullptr;
  if (adj_track.has_value()) {
    TORCH_CHECK(ev.has_value() && ev2.has_value(),
                "gate_bwd: adj_track needs ev and ev2");
    C = adj_track->size(1);
    TORCH_CHECK(adj_track->is_contiguous() && ev->is_contiguous() &&
                ev2->is_contiguous());
    TORCH_CHECK(ev->sizes() == adj_track->sizes() &&
                ev2->sizes() == adj_track->sizes());
    tr_p = adj_track->data_ptr<int>();
    ev_p = ev->data_ptr<float>();
    ev2_p = ev2->data_ptr<float>();
    if (filt.has_value()) {
      W = filt->size(1);
      TORCH_CHECK(filt->is_contiguous() && (W & (W - 1)) == 0 && W <= 1024,
                  "gate_bwd: filter width must be a power of two <= 1024");
      filt_p = filt->data_ptr<int>();
    }
  }
  if (res.has_value()) {
    TORCH_CHECK(res->is_contiguous() && res->dtype() == at::kLong);
    P = res->size(1);
    res_p = reinterpret_cast<long long*>(res->data_ptr<int64_t>());
  }
  const int pd = std::min<int>(int(p_d), KO);
  const RaceArgs ra = rw_race_args(race, P);
  TORCH_CHECK(ra.mode == 0 || (tr_p != nullptr && C > D && C - D <= 256),
              "gate_bwd race: needs adj_track with 0 < C - D <= 256 (the "
              "merge-scan path builds each row's tracked bitmap)");

  // alg 1 = V2 where it applies (K * D <= GB_KD_MAX; a shadow of at most
  // 256 slots, the width the merge-scan covered), else V1; alg 0 = V1
  const bool v2 = alg == 1 && K * D <= GB_KD_MAX && KO <= 127 &&
                  (tr_p == nullptr || C - D <= 256);
  // 256-thread blocks (the build as committed); 128 only as a probe
  // NEGATIVE (step-23 captures): 128-thread blocks fit 12 per
  // SM (17.5 KB static shared, 36 registers) and read 0.392-0.394 vs
  // 0.385-0.388 ms with 256 (8 blocks, thread-bound). The blocks-per-SM
  // probe (-DKPAD) on the 256 build: 8 -> 7 -> 4 blocks read 0.387 ->
  // 0.402 -> 0.543 ms, so the kernel is only weakly latency-bound at 8.
  // Kept selectable for probes (SEAM_GATE_BWD_T128=1), off by default.
  const bool t128 = v2 && K <= 128 && P <= 128 &&
                    std::getenv("SEAM_GATE_BWD_T128") != nullptr;
  // dgadj_out: the gate table's gradient to add into (a parameter's
  // .grad: the site's direct-accumulation path), else a zeroed buffer
  at::Tensor dgadj;
  if (dgadj_out.has_value()) {
    dgadj = *dgadj_out;
    TORCH_CHECK(dgadj.is_cuda() && dgadj.dtype() == at::kFloat &&
                dgadj.is_contiguous() && dgadj.dim() == 2 &&
                dgadj.size(0) == adj.size(0) && dgadj.size(1) == D,
                "gate_bwd: dgadj_out must be fp32 contiguous [m, D]");
  } else {
    dgadj = at::zeros({adj.size(0), D}, val.options());
  }
  auto dvh = at::empty({N, K}, val.options());

#define DISPATCH_BWD_G(S)                                                     \
  {                                                                           \
    if (gadj.scalar_type() == at::kBFloat16)                                  \
      launch_bwd<S, __nv_bfloat16>(idx, val, gain, gadj, adj, oi, ddg,        \
                                   dgadj, dvh, tr_p, ev_p, ev2_p, filt_p,     \
                                   res_p, K, KO, D, C, W, P, pd, seed, eps,   \
                                   diag_unit, ra, v2, t128);                            \
    else if (gadj.scalar_type() == at::kFloat)                                \
      launch_bwd<S, float>(idx, val, gain, gadj, adj, oi, ddg, dgadj, dvh,    \
                           tr_p, ev_p, ev2_p, filt_p, res_p, K, KO, D, C, W,  \
                           P, pd, seed, eps, diag_unit, ra, v2, t128);            \
    else                                                                      \
      TORCH_CHECK(false, "gate_bwd: gadj must be bf16 or fp32");              \
  }
  if (gain.scalar_type() == at::kBFloat16) {
    DISPATCH_BWD_G(__nv_bfloat16)
  } else if (gain.scalar_type() == at::kFloat) {
    DISPATCH_BWD_G(float)
  } else {
    TORCH_CHECK(false, "gate_bwd: gain must be bf16 or fp32");
  }
#undef DISPATCH_BWD_G
  return {dgadj, dvh};
}

void gate_filter_build(at::Tensor adj_track, at::Tensor filt,
                       c10::optional<at::Tensor> rows, int64_t D) {
  TORCH_CHECK(adj_track.is_cuda() && adj_track.dtype() == at::kInt &&
              adj_track.is_contiguous());
  TORCH_CHECK(filt.dtype() == at::kInt && filt.is_contiguous() &&
              filt.size(0) == adj_track.size(0));
  const int C = adj_track.size(1), W = filt.size(1);
  TORCH_CHECK((W & (W - 1)) == 0 && W <= 1024,
              "filter width must be a power of two <= 1024");
  const long long* rows_p = nullptr;
  long long nr = adj_track.size(0);
  if (rows.has_value()) {
    TORCH_CHECK(rows->dtype() == at::kLong && rows->is_contiguous());
    rows_p = reinterpret_cast<const long long*>(rows->data_ptr<int64_t>());
    nr = rows->numel();
  }
  if (nr == 0) return;
  filter_build_kernel<<<nr, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      adj_track.data_ptr<int>(), filt.data_ptr<int>(), rows_p, int(D), C, W);
  C10_CUDA_CHECK(cudaGetLastError());
}

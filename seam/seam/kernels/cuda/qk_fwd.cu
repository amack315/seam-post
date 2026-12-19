// Fused sparse-QK selection (kv attention): the qk_select primitive.
//
// One CTA per token, adapted from gate_fwd.cu (the proven in-SM
// sparse@sparse+topK pattern -- see its header for the design rationale;
// only the deltas are documented here):
//
//   * TWO payloads ride the sort (float2: the q-side and k-side
//     contributions g_q[i,s]*x_i and g_k[i,s]*x_i share one candidate
//     stream and one radix sort).
//   * segment sums carry two tails.
//   * select+emit run TWICE (once per side) over the register-resident
//     run sums; emit order is ascending feature id, and threshold ties
//     trim by LARGEST feature id = keep smallest = the qk_select packed
//     -key tie rule exactly.
//   * the k side is unit-normalized in-kernel (block reduction of the
//     winners' squares), matching qk_select's clamp_min semantics.
//   * no rms/gain here: the caller passes the already-normalized pool
//     (or stream) coefficients, so the kernel is source-agnostic.
//
// Determinism: fixed summation order per token, no fp32 global atomics.
// NOT bitwise-equal to the torch qk_select on duplicate groups (different
// fixed summation order -> last-ulp differences that can flip EXACT-|sum|
// ties) -- the same accepted divergence class as gate_fwd vs the Triton
// gate paths.
//
// Degenerate rows (fewer distinct candidates than KO -- window-mode pad
// tokens): pad with a repeat of the last real winner at coefficient 0
// (a no-op write; the torch path zero-masks its dead-key picks the same
// way).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

#include <mutex>
#include <vector>

#include "rw_race.cuh"

namespace {

struct Carry2 {
  float tq;
  float tk;
  int has_head;
};

struct Carry2Seg {
  __device__ __forceinline__ Carry2 operator()(const Carry2& a,
                                               const Carry2& b) const {
    Carry2 o;
    o.tq = b.has_head ? b.tq : a.tq + b.tq;
    o.tk = b.has_head ? b.tk : a.tk + b.tk;
    o.has_head = a.has_head | b.has_head;
    return o;
  }
};

__host__ __device__ __forceinline__ size_t align16(size_t x) {
  return (x + 15) & ~size_t(15);
}

template <int THREADS, int ITEMS, int RB>
__global__ __launch_bounds__(THREADS) void qk_fwd_kernel(
    const int* __restrict__ idx,     // [N, K] input feature ids
    const float* __restrict__ xc,    // [N, K] fp32 coefficients
    const int* __restrict__ adj,     // [m, D] tied adjacency
    const float* __restrict__ gq,    // [m, D]
    const float* __restrict__ gk,    // [m, D]
    int* __restrict__ q_ids,         // [N, KO]
    float* __restrict__ q_c,         // [N, KO]
    int* __restrict__ k_ids,         // [N, KO]
    float* __restrict__ k_c,         // [N, KO] unit-normalized
    float* __restrict__ k_norm,      // [N] pre-norm ||v|| (for backward)
    int K, int D, int KO, int mbits) {
  constexpr int U = THREADS * ITEMS;
  using SortT = cub::BlockRadixSort<int, THREADS, ITEMS, float2, RB>;
  using PairScanT = cub::BlockScan<Carry2, THREADS>;
  using IntScanT = cub::BlockScan<int, THREADS>;

  extern __shared__ char smem[];
  size_t off = align16(sizeof(typename SortT::TempStorage));
  auto* sort_temp = reinterpret_cast<typename SortT::TempStorage*>(smem);
  const size_t scan_bytes =
      align16(sizeof(typename PairScanT::TempStorage)) >
              align16(sizeof(typename IntScanT::TempStorage))
          ? align16(sizeof(typename PairScanT::TempStorage))
          : align16(sizeof(typename IntScanT::TempStorage));
  auto* pair_temp = reinterpret_cast<typename PairScanT::TempStorage*>(smem + off);
  auto* int_temp = reinterpret_cast<typename IntScanT::TempStorage*>(smem + off);
  off += scan_bytes;
  int* s_idx = reinterpret_cast<int*>(smem + off);      off = align16(off + size_t(K) * 4);
  float* s_x = reinterpret_cast<float*>(smem + off);    off = align16(off + size_t(K) * 4);
  float* s_red = reinterpret_cast<float*>(smem + off);  off = align16(off + size_t(THREADS) * 4);
  int* s_first = reinterpret_cast<int*>(smem + off);    off = align16(off + size_t(THREADS) * 4);
  int* s_last = reinterpret_cast<int*>(smem + off);     off = align16(off + size_t(THREADS) * 4);
  unsigned* s_hist = reinterpret_cast<unsigned*>(smem + off); off = align16(off + 256 * 4);
  int* s_oi = reinterpret_cast<int*>(smem + off);       off = align16(off + size_t(KO) * 4);
  float* s_og = reinterpret_cast<float*>(smem + off);   off = align16(off + size_t(KO) * 4);
  unsigned* s_bcast = reinterpret_cast<unsigned*>(smem + off);  // [2]

  const int n = blockIdx.x;
  const int t = threadIdx.x;

  if (t < K) {
    s_idx[t] = idx[size_t(n) * K + t];
    s_x[t] = xc[size_t(n) * K + t];
  }
  __syncthreads();

  // ---- generate (striped) + sort ------------------------------------------
  int keys_r[ITEMS];
  float2 vals_r[ITEMS];
#pragma unroll
  for (int j = 0; j < ITEMS; j++) {
    const int slot = j * THREADS + t;
    const int kof = slot / D, sl = slot % D;
    const int i = s_idx[kof];
    const size_t o = size_t(i) * D + sl;
    const float x = s_x[kof];
    keys_r[j] = adj[o];
    vals_r[j] = make_float2(gq[o] * x, gk[o] * x);
  }
  __syncthreads();
  SortT(*sort_temp).Sort(keys_r, vals_r, 0, mbits);

  __syncthreads();
  s_first[t] = keys_r[0];
  s_last[t] = keys_r[ITEMS - 1];
  __syncthreads();
  const int prevk = (t > 0) ? s_last[t - 1] : -1;
  const int nextk = (t < THREADS - 1) ? s_first[t + 1] : -1;

  // ---- two-tail segment sums, in registers --------------------------------
  {
    Carry2 agg;
    agg.tq = 0.0f;
    agg.tk = 0.0f;
    agg.has_head = 0;
#pragma unroll
    for (int j = 0; j < ITEMS; j++) {
      const int pk = (j > 0) ? keys_r[j - 1] : prevk;
      if (keys_r[j] != pk) {
        agg.has_head = 1;
        agg.tq = 0.0f;
        agg.tk = 0.0f;
      }
      agg.tq += vals_r[j].x;
      agg.tk += vals_r[j].y;
    }
    Carry2 carry, ident;
    ident.tq = 0.0f;
    ident.tk = 0.0f;
    ident.has_head = 0;
    PairScanT(*pair_temp).ExclusiveScan(agg, carry, ident, Carry2Seg());
    float rq = carry.tq, rk = carry.tk;
#pragma unroll
    for (int j = 0; j < ITEMS; j++) {
      const int pk = (j > 0) ? keys_r[j - 1] : prevk;
      if (keys_r[j] != pk) {
        rq = 0.0f;
        rk = 0.0f;
      }
      rq += vals_r[j].x;
      rk += vals_r[j].y;
      const int nk = (j < ITEMS - 1) ? keys_r[j + 1] : nextk;
      if (keys_r[j] != nk) vals_r[j] = make_float2(rq, rk);  // the run sums
    }
  }
  __syncthreads();

  // ---- per side: histogram-radix select + emit ----------------------------
  float ksq = 0.0f;  // sum of k winners' squares (side==1)
  for (int side = 0; side < 2; side++) {
    unsigned thr = 0, above = 0;
    for (int level = 0; level < 4; level++) {
      const int shift = 24 - 8 * level;
      // NOT `if (t < 256)`: THREADS=128 here (gate_fwd runs >=256), which
      // left bins 128..255 STALE -- overcounted high bins pushed the
      // threshold one notch up and dropped the KO-th winner (caught by the
      // dense-reference equivalence check)
      for (int b = t; b < 256; b += THREADS) s_hist[b] = 0;
      __syncthreads();
#pragma unroll
      for (int j = 0; j < ITEMS; j++) {
        const int nk = (j < ITEMS - 1) ? keys_r[j + 1] : nextk;
        if (keys_r[j] == nk) continue;
        const float v = side == 0 ? vals_r[j].x : vals_r[j].y;
        const unsigned rk = __float_as_uint(fabsf(v));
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
        const unsigned lane_excl = suf - lane_sum;
        int best = -1;
        unsigned best_excl = 0;
#pragma unroll
        for (int q = 7; q >= 0; q--) {
          const unsigned incl = b8[q] + lane_excl;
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
    // emit ascending; ties past KO trimmed (= largest ids dropped)
    {
      // strictly-above entries always win; only KO - above slots go to
      // threshold ties, smallest ids first (see gate_fwd.cu's emit)
      int win_r[ITEMS], tie_r[ITEMS];
      int ties = 0;
#pragma unroll
      for (int j = 0; j < ITEMS; j++) {
        const int nk = (j < ITEMS - 1) ? keys_r[j + 1] : nextk;
        const float v = side == 0 ? vals_r[j].x : vals_r[j].y;
        const unsigned rk = __float_as_uint(fabsf(v));
        win_r[j] = (keys_r[j] != nk) && (rk > thr);
        tie_r[j] = (keys_r[j] != nk) && (rk == thr);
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
      int base;
      IntScanT(*int_temp).ExclusiveSum(wins, base);
#pragma unroll
      for (int j = 0; j < ITEMS; j++) {
        if (win_r[j]) {
          if (base < KO) {
            s_oi[base] = keys_r[j];
            s_og[base] = side == 0 ? vals_r[j].x : vals_r[j].y;
          }
          base++;
        }
      }
      if (t == THREADS - 1) s_bcast[0] = unsigned(base);
    }
    __syncthreads();
    {
      const int total = int(s_bcast[0]);
      if (total < KO && t < KO && t >= total) {
        s_oi[t] = s_oi[total > 0 ? total - 1 : 0];
        s_og[t] = 0.0f;
      }
    }
    __syncthreads();
    if (side == 0) {
      if (t < KO) {
        q_ids[size_t(n) * KO + t] = s_oi[t];
        q_c[size_t(n) * KO + t] = s_og[t];
      }
    } else {
      // k side: unit-normalize (matches qk_select's clamp_min(_TINY))
      if (t < KO) {
        const float v = s_og[t];
        ksq = v * v;
      }
      s_red[t] = t < KO ? ksq : 0.0f;
      __syncthreads();
      for (int s = THREADS / 2; s > 0; s >>= 1) {
        if (t < s) s_red[t] += s_red[t + s];
        __syncthreads();
      }
      const float nrm = sqrtf(s_red[0]);
      const float scale = 1.0f / fmaxf(nrm, 1e-30f);
      if (t == 0) k_norm[n] = nrm;
      if (t < KO) {
        k_ids[size_t(n) * KO + t] = s_oi[t];
        k_c[size_t(n) * KO + t] = s_og[t] * scale;
      }
    }
    __syncthreads();
  }
}

template <int THREADS, int ITEMS, int RB>
size_t qk_smem_bytes(int K, int KO) {
  using SortT = cub::BlockRadixSort<int, THREADS, ITEMS, float2, RB>;
  using PairScanT = cub::BlockScan<Carry2, THREADS>;
  using IntScanT = cub::BlockScan<int, THREADS>;
  size_t off = align16(sizeof(typename SortT::TempStorage));
  off += std::max(align16(sizeof(typename PairScanT::TempStorage)),
                  align16(sizeof(typename IntScanT::TempStorage)));
  off = align16(off + size_t(K) * 4);
  off = align16(off + size_t(K) * 4);
  off = align16(off + size_t(THREADS) * 4);
  off = align16(off + size_t(THREADS) * 4);
  off = align16(off + size_t(THREADS) * 4);
  off = align16(off + 256 * 4);
  off = align16(off + size_t(KO) * 4);
  off = align16(off + size_t(KO) * 4);
  off += 16;
  return off;
}

template <int THREADS, int ITEMS, int RB>
void qk_launch(const at::Tensor& idx, const at::Tensor& xc,
               const at::Tensor& adj, const at::Tensor& gq,
               const at::Tensor& gk, at::Tensor& q_ids, at::Tensor& q_c,
               at::Tensor& k_ids, at::Tensor& k_c, at::Tensor& k_norm,
               int K, int D, int KO, int mbits) {
  const int N = idx.size(0);
  const size_t smem = qk_smem_bytes<THREADS, ITEMS, RB>(K, KO);
  static std::once_flag flag;
  std::call_once(flag, [&] {
    const size_t cap = qk_smem_bytes<THREADS, ITEMS, RB>(512, 512);
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        qk_fwd_kernel<THREADS, ITEMS, RB>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, int(cap)));
  });
  qk_fwd_kernel<THREADS, ITEMS, RB>
      <<<N, THREADS, smem, at::cuda::getCurrentCUDAStream()>>>(
          idx.data_ptr<int>(), xc.data_ptr<float>(), adj.data_ptr<int>(),
          gq.data_ptr<float>(), gk.data_ptr<float>(), q_ids.data_ptr<int>(),
          q_c.data_ptr<float>(), k_ids.data_ptr<int>(),
          k_c.data_ptr<float>(), k_norm.data_ptr<float>(), K, D, KO, mbits);
  C10_CUDA_CHECK(cudaGetLastError());
}

// ---------------------------------------------------------------------
// Backward: membership routing in-SM. The torch path materialized
// [N, K*D] candidate/coefficient tensors and ran sort + searchsorted +
// gathers + two sort-free atomic index_adds (~2.3 ms/layer); here the
// winners (KO ids + upstream grads per side) sit in SMEM and each
// candidate edge does two linear scans. First-match lookup on duplicate
// winner ids (degenerate pad rows repeat winners at coefficient 0) may
// misattribute those pads' grads onto the real winner -- the same
// accepted class as the torch searchsorted path (see qk_cuda.py).
// dgain scatters are global atomics (rows shared across tokens;
// gradient-only class). d_in is DETERMINISTIC at D == 32: each warp
// owns one candidate row i per pass (c = base + t, D = warp width), so
// the warp-reduced sum has a fixed order and a single writer.
// A-Res nomination hash: BIT-EXACT replica of kernels/gated_mlp._nominate
// (same splitmix-ish mix, same u clamp for triton's signed %, same packing)
// so the fused epilogue's reservoir draws equal the standalone path's and
// atomic_max makes the result order-free => exactly testable.
__device__ inline long long ares_pack(float w, float g, int lane, int jid,
                                      long long seed, int n) {
  long long h = (long long)lane * 2654435761LL + (long long)jid * 40503LL
                + seed * 805459861LL + (long long)n * 2097593LL;
  h = (h ^ (h >> 16)) * 73244475LL;
  h = h ^ (h >> 16);
  long long m24 = h % 16777216LL;                 // may be negative (as in
  float u = float(m24) * 5.9604645e-08f + 2.9802322e-08f;  // the triton ref)
  if (u <= 0.0f) u = 1e-7f;
  float e = -logf(u);
  float key = w / e;
  unsigned int kb;
  memcpy(&kb, &key, 4);
  return ((long long)kb << 31) | ((g < 0.0f ? 1LL : 0LL) << 30)
         | (long long)jid;
}

template <int THREADS, bool EV>
__global__ __launch_bounds__(THREADS) void qk_bwd_kernel(
    const int* __restrict__ idx, const float* __restrict__ xc,
    const int* __restrict__ adj, const float* __restrict__ gq,
    const float* __restrict__ gk, const int* __restrict__ q_ids,
    const int* __restrict__ k_ids, const float* __restrict__ dq,
    const float* __restrict__ dvk, float* __restrict__ d_in,
    float* __restrict__ dgq, float* __restrict__ dgk,
    int K, int D, int KO,
    // EV epilogue (qk rewiring): tracked-evidence + A-Res
    // nomination fused into the same pass -- the standalone-hook version
    // measured +1.4 s/step (384 launches re-reading operands) AND fed the
    // sorted-shadow binary search UNSORTED winner ids (evidence bug, now
    // fixed by the in-SMEM winner sort below). Tied stacks pass identical
    // k/q pointers (atomics sum both sides).
    const int* __restrict__ trk_k, float* __restrict__ ev_k,
    float* __restrict__ ev2_k, long long* __restrict__ res_k,
    const int* __restrict__ trk_q, float* __restrict__ ev_q,
    float* __restrict__ ev2_q, long long* __restrict__ res_q,
    int C, int P, long long seed_k, long long seed_q, RaceArgs rak,
    RaceArgs raq) {
  extern __shared__ float qkb_smem[];
  int* qw = reinterpret_cast<int*>(qkb_smem);          // [KO]
  int* kw = qw + KO;                                   // [KO]
  float* dqs = reinterpret_cast<float*>(kw + KO);      // [KO]
  float* dks = dqs + KO;                               // [KO]
  float* din = dks + KO;                               // [K]
  float* rsh = din + K;                                // [1] token rms scale
  const int n = blockIdx.x;
  const int t = threadIdx.x;
  for (int j = t; j < KO; j += THREADS) {
    qw[j] = q_ids[size_t(n) * KO + j];
    kw[j] = k_ids[size_t(n) * KO + j];
    dqs[j] = dq[size_t(n) * KO + j];
    dks[j] = dvk[size_t(n) * KO + j];
  }
  for (int i = t; i < K; i += THREADS) din[i] = 0.0f;
  // shared-draw race (rewiring v2, rw_race.cuh): per-lane tracked bitmaps
  // over the sorted winner lists, one per side; KO <= 128 -> 4 words
  constexpr int QW = 4;
  __shared__ unsigned s_trk[EV ? 2 * THREADS * QW : 1];
  const bool race = EV && rak.mode != 0;
  if (race)
    for (int w = t; w < 2 * K * QW; w += THREADS) s_trk[w] = 0u;
  __syncthreads();
  if (EV && t == 0) {
    // sort (id, d) pairs ascending by id -- required by the evidence
    // binary search; the gradient scans below are order-independent.
    // KO <= 128: serial insertion sort by one thread, ~KO^2 register ops.
    for (int a = 1; a < KO; a++) {
      int vq = qw[a]; float dqv = dqs[a];
      int b = a - 1;
      for (; b >= 0 && qw[b] > vq; b--) { qw[b + 1] = qw[b]; dqs[b + 1] = dqs[b]; }
      qw[b + 1] = vq; dqs[b + 1] = dqv;
      int vk = kw[a]; float dkv = dks[a];
      b = a - 1;
      for (; b >= 0 && kw[b] > vk; b--) { kw[b + 1] = kw[b]; dks[b + 1] = dks[b]; }
      kw[b + 1] = vk; dks[b + 1] = dkv;
    }
    // pairwise-tree sum in tl.sum's lane order, and IEEE 1/sqrt (NOT
    // rsqrtf): the A-Res keys carry fp32 BITS into the reservoir packing,
    // and the recorded CUDA-vs-Triton key contract is 1e-5 (the __logf
    // revert precedent) -- approximate intrinsics blow it
    float vv[128];
    for (int i = 0; i < K; i++) {
      float v = xc[size_t(n) * K + i];
      vv[i] = v * v;
    }
    for (int s = 1; s < K; s <<= 1)
      for (int i = 0; i + s < K; i += 2 * s) vv[i] += vv[i + s];
    rsh[0] = 1.0f / sqrtf(fmaxf(vv[0] / float(K), 1e-30f));
  }
  __syncthreads();
  const int U = K * D;
  const bool warp_rows = (D == 32);
  for (int c0 = 0; c0 < U; c0 += THREADS) {   // predicated: full warps
    const int c = c0 + t;
    const bool act = c < U;
    const int i = act ? c / D : 0, s = act ? c - (c / D) * D : 0;
    float acc = 0.0f;
    if (act) {
      const int f = idx[size_t(n) * K + i];
      const int id = adj[size_t(f) * D + s];
      float deq = 0.0f, dek = 0.0f;
      for (int j = 0; j < KO; j++)
        if (qw[j] == id) { deq = dqs[j]; break; }
      for (int j = 0; j < KO; j++)
        if (kw[j] == id) { dek = dks[j]; break; }
      if (deq != 0.0f) {
        acc += gq[size_t(f) * D + s] * deq;
        atomicAdd(&dgq[size_t(f) * D + s], xc[size_t(n) * K + i] * deq);
      }
      if (dek != 0.0f) {
        acc += gk[size_t(f) * D + s] * dek;
        atomicAdd(&dgk[size_t(f) * D + s], xc[size_t(n) * K + i] * dek);
      }
    }
    if (warp_rows) {
      for (int off = 16; off; off >>= 1)
        acc += __shfl_down_sync(0xffffffffu, acc, off);
      if ((t & 31) == 0 && act) din[i] += acc;   // one warp owns row i
    } else if (acc != 0.0f) {
      atomicAdd(&din[i], acc);
    }
  }
  __syncthreads();
  for (int i = t; i < K; i += THREADS)
    d_in[size_t(n) * K + i] = din[i];
  if (EV) {
    const float r = rsh[0];
    // ---- tracked evidence: ev[f, slot] += d_win * xhat_i (+ square),
    // over ALL C tracked slots of each active input row, winner matched
    // by binary search over the now-sorted lists (the _bwd_gate spec) ----
    const int UC = K * C;
    for (int c0 = t; c0 < UC; c0 += THREADS) {
      const int i = c0 / C, slot = c0 - (c0 / C) * C;
      const int f = idx[size_t(n) * K + i];
      const float xh = xc[size_t(n) * K + i] * r;
      {
        const int ct = trk_k[size_t(f) * C + slot];
        int lo = 0, w = KO;
        while (w > 1) { int h = w / 2; if (kw[lo + h] <= ct) lo += h; w -= h; }
        if (kw[lo] == ct) {
          if (race) atomicOr(&s_trk[i * QW + (lo >> 5)], 1u << (lo & 31));
          const float contrib = dks[lo] * xh;
          atomicAdd(&ev_k[size_t(f) * C + slot], contrib);
          atomicAdd(&ev2_k[size_t(f) * C + slot], contrib * contrib);
        }
      }
      {
        const int ct = trk_q[size_t(f) * C + slot];
        int lo = 0, w = KO;
        while (w > 1) { int h = w / 2; if (qw[lo + h] <= ct) lo += h; w -= h; }
        if (qw[lo] == ct) {
          if (race)
            atomicOr(&s_trk[(K + i) * QW + (lo >> 5)], 1u << (lo & 31));
          const float contrib = dqs[lo] * xh;
          atomicAdd(&ev_q[size_t(f) * C + slot], contrib);
          atomicAdd(&ev2_q[size_t(f) * C + slot], contrib * contrib);
        }
      }
    }
    if constexpr (EV) {
      if (race) {
        // ---- shared-draw race (rw_race.cuh), K/Q form: P ~ KO here, so a
        // per-bucket pre-reduction saves nothing; every untracked (lane,
        // winner) pair races with priority |x| q_j (q_j drawn ONCE per
        // winner and side) into its window's bucket, test-then-atomicMax.
        // Per (row, bucket) the max over pairs == |x| max_j q_j: the same
        // law as the gate's list form (they differ only on exact key ties).
        __shared__ float s_q[2][THREADS];
        __shared__ unsigned char s_bk[2][2][THREADS];
        __shared__ unsigned char s_sig[THREADS];
        __shared__ float s_xh[THREADS];
        // (s_trk was filled by the evidence loop above)
        const long long wl = rw_window_min(rak);
        for (int c0 = t; c0 < 2 * KO; c0 += THREADS) {
          const int side = c0 / KO, jp = c0 - side * KO;
          const RaceArgs& ra = side ? raq : rak;
          const unsigned j = (unsigned)(side ? qw[jp] : kw[jp]);
          s_q[side][jp] = rw_draw_q(ra, n, j, side ? dqs[jp] : dks[jp]);
          s_bk[side][0][jp] = (unsigned char)rw_bucket(j, rw_salt(ra, wl), P);
          s_bk[side][1][jp] =
              (unsigned char)rw_bucket(j, rw_salt(ra, wl + 1), P);
        }
        for (int i = t; i < K; i += THREADS) {
          s_sig[i] = (unsigned char)(rw_window(rak, idx[size_t(n) * K + i])
                                     - wl);
          s_xh[i] = xc[size_t(n) * K + i] * r;
        }
        __syncthreads();               // + s_trk complete
        const int UR = K * KO;
        for (int c0 = t; c0 < 2 * UR; c0 += THREADS) {
          const int side = c0 / UR;
          const int rem = c0 - side * UR;
          const int i = rem / KO, jp = rem - (rem / KO) * KO;
          const unsigned* trk = s_trk + (side * K + i) * QW;
          if ((trk[jp >> 5] >> (jp & 31)) & 1u) continue;   // tracked
          const float xh = s_xh[i];
          const float key = __fmul_rn(fabsf(xh), s_q[side][jp]);
          if (!(key > 0.0f)) continue;   // zero value / zero gradient
          const float dw = side ? dqs[jp] : dks[jp];
          unsigned int kb;
          memcpy(&kb, &key, 4);
          const long long pk =
              ((long long)kb << 31)
              | ((((dw < 0.0f) != (xh < 0.0f)) ? 1LL : 0LL) << 30)
              | (long long)(side ? qw[jp] : kw[jp]);
          const int f = idx[size_t(n) * K + i];
          long long* slot = (side ? res_q : res_k) + size_t(f) * P
                            + s_bk[side][s_sig[i]][jp];
          if (pk > *slot)
            atomicMax(reinterpret_cast<unsigned long long*>(slot),
                      (unsigned long long)pk);
        }
        return;
      }
    }
    // ---- A-Res nomination over every (input lane, winner) pair ----
    const int UN = K * KO;
    for (int c0 = t; c0 < UN; c0 += THREADS) {
      const int i = c0 / KO, j = c0 - (c0 / KO) * KO;
      const int f = idx[size_t(n) * K + i];
      const float xh = xc[size_t(n) * K + i] * r;
      {
        const float g = dks[j] * xh;
        const long long pk = ares_pack(fabsf(g), g, i, kw[j], seed_k, n);
        // weight-0 observations nominate nothing (see gate_bwd.cu term C)
        if (g != 0.0f && pk > 0)
          atomicMax(reinterpret_cast<unsigned long long*>(
                        &res_k[size_t(f) * P
                               + (int)(((long long)kw[j] * 0x9E3779B1LL
                                        & 0x7FFFFFFFLL) % P)]),
                    (unsigned long long)pk);
      }
      {
        const float g = dqs[j] * xh;
        const long long pk = ares_pack(fabsf(g), g, i, qw[j], seed_q, n);
        if (g != 0.0f && pk > 0)
          atomicMax(reinterpret_cast<unsigned long long*>(
                        &res_q[size_t(f) * P
                               + (int)(((long long)qw[j] * 0x9E3779B1LL
                                        & 0x7FFFFFFFLL) % P)]),
                    (unsigned long long)pk);
      }
    }
  }
}

}  // namespace

void qk_bwd_impl(at::Tensor idx, at::Tensor xc, at::Tensor adj,
                 at::Tensor gq, at::Tensor gk, at::Tensor q_ids,
                 at::Tensor k_ids, at::Tensor dq, at::Tensor dvk,
                 at::Tensor d_in, at::Tensor dgq, at::Tensor dgk) {
  const int N = idx.size(0), K = idx.size(1), D = adj.size(1);
  const int KO = q_ids.size(1);
  TORCH_CHECK(idx.dtype() == at::kInt && xc.dtype() == at::kFloat);
  TORCH_CHECK(q_ids.dtype() == at::kInt && k_ids.dtype() == at::kInt);
  TORCH_CHECK(dq.dtype() == at::kFloat && dvk.dtype() == at::kFloat);
  TORCH_CHECK(d_in.sizes() == idx.sizes());
  constexpr int T = 128;
  const size_t smem = size_t(KO) * 16 + size_t(K) * 4 + 16;
  qk_bwd_kernel<T, false><<<N, T, smem, at::cuda::getCurrentCUDAStream()>>>(
      idx.data_ptr<int>(), xc.data_ptr<float>(), adj.data_ptr<int>(),
      gq.data_ptr<float>(), gk.data_ptr<float>(), q_ids.data_ptr<int>(),
      k_ids.data_ptr<int>(), dq.data_ptr<float>(), dvk.data_ptr<float>(),
      d_in.data_ptr<float>(), dgq.data_ptr<float>(),
      dgk.data_ptr<float>(), K, D, KO,
      nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
      nullptr, 0, 0, 0, 0, RaceArgs{0, 0u, 0u, 0, 1, 1},
      RaceArgs{0, 0u, 0u, 0, 1, 1});
  C10_CUDA_CHECK(cudaGetLastError());
}

void qk_bwd_ev_impl(at::Tensor idx, at::Tensor xc, at::Tensor adj,
                    at::Tensor gq, at::Tensor gk, at::Tensor q_ids,
                    at::Tensor k_ids, at::Tensor dq, at::Tensor dvk,
                    at::Tensor d_in, at::Tensor dgq, at::Tensor dgk,
                    at::Tensor trk_k, at::Tensor ev_k, at::Tensor ev2_k,
                    at::Tensor res_k, at::Tensor trk_q, at::Tensor ev_q,
                    at::Tensor ev2_q, at::Tensor res_q,
                    int64_t seed_k, int64_t seed_q,
                    std::vector<int64_t> race_k,
                    std::vector<int64_t> race_q) {
  const int N = idx.size(0), K = idx.size(1), D = adj.size(1);
  const int KO = q_ids.size(1);
  const int C = trk_k.size(1), P = res_k.size(1);
  TORCH_CHECK(trk_k.dtype() == at::kInt && trk_q.dtype() == at::kInt);
  TORCH_CHECK(ev_k.dtype() == at::kFloat && ev2_k.dtype() == at::kFloat);
  TORCH_CHECK(res_k.dtype() == at::kLong && res_q.dtype() == at::kLong);
  TORCH_CHECK(trk_q.size(1) == C && res_q.size(1) == P);
  const RaceArgs rak = rw_race_args(race_k, P);
  const RaceArgs raq = rw_race_args(race_q, P);
  TORCH_CHECK(rak.mode == raq.mode, "qk race: both sides or neither");
  TORCH_CHECK(rak.mode == 0 || (K <= 128 && KO <= 128 && P <= 256),
              "qk race: K, KO <= 128, P <= 256");
  constexpr int T = 128;
  const size_t smem = size_t(KO) * 16 + size_t(K) * 4 + 16;
  qk_bwd_kernel<T, true><<<N, T, smem, at::cuda::getCurrentCUDAStream()>>>(
      idx.data_ptr<int>(), xc.data_ptr<float>(), adj.data_ptr<int>(),
      gq.data_ptr<float>(), gk.data_ptr<float>(), q_ids.data_ptr<int>(),
      k_ids.data_ptr<int>(), dq.data_ptr<float>(), dvk.data_ptr<float>(),
      d_in.data_ptr<float>(), dgq.data_ptr<float>(),
      dgk.data_ptr<float>(), K, D, KO,
      trk_k.data_ptr<int>(), ev_k.data_ptr<float>(),
      ev2_k.data_ptr<float>(),
      reinterpret_cast<long long*>(res_k.data_ptr<int64_t>()),
      trk_q.data_ptr<int>(), ev_q.data_ptr<float>(),
      ev2_q.data_ptr<float>(),
      reinterpret_cast<long long*>(res_q.data_ptr<int64_t>()),
      C, P, (long long)seed_k, (long long)seed_q, rak, raq);
  C10_CUDA_CHECK(cudaGetLastError());
}

std::vector<at::Tensor> qk_fwd_impl(at::Tensor idx, at::Tensor xc,
                                    at::Tensor adj, at::Tensor gq,
                                    at::Tensor gk, int64_t k_out,
                                    int64_t mbits) {
  TORCH_CHECK(idx.is_cuda() && idx.dtype() == at::kInt && idx.dim() == 2);
  TORCH_CHECK(xc.dtype() == at::kFloat && xc.sizes() == idx.sizes());
  TORCH_CHECK(adj.dtype() == at::kInt && adj.dim() == 2);
  TORCH_CHECK(gq.dtype() == at::kFloat && gq.sizes() == adj.sizes());
  TORCH_CHECK(gk.dtype() == at::kFloat && gk.sizes() == adj.sizes());
  const int N = idx.size(0), K = idx.size(1), D = adj.size(1);
  const int KO = int(k_out);
  const int U = K * D;
  auto opts_i = idx.options();
  auto opts_f = xc.options();
  auto q_ids = at::empty({N, KO}, opts_i);
  auto q_c = at::empty({N, KO}, opts_f);
  auto k_ids = at::empty({N, KO}, opts_i);
  auto k_c = at::empty({N, KO}, opts_f);
  auto k_norm = at::empty({N}, opts_f);
  TORCH_CHECK(KO <= 128, "qk_fwd: KO <= THREADS required");
  if (U == 128) {
    // embed_mode=mono layer 0: pool = embed_win (4) x Delta=32
    qk_launch<128, 1, 4>(idx, xc, adj, gq, gk, q_ids, q_c, k_ids, k_c,
                         k_norm, K, D, KO, int(mbits));
  } else if (U == 256) {
    // small Delta (qk_delta=8): pool=32 x
    // Delta=8. ITEMS=2 keeps the same THREADS=128 block shape.
    qk_launch<128, 2, 4>(idx, xc, adj, gq, gk, q_ids, q_c, k_ids, k_c,
                         k_norm, K, D, KO, int(mbits));
  } else if (U == 512) {
    qk_launch<128, 4, 4>(idx, xc, adj, gq, gk, q_ids, q_c, k_ids, k_c,
                         k_norm, K, D, KO, int(mbits));
  } else if (U == 1024) {
    qk_launch<128, 8, 4>(idx, xc, adj, gq, gk, q_ids, q_c, k_ids, k_c,
                         k_norm, K, D, KO, int(mbits));
  } else if (U == 2048) {
    qk_launch<128, 16, 4>(idx, xc, adj, gq, gk, q_ids, q_c, k_ids, k_c,
                          k_norm, K, D, KO, int(mbits));
  } else if (U == 4096) {
    qk_launch<256, 16, 4>(idx, xc, adj, gq, gk, q_ids, q_c, k_ids, k_c,
                          k_norm, K, D, KO, int(mbits));
  } else {
    TORCH_CHECK(false, "qk_fwd: unsupported U = K*D = ", U,
                " (128/256/512/1024/2048/4096)");
  }
  return {q_ids, q_c, k_ids, k_c, k_norm};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("qk_fwd", &qk_fwd_impl, "fused sparse-QK selection forward");
  m.def("qk_bwd", &qk_bwd_impl, "in-SM membership backward");
  // race_k / race_q default to [] (legacy A-Res nomination)
  m.def("qk_bwd_ev", &qk_bwd_ev_impl,
        "membership backward + fused rewiring evidence/nomination epilogue",
        py::arg("idx"), py::arg("xc"), py::arg("adj"), py::arg("gq"),
        py::arg("gk"), py::arg("q_ids"), py::arg("k_ids"), py::arg("dq"),
        py::arg("dvk"), py::arg("d_in"), py::arg("dgq"), py::arg("dgk"),
        py::arg("trk_k"), py::arg("ev_k"), py::arg("ev2_k"),
        py::arg("res_k"), py::arg("trk_q"), py::arg("ev_q"),
        py::arg("ev2_q"), py::arg("res_q"), py::arg("seed_k"),
        py::arg("seed_q"), py::arg("race_k") = std::vector<int64_t>{},
        py::arg("race_q") = std::vector<int64_t>{});
}

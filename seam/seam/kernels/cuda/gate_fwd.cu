// Fused gated-MLP forward aggregation: the sparse@sparse+topK primitive.
//
// One CTA per token. Replaces the U>1024 path of kernels/gated_mlp.py
// (_pass1 keygen + torch.sort + _pass2_prefix + _pass2_sel + residual
// searchsorted) with a single kernel that never touches HBM with a [N, U]
// intermediate:
//
//   generate   (feature, g_ij * x_hat_i) pairs into registers with a STRIPED
//              slot->thread map (item j of thread t is slot j*THREADS + t), so
//              the adj/gadj gathers are coalesced. The register ARRANGEMENT of
//              the sort input is irrelevant -- the sort sorts -- it only fixes
//              the summation order of duplicates (deterministic, see below).
//   sort       cub::BlockRadixSort on the FEATURE BITS ONLY (15-20 of them,
//              end_bit trims the digit passes), fp32 contribution as payload.
//              The int32 (feature<<TAG)|slot packing this replaces ran out of
//              bits at m=2^18 Delta>=64; here the key is the raw feature id and
//              m*Delta is bounded only by shared memory (U <= 16384).
//   aggregate  ENTIRELY IN REGISTERS on the blocked sorted output: per-thread
//              sequential run sums + one block scan of (tailSum, hasHead)
//              carries; cross-thread neighbor keys come from two [THREADS]
//              boundary arrays, not from a U-wide shared round trip. Exact
//              segment sums -- the split path's prefix-difference ~sqrt(U)*eps
//              caveat goes away.
//   select     4-level 8-bit histogram radix over the register-resident gates:
//              the exact threshold (KO-th largest bitcast |gate|) in 4 register
//              walks + shared-atomic histograms, suffix-summed by warp 0 with
//              shuffles (2 syncs/level, vs the 32 block reductions of the
//              bit-serial version, which register-spilled to 210 ms/layer at
//              U=16384 in Triton).
//   emit       win = is_last && (rk > thr || one of the first KO - above
//              ties at rk == thr), positions by block exclusive scan
//              over ascending slots -- so oi comes out ascending by feature and
//              threshold ties trim by LARGEST feature id, matching the Triton
//              kernels' tie-break exactly (same structural argument).
//
// Also computes u = act(W1^T x_hat) (so Triton _pass1 is not needed on this
// path) and the residual (binary search of idx against the ascending survivor
// list -- a group holds at most one diagonal slot because idx is strictly
// ascending, see _pass2_prefix's docstring).
//
// Shared memory is the CUB sort temp plus O(THREADS + K + KO) small arrays --
// nothing U-wide of our own -- so occupancy is register-bound, not smem-bound.
//
// Determinism: fixed summation order per token (the striped generation order),
// no fp32 global atomics: bitwise run-to-run reproducible. NOT bitwise-equal
// to the fused U<=1024 Triton path on duplicate groups (that one sums in
// ascending-slot order; a fixed permutation differs in last-bit rounding),
// which can flip EXACT-|gate| ties against the split path too -- the tie class
// is where all three implementations were already allowed to disagree (see
// tests/test_gated_mlp.py jitter_diag).
//
// A shared-memory hash-table accumulator (nsparse-style) was the faster-on-
// paper aggregation alternative and was rejected for exactly the determinism
// property above: fp32 atomicAdd order varies run to run.

// -DSEAM_POS_SEL (kernels/selmode.py "gate"): the selection ranks by
// max(gate, 0) instead of |gate|; non-positive gates tie at key 0.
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

#include <mutex>

namespace {

__device__ __forceinline__ float to_f32(float x) { return x; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }

struct Carry {
  float tail;    // sum of contributions after the last run head in the chunk
  int has_head;  // does the chunk contain a run head?
};

struct CarrySeg {
  __device__ __forceinline__ Carry operator()(const Carry& a, const Carry& b) const {
    Carry o;
    o.tail = b.has_head ? b.tail : a.tail + b.tail;
    o.has_head = a.has_head | b.has_head;
    return o;
  }
};

__host__ __device__ __forceinline__ size_t align16(size_t x) {
  return (x + 15) & ~size_t(15);
}

template <int THREADS, int ITEMS, int RB, typename scalar_t,
          typename gate_t>
// bench: -DGF_MINB=n asks for n CTAs per SM (a register cap)
// NEGATIVE (step-23 capture): 2 / 3 / 4 -> 0.198 / 0.197 / 0.200 ms (as built 0.186)
// and 6 -> 6 blocks per SM (40 registers) 0.195, 7 -> 8 blocks (32 registers)
// 0.224 (as built: 5 blocks, 48 registers, 0.186; -DKPAD: 5 -> 4 blocks
// 0.186 -> 0.205, weakly latency-bound).
#ifdef GF_MINB
#define GF_MINB_ARG , GF_MINB
#else
#define GF_MINB_ARG
#endif
__global__ __launch_bounds__(THREADS GF_MINB_ARG) void gate_fwd_kernel(
    const int* __restrict__ idx,      // [N, K] ascending
    const float* __restrict__ val,    // [N, K] fp32
    const scalar_t* __restrict__ gain,  // [m]
    const scalar_t* __restrict__ w1,    // [m, H]
    const int* __restrict__ adj,        // [m, D]
    const gate_t* __restrict__ gadj,    // [m, D] (fp32 in the model: the gate
                                        // weights are not cast to bf16)
    float* __restrict__ u_out,        // [N, H] fp32
    int* __restrict__ oi,             // [N, KO] int32 ascending
    float* __restrict__ og,           // [N, KO] fp32
    float* __restrict__ ores,         // [N, KO] fp32
    long long* __restrict__ dbg,      // [N, 8] phase clocks, or nullptr
    int K, int H, int D, int KO, int mbits, float eps, int diag_unit,
    int act) {
  constexpr int U = THREADS * ITEMS;
  using SortT = cub::BlockRadixSort<int, THREADS, ITEMS, float, RB>;
  using PairScanT = cub::BlockScan<Carry, THREADS>;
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
  int* s_idx = reinterpret_cast<int*>(smem + off);       off = align16(off + size_t(K) * 4);
  float* s_val = reinterpret_cast<float*>(smem + off);   off = align16(off + size_t(K) * 4);
  float* s_xhat = reinterpret_cast<float*>(smem + off);  off = align16(off + size_t(K) * 4);
  float* s_red = reinterpret_cast<float*>(smem + off);   off = align16(off + size_t(THREADS) * 4);
  int* s_first = reinterpret_cast<int*>(smem + off);     off = align16(off + size_t(THREADS) * 4);
  int* s_last = reinterpret_cast<int*>(smem + off);      off = align16(off + size_t(THREADS) * 4);
  unsigned* s_hist = reinterpret_cast<unsigned*>(smem + off); off = align16(off + 256 * 4);
  int* s_oi = reinterpret_cast<int*>(smem + off);        off = align16(off + size_t(KO) * 4);
  float* s_og = reinterpret_cast<float*>(smem + off);    off = align16(off + size_t(KO) * 4);
  unsigned* s_bcast = reinterpret_cast<unsigned*>(smem + off);  // [2]: thr, above

  const int n = blockIdx.x;
  const int t = threadIdx.x;
#define PHASE(i) \
  if (dbg != nullptr && t == 0) dbg[size_t(n) * 8 + (i)] = clock64();
  PHASE(0)

  // ---- stream load + rms scale ---------------------------------------------
  if (t < K) {
    s_idx[t] = idx[size_t(n) * K + t];
    float v = val[size_t(n) * K + t];
    s_val[t] = v;
    s_red[t] = v * v;
  } else if (t < THREADS) {
    s_red[t] = 0.0f;
  }
  const float r = 1.0f / sqrtf(fmaxf(tree_sum_exact<THREADS>(s_red) / K,
                                     1e-30f) + eps);
  __syncthreads();
  if (t < K) s_xhat[t] = s_val[t] * r * to_f32(gain[s_idx[t]]);
  __syncthreads();

  // ---- u = act(W1^T x_hat): THREADS/H groups split the K axis --------------
  {
    const int G = THREADS / H;
    const int g = t / H, h = t % H;
    float acc = 0.0f;
    for (int k = g; k < K; k += G)
      acc += s_xhat[k] * to_f32(w1[size_t(s_idx[k]) * H + h]);
    s_red[t] = acc;
    __syncthreads();
    if (t < H) {
      float e = 0.0f;
      for (int gg = 0; gg < G; gg++) e += s_red[gg * H + t];
      float uu = (act == 0)
                     ? e * 0.5f * (1.0f + erff(e * 0.70710678118654752440f))
                     : fmaxf(e, 0.0f);
      u_out[size_t(n) * H + t] = uu;
    }
  }
  PHASE(1)

  // ---- generate (striped global reads) + sort (blocked register output) ----
  int keys_r[ITEMS];
  float vals_r[ITEMS];
#pragma unroll
  for (int j = 0; j < ITEMS; j++) {
    const int slot = j * THREADS + t;  // striped: coalesced adj/gadj gathers
    const int kof = slot / D, sl = slot % D;
    const int i = s_idx[kof];
    const size_t o = size_t(i) * D + sl;
    const float x = (diag_unit && sl == 0) ? 1.0f : s_xhat[kof];
    keys_r[j] = adj[o];
    vals_r[j] = to_f32(gadj[o]) * x;
  }
  __syncthreads();
  PHASE(2)
  SortT(*sort_temp).Sort(keys_r, vals_r, 0, mbits);
  // blocked output: thread t holds sorted slots [t*ITEMS, (t+1)*ITEMS)
  PHASE(3)

  // ---- boundary keys (the only cross-thread state the walks need) ----------
  __syncthreads();  // sort temp free; s_first/s_last are elsewhere anyway
  s_first[t] = keys_r[0];
  s_last[t] = keys_r[ITEMS - 1];
  __syncthreads();
  const int prevk = (t > 0) ? s_last[t - 1] : -1;         // -1: head at slot 0
  const int nextk = (t < THREADS - 1) ? s_first[t + 1] : -1;  // -1: tail at U-1

  // ---- segment sums, in registers ------------------------------------------
  {
    Carry agg;
    agg.tail = 0.0f;
    agg.has_head = 0;
#pragma unroll
    for (int j = 0; j < ITEMS; j++) {
      const int pk = (j > 0) ? keys_r[j - 1] : prevk;
      if (keys_r[j] != pk) {
        agg.has_head = 1;
        agg.tail = 0.0f;
      }
      agg.tail += vals_r[j];
    }
    Carry carry, ident;
    ident.tail = 0.0f;
    ident.has_head = 0;
    PairScanT(*pair_temp).ExclusiveScan(agg, carry, ident, CarrySeg());
    float run = carry.tail;
#pragma unroll
    for (int j = 0; j < ITEMS; j++) {
      const int pk = (j > 0) ? keys_r[j - 1] : prevk;
      if (keys_r[j] != pk) run = 0.0f;
      run += vals_r[j];
      const int nk = (j < ITEMS - 1) ? keys_r[j + 1] : nextk;
      // vals_r becomes THE GATE at each run's last slot; dead elsewhere
      if (keys_r[j] != nk) vals_r[j] = run;
    }
  }
  __syncthreads();  // pair_temp aliases int_temp used in emit
  PHASE(4)

  // ---- select: exact KO-th largest bitcast(|gate|) by 8-bit digits ---------
  // Histograms walk the registers; warp 0 suffix-sums the 256 bins with
  // shuffles (lane L owns bins [8L, 8L+8)).
  unsigned thr = 0, above = 0;
  for (int level = 0; level < 4; level++) {
    const int shift = 24 - 8 * level;
    for (int q = t; q < 256; q += THREADS) s_hist[q] = 0;  // any THREADS
    __syncthreads();
#pragma unroll
    for (int j = 0; j < ITEMS; j++) {
      const int nk = (j < ITEMS - 1) ? keys_r[j + 1] : nextk;
      if (keys_r[j] == nk) continue;  // not a run's last slot
      const unsigned rk = __float_as_uint(SEAM_SELF(vals_r[j]));
      if (level == 0 || (rk >> (shift + 8)) == (thr >> (shift + 8)))
        atomicAdd(&s_hist[(rk >> shift) & 255], 1u);
    }
    __syncthreads();
    if (t < 32) {
      const int lane = t;
      unsigned b8[8];
      unsigned lane_sum = 0;
#pragma unroll
      for (int q = 7; q >= 0; q--) {  // suffix within the lane's 8 bins
        b8[q] = s_hist[lane * 8 + q] + lane_sum;
        lane_sum = b8[q];
      }
      // exclusive suffix of lane sums across the warp
      unsigned suf = lane_sum;
      for (int s = 1; s < 32; s <<= 1) {
        const unsigned o = __shfl_down_sync(0xffffffffu, suf, s);
        if (lane + s < 32) suf += o;
      }
      const unsigned lane_excl = suf - lane_sum;  // sum of bins in lanes > L
      // b_sel = max b with above + suf_incl(b) >= KO (exists: #lasts >= KO)
      int best = -1;
      unsigned best_excl = 0;
#pragma unroll
      for (int q = 7; q >= 0; q--) {
        const unsigned incl = b8[q] + lane_excl;
        if (best < 0 && above + incl >= unsigned(KO)) {
          best = lane * 8 + q;
          best_excl = incl - s_hist[best];  // strictly-above count
        }
      }
      // the winning lane is the HIGHEST lane with a satisfying bin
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
  PHASE(5)

  // ---- emit: ascending slots -> ascending features; trim ties at pos >= KO -
  {
    // strictly-above entries always win; only the KO - above remaining
    // slots go to threshold ties, smallest ids first. (In an earlier version
    // every >= thr entry competed for slots in id order, so when many
    // entries tie AT thr -- e.g. zero gates of zero-valued stream entries
    // -- low-id ties evicted higher-id entries strictly above thr.)
    int win_r[ITEMS], tie_r[ITEMS];
    int ties = 0;
#pragma unroll
    for (int j = 0; j < ITEMS; j++) {
      const int nk = (j < ITEMS - 1) ? keys_r[j + 1] : nextk;
      const unsigned rk = __float_as_uint(SEAM_SELF(vals_r[j]));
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
          s_og[base] = vals_r[j];
        }
        base++;
      }
    }
    // total winners across the block: rows whose idx contains DUPLICATE ids
    // (window-embed pad tokens at sequence starts) have fewer unique
    // candidates than KO, so wins can fall short and s_oi[wins..KO) would be
    // UNINITIALIZED smem -- garbage feature ids that the downstream w2
    // gather dereferences (seen as illegal-access crashes at the CUDA
    // path's first training exposure; stale-but-valid smem hid it for ~45
    // steps). Pad with a repeat of the last real winner at gate 0: no OOB,
    // zero forward contribution; the residual/backward misattribution this
    // allows is confined to the degenerate pad rows themselves.
    if (t == THREADS - 1) s_bcast[0] = unsigned(base);
  }
  __syncthreads();
  {
    const int total = int(s_bcast[0]);
    if (total < KO && t < KO && t >= total) {
      s_oi[t] = s_oi[total - 1];
      s_og[t] = 0.0f;
    }
  }
  __syncthreads();

  if (t < KO) {
    oi[size_t(n) * KO + t] = s_oi[t];
    og[size_t(n) * KO + t] = s_og[t];
    ores[size_t(n) * KO + t] = 0.0f;
  }
  __syncthreads();
  // residual: input k's value lands on the slot holding feature idx[k], if any
  if (t < K) {
    const int x = s_idx[t];
    int lo = 0, hi = KO - 1;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (s_oi[mid] < x) lo = mid + 1; else hi = mid;
    }
    if (s_oi[lo] == x) ores[size_t(n) * KO + lo] = s_val[t];
  }
  __syncthreads();
  PHASE(6)
#undef PHASE
}

template <int THREADS, int ITEMS, int RB, typename scalar_t>
size_t smem_bytes(int K, int KO) {
  using SortT = cub::BlockRadixSort<int, THREADS, ITEMS, float, RB>;
  using PairScanT = cub::BlockScan<Carry, THREADS>;
  using IntScanT = cub::BlockScan<int, THREADS>;
  size_t off = align16(sizeof(typename SortT::TempStorage));
  off += std::max(align16(sizeof(typename PairScanT::TempStorage)),
                  align16(sizeof(typename IntScanT::TempStorage)));
  off = align16(off + size_t(K) * 4);        // s_idx
  off = align16(off + size_t(K) * 4);        // s_val
  off = align16(off + size_t(K) * 4);        // s_xhat
  off = align16(off + size_t(THREADS) * 4);  // s_red
  off = align16(off + size_t(THREADS) * 4);  // s_first
  off = align16(off + size_t(THREADS) * 4);  // s_last
  off = align16(off + 256 * 4);              // s_hist
  off = align16(off + size_t(KO) * 4);       // s_oi
  off = align16(off + size_t(KO) * 4);       // s_og
  off += 16;                                 // s_bcast
  return off;
}

template <int THREADS, int ITEMS, int RB, typename scalar_t,
          typename gate_t>
void launch(const at::Tensor& idx, const at::Tensor& val,
            const at::Tensor& gain, const at::Tensor& w1,
            const at::Tensor& adj, const at::Tensor& gadj, at::Tensor& u,
            at::Tensor& oi, at::Tensor& og, at::Tensor& ores,
            long long* dbg, int K, int H, int D, int KO, int mbits, double eps,
            bool diag_unit, int act) {
  const int N = idx.size(0);
  const size_t smem = smem_bytes<THREADS, ITEMS, RB, scalar_t>(K, KO);
  static std::once_flag flag;
  std::call_once(flag, [&] {
    // K/KO only nudge the tail; reserve for the largest supported (K=KO=512)
    const size_t cap = smem_bytes<THREADS, ITEMS, RB, scalar_t>(512, 512);
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        gate_fwd_kernel<THREADS, ITEMS, RB, scalar_t, gate_t>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, int(cap)));
  });
  const size_t smem_k = kpad(gate_fwd_kernel<THREADS, ITEMS, RB, scalar_t,
                                              gate_t>, THREADS, smem,
                             "gate_fwd");
  gate_fwd_kernel<THREADS, ITEMS, RB, scalar_t, gate_t>
      <<<N, THREADS, smem_k, at::cuda::getCurrentCUDAStream()>>>(
          idx.data_ptr<int>(), val.data_ptr<float>(),
          reinterpret_cast<const scalar_t*>(gain.data_ptr()),
          reinterpret_cast<const scalar_t*>(w1.data_ptr()),
          adj.data_ptr<int>(),
          reinterpret_cast<const gate_t*>(gadj.data_ptr()),
          u.data_ptr<float>(), oi.data_ptr<int>(), og.data_ptr<float>(),
          ores.data_ptr<float>(), dbg, K, H, D, KO, mbits, float(eps),
          diag_unit ? 1 : 0, act);
  C10_CUDA_CHECK(cudaGetLastError());
}

}  // namespace

std::vector<at::Tensor> gate_fwd_impl(at::Tensor idx, at::Tensor val,
                                      at::Tensor gain, at::Tensor w1,
                                      at::Tensor adj, at::Tensor gadj,
                                      double eps, bool diag_unit, int64_t act,
                                      int64_t k_out, bool profile) {
  TORCH_CHECK(idx.is_cuda() && idx.dtype() == at::kInt && idx.dim() == 2);
  TORCH_CHECK(val.dtype() == at::kFloat && val.sizes() == idx.sizes());
  TORCH_CHECK(adj.dtype() == at::kInt && adj.dim() == 2);
  for (auto* tt : {&idx, &val, &gain, &w1, &adj, &gadj})
    TORCH_CHECK(tt->is_contiguous(), "gate_fwd: all inputs must be contiguous");
  TORCH_CHECK(gain.scalar_type() == w1.scalar_type(),
              "gate_fwd: gain and w1 dtypes must match");
  const int N = idx.size(0), K = idx.size(1);
  const int m = w1.size(0), H = w1.size(1), D = adj.size(1);
  const int KO = int(k_out);
  const int U = K * D;
  TORCH_CHECK((K & (K - 1)) == 0 && (H & (H - 1)) == 0 && (D & (D - 1)) == 0);
  TORCH_CHECK(KO <= K && KO <= 512, "gate_fwd: k_out must be <= K and <= 512");
  // H = 512: the only H-coupled stage is the
  // u = act(W1^T x_hat) reduction, which handles H == THREADS as the G = 1
  // degenerate group split — so H > 256 just needs a 512-thread dispatch
  // (U = 1024 gets a (512, 2) variant below; U >= 2048 was already 512-wide).
  TORCH_CHECK(K <= 512 && H <= 512, "gate_fwd: K <= 512, H <= 512");
  int mbits = 1;
  while ((1 << mbits) < m) mbits++;

  auto fopt = val.options();
  auto u = at::empty({N, H}, fopt);
  auto oi = at::empty({N, KO}, idx.options());
  auto og = at::empty({N, KO}, fopt);
  auto ores = at::empty({N, KO}, fopt);
  at::Tensor dbg_t;
  long long* dbg = nullptr;
  if (profile) {
    dbg_t = at::zeros({N, 8}, idx.options().dtype(at::kLong));
    dbg = reinterpret_cast<long long*>(dbg_t.data_ptr<int64_t>());
  }

#define DISPATCH_G(T, I, RB, S)                                               \
  {                                                                           \
    if (gadj.scalar_type() == at::kBFloat16)                                  \
      launch<T, I, RB, S, __nv_bfloat16>(idx, val, gain, w1, adj, gadj, u,    \
                                         oi, og, ores, dbg, K, H, D, KO,      \
                                         mbits, eps, diag_unit, int(act));    \
    else if (gadj.scalar_type() == at::kFloat)                                \
      launch<T, I, RB, S, float>(idx, val, gain, w1, adj, gadj, u, oi, og,    \
                                 ores, dbg, K, H, D, KO, mbits, eps,          \
                                 diag_unit, int(act));                        \
    else                                                                      \
      TORCH_CHECK(false, "gate_fwd: gadj must be bf16 or fp32");              \
  }
#define DISPATCH_U(T, I, RB)                                                  \
  {                                                                           \
    TORCH_CHECK(K <= T && H <= T && (T % H) == 0);                            \
    if (gain.scalar_type() == at::kBFloat16)                                  \
      DISPATCH_G(T, I, RB, __nv_bfloat16)                                     \
    else if (gain.scalar_type() == at::kFloat)                                \
      DISPATCH_G(T, I, RB, float)                                             \
    else                                                                      \
      TORCH_CHECK(false, "gate_fwd: params must be bf16 or fp32");            \
  }

  // RADIX_BITS=5: swept 4/5/6 on B200 -- 5 wins at every U (3 passes for
  // mbits<=15 with a 32 KB rank buffer; 6 halves neither and its 64 KB rank
  // storage costs occupancy). 1024-thread variants measured 15-20% WORSE at
  // U>=8192 (the sort likes items-per-thread over block width here).
  // U = 256 / 512 (K = 32 / 64 at mlp_delta 8; small-scale runs): the
  // same kernel at a 128-thread block, 2 / 4 items per thread.
  switch (U) {
    case 256:   DISPATCH_U(128, 2, 5);  break;
    case 512:   DISPATCH_U(128, 4, 5);  break;
    case 1024:
      if (H > 256) { DISPATCH_U(512, 2, 5); }
      else         { DISPATCH_U(256, 4, 5); }
      break;
    case 2048:  DISPATCH_U(512, 4, 5);  break;
    case 4096:  DISPATCH_U(512, 8, 5);  break;
    case 8192:  DISPATCH_U(512, 16, 5); break;
    case 16384: DISPATCH_U(512, 32, 5); break;
    default:
      TORCH_CHECK(false, "gate_fwd: U=K*D must be one of "
                  "{256, 512, 1024, 2048, 4096, 8192, 16384}, got ", U);
  }
#undef DISPATCH_U
#undef DISPATCH_G
  if (profile) return {u, oi, og, ores, dbg_t};
  return {u, oi, og, ores};
}

std::vector<at::Tensor> gate_fwd(at::Tensor idx, at::Tensor val,
                                 at::Tensor gain, at::Tensor w1,
                                 at::Tensor adj, at::Tensor gadj, double eps,
                                 bool diag_unit, int64_t act, int64_t k_out) {
  return gate_fwd_impl(idx, val, gain, w1, adj, gadj, eps, diag_unit, act,
                       k_out, false);
}

std::vector<at::Tensor> gate_fwd_prof(at::Tensor idx, at::Tensor val,
                                      at::Tensor gain, at::Tensor w1,
                                      at::Tensor adj, at::Tensor gadj,
                                      double eps, bool diag_unit, int64_t act,
                                      int64_t k_out) {
  return gate_fwd_impl(idx, val, gain, w1, adj, gadj, eps, diag_unit, act,
                       k_out, true);
}

// defined in gate_bwd.cu, bound here (one PYBIND11_MODULE per extension)
std::vector<at::Tensor> gate_bwd(
    at::Tensor idx, at::Tensor val, at::Tensor gain, at::Tensor gadj,
    at::Tensor adj, at::Tensor oi, at::Tensor ddg,
    c10::optional<at::Tensor> adj_track, c10::optional<at::Tensor> ev,
    c10::optional<at::Tensor> ev2, c10::optional<at::Tensor> filt,
    c10::optional<at::Tensor> res, int64_t seed, int64_t p_d, double eps,
    bool diag_unit, std::vector<int64_t> race, int64_t alg,
    c10::optional<at::Tensor> dgadj_out);
void gate_filter_build(at::Tensor adj_track, at::Tensor filt,
                       c10::optional<at::Tensor> rows, int64_t D);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("gate_fwd", &gate_fwd,
        "Fused gated-MLP forward aggregation (u, oi, og, ores)");
  m.def("gate_fwd_prof", &gate_fwd_prof,
        "gate_fwd + [N, 8] per-phase clock64 timestamps");
  m.def("gate_bwd", &gate_bwd,
        "Fused backward walk: (dgadj, dvh) + tracked evidence + nomination",
        py::arg("idx"), py::arg("val"), py::arg("gain"), py::arg("gadj"),
        py::arg("adj"), py::arg("oi"), py::arg("ddg"), py::arg("adj_track"),
        py::arg("ev"), py::arg("ev2"), py::arg("filt"), py::arg("res"),
        py::arg("seed"), py::arg("p_d"), py::arg("eps"),
        py::arg("diag_unit"), py::arg("race") = std::vector<int64_t>{},
        py::arg("alg") = 1, py::arg("dgadj_out") = py::none());
  m.def("gate_filter_build", &gate_filter_build,
        "(Re)build blocked-bloom filter rows from adj_track's shadow region");
}

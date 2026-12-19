// Positional heads (heads.positional, the deduplicated form) fused per
// token: one CTA per (b, t).
//
// Forward, for token t: the window entries (k, s), k < Kp, s < S, are core
// feature pid[b, t-1-s, k] with value pv[b, t-1-s, k] (positions before the
// sequence start: position 0's ids with value 0). Entries are sorted by
// feature id in shared memory (cub::BlockRadixSort on the id bits only),
// equal ids form runs, and each run r gets u(r, h) = sum over its entries of
// v * W_pos[h, s] (fp32, entries in sorted order, rounded once to the value
// dtype). Candidate c = r * n_h + h has key |u| (bf16-rounded under key16);
// runs at ids >= m_head and unused run slots have key -1 (taken only when
// fewer than k_out are valid; their value is 0). The top k_out candidates
// (seam_topk::block_topk; ties to the lowest c) are emitted sorted by packed
// id m_core + h * m_head + id % m_head, with the candidate index (osel) the
// backward needs.
// With a value map (pos_fwd_vm, cfg.head_vmap) candidate (r, h) is valid
// where sigma_h(id) >= 0 and is emitted at m_core + h * m_head +
// sigma_h(id): one int32 lookup per (run, head), the rest unchanged (the
// backward works on candidate indices and needs no map).
//
// Cost (H200, B = 16, T = 1024, Kp = S = 32, n_h = 8, k_out = 64; bf16):
// forward 0.94 ms (at 3 CTAs per SM it was 1.15 = window load + sort +
// runs 0.35, run sums and keys 0.21, top-k 0.48, emission 0.11); backward
// 0.46 (no sort: the forward saves each entry's run). Shared memory (~54
// KB, 32 KB of it the key array) bounds the CTAs per SM: selecting from
// registers would free the key array (not done).
//
// This is heads.positional's dedupe path with the sort, the [Kp*S, n_h]
// scatter-add, the zero fill and the top-k in one kernel; the torch path
// sums each run in the value dtype by atomics, this one in fp32 in a fixed
// order (closer to the fp64 oracle; deterministic).
//
// Backward: from the forward's saved runs (entry -> run, int16) and the
// selected candidates (-1: an invalid pick, no gradient), the gradients are
// placed in a [runs, n_h] table, and per entry
// dv = sum_h du(r, h) W_pos[h, s]; per token the W_pos partials
// sum_k du(r(k, s), h) v(k, s) in a fixed k order (summed over tokens by
// the caller). pos_fold maps the per-token entry gradients back to
// positions: dpv[b, p, k] = sum_s dwv[b, p + 1 + s, k, s].
// (Storing dwv offset-major [s][k] so the fold's lanes read consecutive k:
// pos_bwd + fold 0.159 -> 0.166 ms per call, the scattered writes cost
// more than the fold saved. Not taken.)
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

#include "topk_select.cuh"

namespace {

constexpr int THREADS = 256;
constexpr int ITEMS = 4;
#ifndef POS_BITONIC
#define POS_BITONIC 1       // the window sort as a bitonic network (below)
#endif
constexpr int EMAX = THREADS * ITEMS;   // Kp * S <= 1024
constexpr int NHMAX = 8;                // the run walks read W_pos
                                        // as two float4 per offset
constexpr int WPMAX = 512;              // n_h * S
constexpr int KMAX = 256;               // k_out

// Run walks: the values are kept in sorted order and W_pos
// transposed to [S, NHMAX], so a run's walk reads its values contiguously
// (no entry -> value indirection) and each offset's 8 head weights as two
// float4 loads instead of 8 scalar loads: 0.538 -> 0.432 ms per call on the
// real-text capture, bit-identical (the
// same products summed in the same order). Stage cuts there: build_runs
// ~0.16, the key pass's walk 0.17 before / ~0.06 after. NEGATIVES: 128-bit
// key stores (0.529, -2%); the window loaded coalesced (k fastest) through
// a padded [s][k] staging buffer: no gain (0.434).
// The block sort's radix width (5 bits): 4 / 6 / 7 / 8 gave 0.436 / 0.437 /
// 0.713 / 1.385 ms (same output); q_fwd 0.346 / 0.428 / 0.749 / 1.481
// against 0.349 at 5.
// TOPK_REFINE: above this many candidates block_topk tightens its threshold
// to the k-th key's exact 16-bit prefix before ranking (the selection is
// the same under every setting; -DTOPK_REFINE=0 is the reference build).
// block_topk bounds the candidates by the k-th largest of the threads'
// slice maxima, and a thread's slice here is its own runs with all n_h
// heads of each, keys that are large together, so the bound is loose: on a
// real-text capture (24 layers, step 25, 8,192 tokens; 8,192 keys, k = 64)
// 158 candidates at the median (198 mean; more than the ranking's 256 in
// 1.5% of tokens), whose two O(candidates^2) ranking passes cost 0.13 of the
// kernel's 0.65 ms. Refined: 64 at the median (max 70), kernel 0.538 ms;
// thresholds 64 / 96 / 128 gave 0.538 / 0.538 / 0.542.
// Negative: taking a run's heads apart instead (slice maxima re-read from
// shared memory over slices rotated by 29 runs per head, the query
// kernel's fix, which is free there because its maxima loop reads shared
// memory anyway) collects 72 candidates but costs a barrier and 32 loads
// per thread: 0.580 ms, with or without the refinement.
#ifndef TOPK_REFINE
#define TOPK_REFINE 96
#endif

using Sort = cub::BlockRadixSort<unsigned, THREADS, ITEMS, short, 5>;
using Scan = cub::BlockScan<int, THREADS>;

__device__ __forceinline__ float tof(float x) { return x; }
__device__ __forceinline__ float tof(__nv_bfloat16 x) {
  return __bfloat162float(x);
}
template <typename T> __device__ __forceinline__ float roundT(float x);
template <> __device__ __forceinline__ float roundT<float>(float x) {
  return x;
}
template <> __device__ __forceinline__ float roundT<__nv_bfloat16>(float x) {
  return __bfloat162float(__float2bfloat16(x));
}
template <typename T> __device__ __forceinline__ T fromf(float x);
template <> __device__ __forceinline__ float fromf<float>(float x) {
  return x;
}
template <> __device__ __forceinline__ __nv_bfloat16 fromf<__nv_bfloat16>(
    float x) {
  return __float2bfloat16(x);
}

struct Runs {
  unsigned skey[EMAX];   // sorted ids
  short sent[EMAX];      // sorted position -> entry e = k * S + s
  short rof[EMAX];       // entry -> run
  short rstart[EMAX + 1];  // int16, and spk in the dynamic buffer: 4 CTAs
                           // per SM instead of 3, forward 1.15 -> 0.94 ms
  float wvs[EMAX];       // entry values, in SORTED order after build_runs
  __align__(16) float wp[WPMAX];   // W_pos transposed: [S, NHMAX]
  int nr;
};

// An ascending bitonic sort of the block's 1,024 keys (thread t holds
// positions 4t .. 4t+3): strides 1 and 2 inside a thread, 4 .. 64 by warp
// shuffles, 128 .. 512 through shared memory (6 of the 55 steps). With the
// keys unique (id << 10 | entry) the result is THE sorted order, i.e. the
// stable radix sort's by id with equal ids in entry order.
__device__ __forceinline__ void bitonic1024(unsigned (&k)[ITEMS],
                                            unsigned* sm) {
  static_assert(ITEMS == 4 && THREADS == 256, "1,024 keys");
  const int tid = threadIdx.x;
#pragma unroll
  for (int stage = 1; stage <= 10; stage++) {
#pragma unroll
    for (int jj = stage - 1; jj >= 0; jj--) {
      const int s = 1 << jj;
      if (s >= 128) {
#pragma unroll
        for (int j = 0; j < 4; j++) sm[tid * 4 + j] = k[j];
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int p = tid * 4 + j;
          const unsigned o = sm[p ^ s];
          const bool lower = (p & s) == 0;
          const bool asc = ((p >> stage) & 1) == 0;
          k[j] = (lower == asc) ? min(k[j], o) : max(k[j], o);
        }
        __syncthreads();
      } else if (s >= 4) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const int p = tid * 4 + j;
          const unsigned o = __shfl_xor_sync(0xffffffffu, k[j], s >> 2);
          const bool lower = (p & s) == 0;
          const bool asc = ((p >> stage) & 1) == 0;
          k[j] = (lower == asc) ? min(k[j], o) : max(k[j], o);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          if ((j & s) == 0) {
            const int q = j | s;
            const bool asc = (((tid * 4 + j) >> stage) & 1) == 0;
            const unsigned a = k[j], c = k[q];
            if ((a > c) == asc) {
              k[j] = c;
              k[q] = a;
            }
          }
        }
      }
    }
  }
}

// Load the window, sort by id, find the runs. Every thread calls it; ends
// with a __syncthreads. tmp: the dynamic buffer (sort temp storage).
template <typename T>
__device__ void build_runs(const int* __restrict__ pid,
                           const T* __restrict__ pv,
                           const float* __restrict__ wpos, int b, int t,
                           int T_, int Kp, int S, int NH, int end_bit,
                           Runs& R, typename Sort::TempStorage& tmp,
                           typename Scan::TempStorage& stmp) {
  const int tid = threadIdx.x;
  const int E = Kp * S;
  for (int i = tid; i < NHMAX * S; i += THREADS) {
    const int s = i / NHMAX, h = i % NHMAX;
    // W_pos rounded to the value dtype here (the caller's
    // w_pos.to(pv.dtype).float(); idempotent on rounded input)
    R.wp[i] = h < NH ? roundT<T>(wpos[h * S + s]) : 0.0f;
  }
  const unsigned sentinel = (1u << end_bit) - 1u;
  unsigned keys[ITEMS];
  short vals[ITEMS];
#pragma unroll
  for (int j = 0; j < ITEMS; j++) {
    const int e = tid * ITEMS + j;
    if (e < E) {
      const int k = e / S, s = e % S;
      const int pos = t - 1 - s;
      const int p = pos < 0 ? 0 : pos;
      const size_t a = (size_t(b) * T_ + p) * Kp + k;
      keys[j] = unsigned(pid[a]);
      R.wvs[e] = pos < 0 ? 0.0f : tof(pv[a]);
    } else {
      keys[j] = sentinel;
    }
    vals[j] = short(e);
  }
#if POS_BITONIC
  if (end_bit <= 22) {
    // (id, entry) as one unique 32-bit key: the radix sort's result
    // (stable by id) bit for bit; 4 radix passes cost ~0.095 of the
    // kernel's 0.342 ms on the capture
    unsigned ck[ITEMS];
#pragma unroll
    for (int j = 0; j < ITEMS; j++)
      ck[j] = (keys[j] << 10) | unsigned(tid * ITEMS + j);
    __syncthreads();                  // tmp may still be read (nothing yet)
    bitonic1024(ck, reinterpret_cast<unsigned*>(&tmp));
#pragma unroll
    for (int j = 0; j < ITEMS; j++) {
      keys[j] = ck[j] >> 10;
      vals[j] = short(ck[j] & 1023u);
    }
  } else
#endif
  Sort(tmp).Sort(keys, vals, 0, end_bit);
  float sv[ITEMS];
#pragma unroll
  for (int j = 0; j < ITEMS; j++)
    sv[j] = tid * ITEMS + j < E ? R.wvs[vals[j]] : 0.0f;
#pragma unroll
  for (int j = 0; j < ITEMS; j++) {
    R.skey[tid * ITEMS + j] = keys[j];
    R.sent[tid * ITEMS + j] = vals[j];
  }
  __syncthreads();
  // the values in sorted order: the run walks read them contiguously
#pragma unroll
  for (int j = 0; j < ITEMS; j++) R.wvs[tid * ITEMS + j] = sv[j];
  int f[ITEMS];
  int cnt = 0;
#pragma unroll
  for (int j = 0; j < ITEMS; j++) {
    const int i = tid * ITEMS + j;
    f[j] = (i < E) && (i == 0 || keys[j] != R.skey[i - 1]);
    cnt += f[j];
  }
  int off, total;
  Scan(stmp).ExclusiveSum(cnt, off, total);
  int r = off - 1;
#pragma unroll
  for (int j = 0; j < ITEMS; j++) {
    const int i = tid * ITEMS + j;
    if (i < E) {
      if (f[j]) {
        r++;
        R.rstart[r] = short(i);
      }
      R.rof[vals[j]] = short(r);
    }
  }
  if (tid == 0) {
    R.nr = total;
    R.rstart[total] = short(E);
  }
  __syncthreads();
}

// bf16 values: 16-bit selection keys (the upper halves of their order
// keys: a bf16-exact value's lower half is zero, and every invalid key is
// the same -1, so the halves order the candidates as the full keys do).
// With them the key array is 16 KB instead of 32 and, with registers capped
// for 5 CTAs per SM (__launch_bounds__ minimum 5), the kernel runs at 5
// CTAs per SM instead of 4 (shared memory and registers both stopped it at
// 4): 0.432 -> 0.379 ms per call on the capture, bit-identical. 6 CTAs per
// SM: 0.398 (registers spill); forcing 3 (padding the buffer): 0.527.
#ifndef POS_VEC_KEYS
#define POS_VEC_KEYS 1
#endif
#ifndef POS_TRIM
#define POS_TRIM 1
#endif

template <typename T> struct KeyOf { using type = unsigned; };
template <> struct KeyOf<__nv_bfloat16> { using type = unsigned short; };

// VM (cfg.head_vmap, heads.build_vmap): vmt [m_core, NH] int32 is the value
// map transposed, vmt[i * NH + h] = sigma_h(i) (-1: no slot). Run r's
// candidate (r, h) is valid iff sigma_h(id_r) >= 0 (instead of id_r <
// m_head) and is emitted at m_core + h * m_head + sigma_h(id_r) (an invalid
// pick keeps the placeholder id_r % m_head, an unused run slot id 0's, as
// heads.positional's map path). Two runs whose ids share a slot stay two
// candidates (the merge sums equal ids). VM = false is the kernel without
// a map, unchanged.
template <typename T, bool KEY16, bool VM>
__global__ __launch_bounds__(THREADS, 5) void pos_fwd_kernel(
    const int* __restrict__ pid, const T* __restrict__ pv,
    const float* __restrict__ wpos, const int* __restrict__ vmt,
    int64_t* __restrict__ out_id,
    T* __restrict__ out_val, int* __restrict__ osel,
    short* __restrict__ rof_out, int T_, int Kp, int S, int NH, int end_bit,
    int64_t m_core, int64_t mh, int k_out) {
  extern __shared__ __align__(16) unsigned char dyn[];
  __shared__ Runs R;
  __shared__ typename Scan::TempStorage stmp;
  __shared__ seam_topk::Scratch<THREADS> sc;
  __shared__ int sel[KMAX];
  auto& tmp = *reinterpret_cast<typename Sort::TempStorage*>(dyn);
  using KT = typename KeyOf<T>::type;                  // after the sort
  constexpr int KSH = sizeof(KT) == 2 ? 16 : 0;
  KT* keys = reinterpret_cast<KT*>(dyn);
  long long* spk = reinterpret_cast<long long*>(dyn);  // after the top-k
  const int tid = threadIdx.x;
  const int bt = blockIdx.x;
  const int b = bt / T_, t = bt % T_;
  build_runs<T>(pid, pv, wpos, b, t, T_, Kp, S, NH, end_bit, R, tmp, stmp);
  const int E = Kp * S, nr = R.nr;
#if POS_TRIM
  // Only the first nr runs exist (~285 of the 1,024 slots on real text):
  // the selection runs over the first max(nr, k_out / NH) runs' keys. The
  // slots beyond are all key -1 at higher indices than every kept entry and
  // at least k_out entries remain, so the top k_out (ties to the lowest
  // index) is the same set: bit-identical.
  const int RW = min(E, max(nr, (k_out + NH - 1) / NH));
#else
  const int RW = E;
#endif
  const int NC = RW * NH;
#if defined(POS_STOP) && POS_STOP == 1   // (bench only: stage costs)
  if (tid == 0) osel[size_t(bt) * k_out] = nr;
  return;
#endif
  for (int e = tid; e < E; e += THREADS) rof_out[size_t(bt) * E + e] = R.rof[e];
  const unsigned kneg = seam_topk::ord_key(-1.0f);
  unsigned m = 0;
  for (int r = tid; r < RW; r += THREADS) {
    if (r < nr) {
      const int st = R.rstart[r], en = R.rstart[r + 1];
      const bool valid = int64_t(R.skey[st]) < mh;
      // VM: bit h = head h has a slot for this run's id
      unsigned vb = 0;
      if (VM) {
        const int* vr = vmt + size_t(R.skey[st]) * NH;
#pragma unroll
        for (int h = 0; h < NHMAX; h++)
          if (h < NH) vb |= unsigned(vr[h] >= 0) << h;
      }
      float acc[NHMAX];
#pragma unroll
      for (int h = 0; h < NHMAX; h++) acc[h] = 0.0f;
      for (int i = st; i < en; i++) {
        const int s = R.sent[i] % S;
        const float v = R.wvs[i];
        const float4 w0 = *reinterpret_cast<const float4*>(&R.wp[s * 8]);
        const float4 w1 = *reinterpret_cast<const float4*>(&R.wp[s * 8 + 4]);
        const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int h = 0; h < NHMAX; h++)
          if (h < NH) acc[h] += v * w[h];
      }
#if POS_VEC_KEYS
      if (KSH == 16 && NH == 8) {
        // the run's 8 16-bit keys as one 16-byte store (8 scalar 2-byte
        // stores at a 16-byte stride across the lanes conflicted)
        unsigned pk[4];
#pragma unroll
        for (int h = 0; h < 8; h++) {
          float a = fabsf(roundT<T>(acc[h]));
          if (KEY16) a = roundT<__nv_bfloat16>(a);
          const bool vh = VM ? ((vb >> h) & 1u) != 0 : valid;
          const unsigned kk = (vh ? seam_topk::ord_key(a) : kneg) >> 16;
          m = max(m, kk << 16);
          if (h & 1) pk[h >> 1] |= kk << 16;
          else pk[h >> 1] = kk;
        }
        *reinterpret_cast<uint4*>(keys + r * 8) =
            make_uint4(pk[0], pk[1], pk[2], pk[3]);
      } else
#endif
#pragma unroll
      for (int h = 0; h < NHMAX; h++) {
        if (h < NH) {
          float a = fabsf(roundT<T>(acc[h]));
          if (KEY16) a = roundT<__nv_bfloat16>(a);
          const bool vh = VM ? ((vb >> h) & 1u) != 0 : valid;
          const unsigned kk = vh ? seam_topk::ord_key(a) : kneg;
          keys[r * NH + h] = KT(kk >> KSH);
          m = max(m, (kk >> KSH) << KSH);
        }
      }
    } else {
      for (int h = 0; h < NH; h++) keys[r * NH + h] = KT(kneg >> KSH);
      m = max(m, (kneg >> KSH) << KSH);
    }
  }
#if defined(POS_STOP) && POS_STOP == 2
  __syncthreads();
  if (tid == 0) osel[size_t(bt) * k_out] = int(keys[0] + m);
  return;
#endif
  seam_topk::block_topk<THREADS, int, TOPK_REFINE>(keys, NC, k_out, m, sel,
                                                   sc);
#if defined(POS_STOP) && POS_STOP == 3
  if (tid == 0) {                    // candidates: collected, after refining
    osel[size_t(bt) * k_out] = sc.cnt;
    osel[size_t(bt) * k_out + 1] = sc.cnt2;
  }
  return;
#endif
  for (int j = tid; j < k_out; j += THREADS) {
    const int c = sel[j], r = c / NH, h = c % NH;
    const int64_t id = r < nr ? int64_t(R.skey[R.rstart[r]]) : 0;
    if (VM) {
      const int sl = vmt[size_t(id) * NH + h];
      spk[j] = m_core + h * mh + (sl >= 0 ? int64_t(sl) : id % mh);
    } else {
      spk[j] = m_core + h * mh + id % mh;
    }
  }
  __syncthreads();
  for (int j = tid; j < k_out; j += THREADS) {
    const long long pk = spk[j];
    int pos = 0;
    for (int q = 0; q < k_out; q++)
      pos += (spk[q] < pk) || (spk[q] == pk && q < j);
    const int c = sel[j], r = c / NH, h = c % NH;
    float u = 0.0f;
    bool valid = false;
    if (r < nr) {
      const int st = R.rstart[r], en = R.rstart[r + 1];
      valid = VM ? vmt[size_t(R.skey[st]) * NH + h] >= 0
                 : int64_t(R.skey[st]) < mh;
      if (valid) {
        // the same per-head sequence as the key pass
        for (int i = st; i < en; i++) {
          const int e = R.sent[i];
          u += R.wvs[i] * R.wp[(e % S) * NHMAX + h];
        }
      }
    }
    const size_t o = size_t(bt) * k_out + pos;
    out_id[o] = pk;
    out_val[o] = fromf<T>(u);
    osel[o] = valid ? c : -1;   // invalid picks carry no gradient
  }
}

template <typename T>
__global__ __launch_bounds__(THREADS) void pos_bwd_kernel(
    const T* __restrict__ pv, const float* __restrict__ wpos,
    const short* __restrict__ rof_in, const int* __restrict__ osel,
    const void* __restrict__ dval_, bool dv16, float* __restrict__ dwv,
    float* __restrict__ dwp, int T_, int Kp, int S, int NH, int k_out) {
  // the forward's runs (rof: entry -> run) are saved, so no sort here
  extern __shared__ __align__(16) unsigned char dyn[];
  __shared__ short rof[EMAX];
  __shared__ float wvs[EMAX];
  __shared__ float wp[WPMAX];
  // [NH][E + 1]: head-major with a padded row, so lanes reading one head
  // of random runs spread over the banks (run-major [E][NH] put a warp's
  // reads on 4 banks: 8-way conflicts)
  float* dsel = reinterpret_cast<float*>(dyn);
  const int tid = threadIdx.x;
  const int bt = blockIdx.x;
  const int b = bt / T_, t = bt % T_;
  const int E = Kp * S;
  for (int i = tid; i < NH * S; i += THREADS) wp[i] = roundT<T>(wpos[i]);
  for (int e = tid; e < E; e += THREADS) {
    const int k = e / S, s = e % S;
    const int pos = t - 1 - s;
    wvs[e] = pos < 0 ? 0.0f : tof(pv[(size_t(b) * T_ + pos) * Kp + k]);
    rof[e] = rof_in[size_t(bt) * E + e];
  }
  for (int c = tid; c < NH * (E + 1); c += THREADS) dsel[c] = 0.0f;
  __syncthreads();
  for (int j = tid; j < k_out; j += THREADS) {
    const size_t o = size_t(bt) * k_out + j;
    const int c = osel[o];
    if (c >= 0)
      dsel[(c % NH) * (E + 1) + c / NH] =
          dv16 ? __bfloat162float(
                     reinterpret_cast<const __nv_bfloat16*>(dval_)[o])
               : reinterpret_cast<const float*>(dval_)[o];
  }
  __syncthreads();
  for (int e = tid; e < E; e += THREADS) {
    const int r = rof[e], s = e % S;
    float g = 0.0f;
    for (int h = 0; h < NH; h++) g += dsel[h * (E + 1) + r] * wp[h * S + s];
    dwv[size_t(bt) * E + e] = g;
  }
  for (int q = tid; q < NH * S; q += THREADS) {
    const int h = q / S, s = q % S;
    float a = 0.0f;
    for (int k = 0; k < Kp; k++) {
      const int e = k * S + s;
      a += dsel[h * (E + 1) + rof[e]] * wvs[e];
    }
    dwp[size_t(bt) * NH * S + q] = a;
  }
}

template <typename T>
__global__ void pos_fold_kernel(const float* __restrict__ dwv,
                                T* __restrict__ dpv, int B, int T_, int Kp,
                                int S) {
  const size_t n = size_t(B) * T_ * Kp;
  const size_t x = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (x >= n) return;
  const int k = x % Kp;
  const size_t bp = x / Kp;
  const int p = bp % T_;
  const int b = bp / T_;
  const int E = Kp * S;
  float a = 0.0f;
  for (int s = 0; s < S && p + 1 + s < T_; s++)
    a += dwv[(size_t(b) * T_ + p + 1 + s) * E + k * S + s];
  dpv[x] = fromf<T>(a);
}

size_t dyn_bytes(int E, int NH, int kbytes = 4) {
  return std::max(sizeof(typename Sort::TempStorage),
                  size_t(E) * NH * kbytes);
}

template <typename K>
void set_smem(K kern, size_t dyn) {
  // static Runs + scratch + the dynamic buffer: above the 48 KB default
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                       int(dyn));
}

void check(const at::Tensor& pid, const at::Tensor& pv,
           const at::Tensor& wpos, int64_t S, int64_t NH, int64_t end_bit,
           int64_t k_out) {
  TORCH_CHECK(pid.is_cuda() && pid.dim() == 3 && pid.is_contiguous() &&
              pid.scalar_type() == at::kInt);
  TORCH_CHECK(pv.sizes() == pid.sizes() && pv.is_contiguous());
  TORCH_CHECK(wpos.scalar_type() == at::kFloat && wpos.is_contiguous() &&
              wpos.numel() == NH * S);
  const int64_t E = pid.size(2) * S;
  TORCH_CHECK(E <= EMAX && NH <= NHMAX && NHMAX * S <= WPMAX &&
                  k_out <= KMAX && k_out <= E * NH && end_bit >= 1 &&
                  end_bit <= 31,
              "pos_heads: shape out of range");
}

}  // namespace

std::vector<at::Tensor> pos_fwd_impl(at::Tensor pid, at::Tensor pv,
                                     at::Tensor wpos, const at::Tensor* vmt,
                                     int64_t S, int64_t NH, int64_t end_bit,
                                     int64_t m_core, int64_t mh,
                                     int64_t k_out, bool key16) {
  check(pid, pv, wpos, S, NH, end_bit, k_out);
  if (vmt != nullptr)
    TORCH_CHECK(vmt->is_cuda() && vmt->scalar_type() == at::kInt &&
                    vmt->is_contiguous() && vmt->dim() == 2 &&
                    vmt->size(0) == m_core && vmt->size(1) == NH,
                "pos_heads: value map [m_core, n_h] int32");
  const int B = pid.size(0), T_ = pid.size(1), Kp = pid.size(2);
  auto out_id = at::empty({B, T_, k_out}, pid.options().dtype(at::kLong));
  auto out_val = at::empty({B, T_, k_out}, pv.options());
  auto osel = at::empty({B, T_, k_out}, pid.options());
  auto rof = at::empty({B, T_, pid.size(2) * S},
                       pid.options().dtype(at::kShort));
  if (B * T_ == 0) return {out_id, out_val, osel, rof};
  const size_t dyn = dyn_bytes(
      Kp * S, NH, pv.scalar_type() == at::kBFloat16 ? 2 : 4);
  auto stream = at::cuda::getCurrentCUDAStream();
#define POS_FWD1(TT, K16, VM)                                               \
  {                                                                         \
    auto kern = pos_fwd_kernel<TT, K16, VM>;                                \
    set_smem(kern, dyn);                                                    \
    kern<<<B * T_, THREADS, dyn, stream>>>(                                 \
        pid.data_ptr<int>(), reinterpret_cast<const TT*>(pv.data_ptr()),    \
        wpos.data_ptr<float>(),                                             \
        VM ? vmt->data_ptr<int>() : nullptr, out_id.data_ptr<int64_t>(),    \
        reinterpret_cast<TT*>(out_val.data_ptr()), osel.data_ptr<int>(),    \
        rof.data_ptr<short>(), T_, Kp, int(S), int(NH), int(end_bit),       \
        m_core, mh, int(k_out));                                            \
  }
#define POS_FWD(TT, K16)                                                    \
  {                                                                         \
    if (vmt != nullptr) POS_FWD1(TT, K16, true)                             \
    else POS_FWD1(TT, K16, false)                                           \
  }
  if (pv.scalar_type() == at::kFloat) {
    if (key16) POS_FWD(float, true) else POS_FWD(float, false)
  } else {
    TORCH_CHECK(pv.scalar_type() == at::kBFloat16, "pos_heads: fp32 / bf16");
    if (key16) POS_FWD(__nv_bfloat16, true)
    else POS_FWD(__nv_bfloat16, false)
  }
#undef POS_FWD
#undef POS_FWD1
  C10_CUDA_CHECK(cudaGetLastError());
  return {out_id, out_val, osel, rof};
}

std::vector<at::Tensor> pos_fwd(at::Tensor pid, at::Tensor pv,
                                at::Tensor wpos, int64_t S, int64_t NH,
                                int64_t end_bit, int64_t m_core, int64_t mh,
                                int64_t k_out, bool key16) {
  return pos_fwd_impl(pid, pv, wpos, nullptr, S, NH, end_bit, m_core, mh,
                      k_out, key16);
}

// with a value map vmt [m_core, n_h] int32 (sigma_h(i) at [i, h])
std::vector<at::Tensor> pos_fwd_vm(at::Tensor pid, at::Tensor pv,
                                   at::Tensor wpos, at::Tensor vmt,
                                   int64_t S, int64_t NH, int64_t end_bit,
                                   int64_t m_core, int64_t mh, int64_t k_out,
                                   bool key16) {
  return pos_fwd_impl(pid, pv, wpos, &vmt, S, NH, end_bit, m_core, mh,
                      k_out, key16);
}

std::vector<at::Tensor> pos_bwd(at::Tensor pv, at::Tensor wpos,
                                at::Tensor rof, at::Tensor osel,
                                at::Tensor dval, int64_t S, int64_t NH) {
  const int64_t k_out = osel.size(2);
  const int B = pv.size(0), T_ = pv.size(1), Kp = pv.size(2);
  const int E = Kp * S;
  TORCH_CHECK(pv.is_contiguous() && wpos.scalar_type() == at::kFloat &&
              wpos.is_contiguous() && wpos.numel() == NH * S &&
              rof.scalar_type() == at::kShort && rof.is_contiguous() &&
              rof.numel() == int64_t(B) * T_ * E);
  TORCH_CHECK((dval.scalar_type() == at::kFloat ||
               dval.scalar_type() == at::kBFloat16) && dval.is_contiguous() &&
              osel.is_contiguous() && dval.sizes() == osel.sizes());
  TORCH_CHECK(E <= EMAX && NH <= NHMAX && NH * S <= WPMAX);
  auto f32 = pv.options().dtype(at::kFloat);
  auto dwv = at::empty({B, T_, E}, f32);
  auto dwp = at::empty({B * T_, NH * S}, f32);
  auto dpv = at::empty_like(pv);
  if (B * T_ == 0) return {dpv.zero_(), dwp.sum(0)};
  const size_t dyn = size_t(E + 1) * NH * 4;
  auto stream = at::cuda::getCurrentCUDAStream();
  const int nf = B * T_ * Kp;
#define POS_BWD(TT)                                                         \
  {                                                                         \
    auto kern = pos_bwd_kernel<TT>;                                         \
    set_smem(kern, dyn);                                                    \
    kern<<<B * T_, THREADS, dyn, stream>>>(                                 \
        reinterpret_cast<const TT*>(pv.data_ptr()), wpos.data_ptr<float>(), \
        rof.data_ptr<short>(), osel.data_ptr<int>(),                        \
        dval.data_ptr(), dval.scalar_type() == at::kBFloat16,               \
        dwv.data_ptr<float>(),                                              \
        dwp.data_ptr<float>(), T_, Kp, int(S), int(NH), int(k_out));        \
    pos_fold_kernel<TT><<<(nf + 255) / 256, 256, 0, stream>>>(              \
        dwv.data_ptr<float>(), reinterpret_cast<TT*>(dpv.data_ptr()), B,    \
        T_, Kp, int(S));                                                    \
  }
  if (pv.scalar_type() == at::kFloat) POS_BWD(float)
  else POS_BWD(__nv_bfloat16)
#undef POS_BWD
  C10_CUDA_CHECK(cudaGetLastError());
  return {dpv, dwp.sum(0)};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pos_fwd", &pos_fwd, "fused positional heads forward");
  m.def("pos_fwd_vm", &pos_fwd_vm,
        "fused positional heads forward through a value map");
  m.def("pos_bwd", &pos_bwd, "fused positional heads backward");
}

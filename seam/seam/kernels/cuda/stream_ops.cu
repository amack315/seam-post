// Stream glue fused per token (seam/kernels/stream_ops.py).
//
// The sparse stream is (idx [N, K] int32 ascending, val [N, K]). Two chains
// of small torch ops around it were ~30 kernel launches per layer each way:
//
//   rms       sparse.rms_normalize: out = (v * rsqrt(max(ms, 1e-24) + eps))
//             * gain[idx], rounded once to the stream dtype.
//   merge     heads.unit_rms + the gamma scale + heads.merge_channel + the
//             torch.cat back into the stream: the proposals (pid, pval) are
//             scaled to unit RMS and by gamma, concatenated with the
//             stream's attention slots [Kc, K), equal ids summed, the top
//             K - Kc by |sum| kept (ties: lower id) and written id-ascending
//             after the untouched core slots [0, Kc).
//
// BIT-EXACTNESS OF THE FORWARD. Both forwards reproduce the torch paths bit
// for bit, which matters upstream of the attention memory (its eviction
// rank is |coeff| quantized to fp32 bits; attention._kv_sparse_decay). What
// makes that possible:
//   * ms, the mean of squares: its fp32 value depends on the association
//     order of torch's reduce kernel. For rows of 64 / 128 the kernels
//     compute it in that order (tree_mean below, checked against
//     torch.mean per shape by stream_ops._tree_ok); otherwise the caller
//     squares with sq(), reduces with torch.mean itself (same op, same
//     data layout as the reference) and passes ms in.
//   * every product is a separately rounded fp32 multiply (__fmul_rn: nvcc
//     would otherwise contract a * b + c), in the reference's order, with
//     the reference's intermediate roundings to the tensor dtype
//     (unit_rms's result and gamma * u are rounded to the proposal dtype).
//   * merge sums: an id occurs once among the incumbents and at most once
//     with a nonzero value among the proposals, so each sum has at most two
//     nonzero terms and no order to choose (0 + a + b); with more, torch's
//     scatter_add order is itself unspecified.
//   * merge selection: the reference is the torch.compile'd
//     heads.merge_channel, whose "top k" is the first k of inductor's
//     sort of the keys laid out in id-ascending order (unused positions
//     at the end with key -1). That sort is a bitonic network WITHOUT a
//     tie rule (torch/_inductor/runtime/triton_helpers.sort_with_index,
//     stable=False), so which of two equal |sum| keeps a slot is decided by
//     the network's compare-and-swap pattern. bitonic_desc below runs the
//     same network on the same layout; an exact tie at the k-th key occurs
//     in ~2% of tokens (bf16 values), and "lower id wins" (the eager
//     torch.sort) would change those.
// The backwards are equal to autograd's at fp32 rounding (their per-token
// sums run in a fixed tree, not torch's reduce order) and keep autograd's
// intermediate roundings to the tensor dtypes.
// -DSEAM_POS_SEL (kernels/selmode.py "attn"): selections rank by
// max(x, 0) instead of |x|; non-positive candidates tie at key 0.
#ifdef SEAM_POS_SEL
#define SEAM_SELF(v) ((v) > 0.0f ? (v) : 0.0f)
#else
#define SEAM_SELF(v) fabsf(v)
#endif

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

namespace {

constexpr float MS_MIN = 1e-24f;
constexpr int WMAX = 256;        // merge: incumbents + proposals per token
constexpr int BTMAX = 256;

__device__ __forceinline__ float tof(float x) { return x; }
__device__ __forceinline__ float tof(__nv_bfloat16 x) {
  return __bfloat162float(x);
}
template <typename T> __device__ __forceinline__ T fromf(float x);
template <> __device__ __forceinline__ float fromf<float>(float x) {
  return x;
}
template <> __device__ __forceinline__ __nv_bfloat16 fromf<__nv_bfloat16>(
    float x) {
  return __float2bfloat16(x);
}
template <typename T> __device__ __forceinline__ float roundT(float x) {
  return tof(fromf<T>(x));
}

// fixed-order block sum of one float per thread (tid < BT, BT a power of 2)
__device__ __forceinline__ float block_sum(float x, float* red) {
  const int tid = threadIdx.x, BT = blockDim.x;
  red[tid] = x;
  __syncthreads();
  for (int s = BT >> 1; s > 0; s >>= 1) {
    if (tid < s) red[tid] = __fadd_rn(red[tid], red[tid + s]);
    __syncthreads();
  }
  const float out = red[0];
  __syncthreads();
  return out;
}

// ---- squares ------------------------------------------------------------
template <typename T>
__global__ void sq_kernel(const T* v, float* out, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float x = tof(v[i]);
    out[i] = __fmul_rn(x, x);
  }
}

// torch.mean over a contiguous last dim of K = 64 / 128 fp32 values, in the
// association of torch's CUDA reduce kernel (ATen/native/cuda/Reduce.cuh),
// PROBED on torch 2.14.1 (a row of 1, 2^-24, 2^-24 sums to 1 + 2^-23 only
// if the two small terms meet first; bench notes in stream_ops.py):
//   K = 128: 32 lanes of 4 consecutive values, ((a + b) + c) + d;
//   K = 64:  32 lanes of 2 values 32 apart, x[t] + x[t + 32];
//   then the lanes fold in halves, L[t] += L[t + off], off = 16 .. 1,
//   and the sum is scaled by the exact 1 / K.
// Called by ONE thread on a shared array. stream_ops._tree_ok checks it
// against torch.mean for every shape before the kernels rely on it.
__device__ __forceinline__ float tree_mean(const float* s, int K) {
  float L[32];
  if (K == 128) {
    for (int t = 0; t < 32; t++)
      L[t] = __fadd_rn(
          __fadd_rn(__fadd_rn(s[4 * t], s[4 * t + 1]), s[4 * t + 2]),
          s[4 * t + 3]);
  } else {
    for (int t = 0; t < 32; t++) L[t] = __fadd_rn(s[t], s[t + 32]);
  }
  for (int off = 16; off > 0; off >>= 1)
    for (int t = 0; t < off; t++) L[t] = __fadd_rn(L[t], L[t + off]);
  return __fmul_rn(L[0], 1.f / float(K));
}

// tree_mean by the 32 lanes of one warp (all of them call it; lane 0 gets
// the mean): lane t forms L[t] as above, the folds are __shfl_down (lane t
// adds lane t + off). The same additions in the same association: the same
// bits as tree_mean (STREAM_TREE_SERIAL builds the one-thread
// tree_mean at the call sites).
__device__ __forceinline__ float tree_mean_warp(const float* s, int K) {
  const int t = threadIdx.x & 31;
  float L = K == 128
                ? __fadd_rn(__fadd_rn(__fadd_rn(s[4 * t], s[4 * t + 1]),
                                      s[4 * t + 2]),
                            s[4 * t + 3])
                : __fadd_rn(s[t], s[t + 32]);
  for (int off = 16; off > 0; off >>= 1)
    L = __fadd_rn(L, __shfl_down_sync(0xffffffffu, L, off));
  return __fmul_rn(L, 1.f / float(K));
}
#ifdef STREAM_TREE_SERIAL
#define TREE_MEAN_W0(s, K) tree_mean(s, K)
#else
#define TREE_MEAN_W0(s, K) tree_mean_warp(s, K)
#endif

// mean of squares per row, K = 64 / 128 (one CTA of K threads per row)
template <typename T>
__global__ void sqmean_kernel(const T* v, float* out, int K) {
  __shared__ float s[128];
  const float x = tof(v[int64_t(blockIdx.x) * K + threadIdx.x]);
  s[threadIdx.x] = __fmul_rn(x, x);
  __syncthreads();
  if (threadIdx.x < 32) {
    const float m = TREE_MEAN_W0(s, K);
    if (threadIdx.x == 0) out[blockIdx.x] = m;
  }
}

// ---- rms ----------------------------------------------------------------
template <typename T, typename G>
__global__ void rms_fwd_kernel(const int* idx, const T* val, const G* gain,
                               const float* ms, T* out, int K, float eps,
                               int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float r = rsqrtf(__fadd_rn(fmaxf(ms[i / K], MS_MIN), eps));
  out[i] = fromf<T>(
      __fmul_rn(__fmul_rn(tof(val[i]), r), tof(gain[idx[i]])));
}

// the same with the mean of squares computed here (tree_mean; K = 64 / 128,
// one CTA of K threads per token); ms is also written out for the backward
template <typename T, typename G>
__global__ void rms_fwd_tree_kernel(const int* idx, const T* val,
                                    const G* gain, T* out, float* ms,
                                    int K, float eps) {
  __shared__ float s[128];
  __shared__ float msh;
  const int64_t i = int64_t(blockIdx.x) * K + threadIdx.x;
  const float v = tof(val[i]);
  s[threadIdx.x] = __fmul_rn(v, v);
  __syncthreads();
  if (threadIdx.x < 32) {
    const float m = TREE_MEAN_W0(s, K);
    if (threadIdx.x == 0) {
      msh = m;
      ms[blockIdx.x] = m;
    }
  }
  __syncthreads();
  const float r = rsqrtf(__fadd_rn(fmaxf(msh, MS_MIN), eps));
  out[i] = fromf<T>(__fmul_rn(__fmul_rn(v, r), tof(gain[idx[i]])));
}

// one CTA per token. out = (v r) g:
//   d(v r) = d g, dgain[id] += d (v r), dr = sum_k d g v,
//   dms = -0.5 dr r^3 [ms > MS_MIN], dv = d g r + (dms / K) (2 v)
template <typename T, typename G>
__global__ void rms_bwd_kernel(const int* idx, const T* val, const G* gain,
                               const float* ms, const T* dout, T* dval,
                               double* dgain, int K, float eps,
                               bool need_g) {
  __shared__ float red[BTMAX];
  const int tid = threadIdx.x, BT = blockDim.x;
  const int64_t base = int64_t(blockIdx.x) * K;
  const float m = ms[blockIdx.x];
  const float r = rsqrtf(__fadd_rn(fmaxf(m, MS_MIN), eps));
  float part = 0.f;
  for (int k = tid; k < K; k += BT) {
    const float d = tof(dout[base + k]);
    const float v = tof(val[base + k]);
    const int id = idx[base + k];
    part = __fadd_rn(part, __fmul_rn(__fmul_rn(d, tof(gain[id])), v));
    if (need_g) {
      const float dg = __fmul_rn(d, __fmul_rn(v, r));
      if (dg != 0.f) atomicAdd(dgain + id, double(dg));
    }
  }
  const float dr = block_sum(part, red);
  const float dms =
      m > MS_MIN ? __fmul_rn(__fmul_rn(-0.5f, dr),
                              __fmul_rn(__fmul_rn(r, r), r))
                  : 0.f;
  const float dsq = dms / float(K);
  for (int k = tid; k < K; k += BT) {
    const float d = tof(dout[base + k]);
    const float v = tof(val[base + k]);
    const float g = tof(gain[idx[base + k]]);
    dval[base + k] = fromf<T>(__fadd_rn(
        __fmul_rn(__fmul_rn(d, g), r), __fmul_rn(dsq, __fmul_rn(2.f, v))));
  }
}

// the [m] gain gradient: fp64 sums -> fp32 -> the gain's dtype (the
// reference: bincount in fp64, .to(fp32), then the cast back to the
// parameter's dtype)
template <typename G>
__global__ void fin_kernel(const double* a, G* out, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = fromf<G>(float(a[i]));
}

// ---- merge --------------------------------------------------------------
struct MergeSm {
  int id[WMAX];
  float v[WMAX];          // entry values, fp32
  float us[WMAX];         // the id's sum (read at its first entry)
  short first[WMAX];      // first entry with this id
  short upos[WMAX];       // a first entry's rank among the distinct ids
  short slot[WMAX];       // output slot of a selected first entry
  float bk[WMAX];         // keys in id-ascending layout, then sorted
  short bi[WMAX];         // their layout positions, carried by the sort
  unsigned char selu[WMAX];   // layout position selected
  int nu, nsel, live, slow;
  float um;
  // id -> (first entry, last entry, count): open addressing over MHS slots
  int hk[2 * WMAX];
  __align__(16) int hf[2 * WMAX];   // then: the rank keys (see below)
  int hl[2 * WMAX], hc[2 * WMAX];
  short hs[WMAX];         // an entry's slot
};
constexpr int MHS = 2 * WMAX;
constexpr int MH_EMPTY = int(0x80000000u);

// inductor's sort_with_index(descending=True, stable=False) over P = the
// block size (a power of two) entries (key bk, index bi; an index >= n is
// padding and sorts last): bitonic merges of 2, 4, .., P, every other
// block reversed except in the last merge, compare-and-swap at strides
// 2^(stage-1) .. 1 with swap = ((left < right) | isnan(right)) ^ reversed.
// Equal keys: no swap in a forward block, a swap in a reversed one.
__device__ __forceinline__ void bitonic_desc(float* bk, short* bi, int n,
                                             int P) {
  const int p = threadIdx.x;       // threads >= P only keep the barriers
  int nd = 0;
  while ((1 << nd) < P) nd++;
  for (int stage = 1; stage <= nd; stage++) {
    const bool flip = stage < nd && ((p >> stage) & 1);
    for (int j = 0; j < stage; j++) {
      const int s = 1 << (stage - 1 - j);
      if (p < P && ((p / s) & 1) == 0) {
        const int q = p + s;
        const float l = bk[p], r = bk[q];
        const short li = bi[p], ri = bi[q];
        bool c = (l < r) || (r != r);
        const bool lv = li < n, rv = ri < n;
        c = (rv && !lv) || (rv == lv && c);
        if (c != flip) {
          bk[p] = r;
          bk[q] = l;
          bi[p] = ri;
          bi[q] = li;
        }
      }
      __syncthreads();
    }
  }
}

// The same network with each position's (key, index) in its thread's
// registers: a step of stride < 32 exchanges with the partner
// lane by __shfl_xor, a step of stride >= 32 through shared memory. Both
// threads of a pair evaluate the same compare (the left operand is the
// lower position's) and the same flip, and take the swapped or kept
// values: the same data movement as bitonic_desc, bit for bit. Every
// thread of the block calls it (threads >= P only keep the barriers and
// shuffle among themselves: P is a power of two, so p ^ s stays >= P).
// NEGATIVE (same day, merge captures): bitonic_desc with __syncwarp
// between steps of stride < 32 instead of __syncthreads: 0.111 vs 0.107
// ms per call.
__device__ __forceinline__ void bitonic_desc_reg(float* bk, short* bi,
                                                 int n, int P) {
  const int p = threadIdx.x;
  int nd = 0;
  while ((1 << nd) < P) nd++;
  float key = p < P ? bk[p] : 0.f;
  int ix = p < P ? bi[p] : 0;
  for (int stage = 1; stage <= nd; stage++) {
    const bool flip = stage < nd && ((p >> stage) & 1);
    for (int j = 0; j < stage; j++) {
      const int s = 1 << (stage - 1 - j);
      float ok;
      int oi;
      if (s >= 32) {
        __syncthreads();
        if (p < P) {
          bk[p] = key;
          bi[p] = short(ix);
        }
        __syncthreads();
        ok = p < P ? bk[p ^ s] : 0.f;
        oi = p < P ? bi[p ^ s] : 0;
      } else {
        ok = __shfl_xor_sync(0xffffffffu, key, s);
        oi = __shfl_xor_sync(0xffffffffu, ix, s);
      }
      const bool lower = ((p / s) & 1) == 0;
      const float l = lower ? key : ok, r = lower ? ok : key;
      const int li = lower ? ix : oi, ri = lower ? oi : ix;
      bool c = (l < r) || (r != r);
      const bool lv = li < n, rv = ri < n;
      c = (rv && !lv) || (rv == lv && c);
      if (c != flip) {
        key = ok;
        ix = oi;
      }
    }
  }
  __syncthreads();
  if (p < P) {
    bk[p] = key;
    bi[p] = short(ix);
  }
  __syncthreads();
}

// Cost (step-23 recipe captures, merge_fwd: K =
// 128, Kc = 64, Np = 64, W = 128, 8192 tokens; B200), ms per call: 0.143
// -> 0.093 (~6.9 -> ~4.5 ms per micro-batch for its 48 calls), every output
// bit-identical: the id sums through a hash (-0.02; MF_SUM_SCAN = the
// O(W^2) scan), the ranks from 16-byte rank-key loads (-0.02; MF_RANK_SCAN),
// the bitonic network in registers + shuffles (-0.01; MF_SORT_SHARED), the
// emit's slots from a ballot prefix (-0.003; MF_EMIT_SCAN), the proposals'
// mean by one warp (-0.004; STREAM_TREE_SERIAL). Stage costs of the
// original (-DMF_NO_SUM / MF_NO_RANK / MF_NO_SORT): 0.03 / 0.033 / 0.04.
template <typename TS, typename TP>
__global__ void merge_fwd_kernel(const int* idx, const TS* val,
                                 const int64_t* pid, const TP* pval,
                                 float* ums, const TP* gam, int* oidx,
                                 TS* oval, short* dest, int* live, int K,
                                 int Kc, int Np, bool tree) {
  __shared__ MergeSm sm;
  const int tid = threadIdx.x, BT = blockDim.x;
  const int Ki = K - Kc, W = Ki + Np;
  const int64_t sb = int64_t(blockIdx.x) * K;
  const int64_t pb = int64_t(blockIdx.x) * Np;
  const int64_t db = int64_t(blockIdx.x) * W;
  for (int j = tid; j < Kc; j += BT) {
    oidx[sb + j] = idx[sb + j];
    oval[sb + j] = val[sb + j];
  }
  // the proposals' mean of squares: the caller's (torch.mean) or, tree,
  // computed here in torch.mean's association and written out
  float um;
  if (tree) {
    for (int j = tid; j < Np; j += BT) {
      const float x = tof(pval[pb + j]);
      sm.us[j] = __fmul_rn(x, x);
    }
    __syncthreads();
    if (tid < 32) {
      const float m = TREE_MEAN_W0(sm.us, Np);
      if (tid == 0) {
        sm.um = m;
        ums[blockIdx.x] = m;
      }
    }
    __syncthreads();
    um = sm.um;
  } else {
    um = ums[blockIdx.x];
  }
  const float r = rsqrtf(fmaxf(um, MS_MIN));
  const float g = tof(gam[0]);
  for (int e = tid; e < W; e += BT) {
    if (e < Ki) {
      sm.id[e] = idx[sb + Kc + e];
      sm.v[e] = tof(val[sb + Kc + e]);
    } else {
      const int j = e - Ki;
      sm.id[e] = int(pid[pb + j]);
      // unit_rms's result and gamma * u are tensors of the proposal dtype
      const float u = roundT<TP>(__fmul_rn(tof(pval[pb + j]), r));
      sm.v[e] = roundT<TP>(__fmul_rn(g, u));
    }
  }
  if (tid == 0) {
    sm.nsel = 0;
    sm.live = 0;
    sm.slow = 0;
  }
#ifndef MF_SUM_SCAN
  for (int h = tid; h < MHS; h += BT) {
    sm.hk[h] = MH_EMPTY;
    sm.hf[h] = WMAX;
    sm.hl[h] = -1;
    sm.hc[h] = 0;
  }
#endif
  __syncthreads();
  // equal ids summed (onto +0, entries in position order)
#ifndef MF_SUM_SCAN
  // through a hash of the ids: each entry finds its id's slot
  // (linear probing), the slot keeps the first and last entry and the
  // count. Count 1: the sum is 0 + v; count 2: (0 + v[first]) + v[last],
  // the scan's order; 3 or more (not seen in the recipe; the comment at
  // the top: at most two nonzero terms) and an id equal to the empty key:
  // the scan below, as before. The same sums and first entries, bit for
  // bit; MF_SUM_SCAN builds the scan for every entry.
  for (int e = tid; e < W; e += BT) {
    const int id = sm.id[e];
    if (id == MH_EMPTY) {
      sm.slow = 1;
      continue;
    }
    unsigned h = (unsigned(id) * 2654435761u) & (MHS - 1);
    while (true) {
      const int prev = atomicCAS(&sm.hk[h], MH_EMPTY, id);
      if (prev == MH_EMPTY || prev == id) break;
      h = (h + 1) & (MHS - 1);
    }
    sm.hs[e] = short(h);
    atomicMin(&sm.hf[h], e);
    atomicMax(&sm.hl[h], e);
    atomicAdd(&sm.hc[h], 1);
  }
  __syncthreads();
  const bool slow = sm.slow != 0;
#else
  const bool slow = true;
#endif
  for (int e = tid; e < W; e += BT) {
    const int id = sm.id[e];
    int f = -1;
    float acc = 0.f;
#ifdef MF_NO_SUM                     // bench: stage-skipping builds
    f = e; acc = sm.v[e];
    if (false)
#endif
    if (!slow && sm.hc[sm.hs[e]] <= 2) {
      const int h = sm.hs[e];
      f = sm.hf[h];
      acc = __fadd_rn(acc, sm.v[f]);
      if (sm.hc[h] == 2) acc = __fadd_rn(acc, sm.v[sm.hl[h]]);
    } else {
      for (int j = 0; j < W; j++)
        if (sm.id[j] == id) {
          if (f < 0) f = j;
          acc = __fadd_rn(acc, sm.v[j]);
        }
    }
    sm.first[e] = short(f);
    sm.us[e] = acc;
  }
  if (tid == 0) sm.nu = 0;
  __syncthreads();
#ifndef MF_RANK_SCAN
  // rank keys: a first entry's id, else INT_MAX (never below
  // an id), padded to a multiple of 4 and read 16 bytes at a time: the
  // same count as the scan below (MF_RANK_SCAN), with a quarter of the
  // loads and no per-entry test of first[j]
  int* rk = sm.hf;
  const int W4 = (W + 3) >> 2;
  for (int e = tid; e < 4 * W4; e += BT)
    rk[e] = (e < W && sm.first[e] == e) ? sm.id[e] : 0x7FFFFFFF;
  __syncthreads();
#endif
  // the distinct ids laid out ascending with key |sum|
  for (int e = tid; e < W; e += BT) {
    if (sm.first[e] == e) {
      const int id = sm.id[e];
      int c = 0;
#ifdef MF_NO_RANK
      c = e;
      if (false)
#endif
#ifndef MF_RANK_SCAN
      for (int j = 0; j < W4; j++) {
        const int4 k4 = reinterpret_cast<const int4*>(rk)[j];
        c += (k4.x < id) + (k4.y < id) + (k4.z < id) + (k4.w < id);
      }
#else
      for (int j = 0; j < W; j++) c += (sm.first[j] == j) && sm.id[j] < id;
#endif
      sm.upos[e] = short(c);
      sm.bk[c] = SEAM_SELF(sm.us[e]);
      atomicAdd(&sm.nu, 1);
    }
  }
  __syncthreads();
  // unused positions: key -1 (the reference's fill entries). The launch
  // has one thread per layout position (BT = the power of two >= W).
  if (tid >= sm.nu) sm.bk[tid] = -1.f;
  sm.bi[tid] = short(tid);
  sm.selu[tid] = 0;
  __syncthreads();
#ifndef MF_NO_SORT
#ifdef MF_SORT_SHARED
  bitonic_desc(sm.bk, sm.bi, W, BT);
#else
  bitonic_desc_reg(sm.bk, sm.bi, W, BT);
#endif
#endif
  // the first Ki of the sorted order are kept
  if (tid < Ki && sm.bi[tid] < sm.nu) {
    sm.selu[sm.bi[tid]] = 1;
    atomicAdd(&sm.nsel, 1);
  }
  __syncthreads();
#ifndef MF_EMIT_SCAN
  // the selected positions before each layout position, by a
  // ballot per warp and the warps' counts (one position per thread: BT is
  // the layout's size): the count the scan below takes (MF_EMIT_SCAN)
  int* spre = sm.hl;                 // free after the sums
  {
    const int lane = tid & 31, wp = tid >> 5;
    const unsigned bal = __ballot_sync(0xffffffffu, sm.selu[tid] != 0);
    if (lane == 0) sm.hc[wp] = __popc(bal);
    __syncthreads();
    int off = 0;
    for (int w = 0; w < wp; w++) off += sm.hc[w];
    spre[tid] = off + __popc(bal & ((1u << lane) - 1u));
    __syncthreads();
  }
#endif
  // emitted id-ascending
  for (int e = tid; e < W; e += BT) {
    short p = -1;
    if (sm.first[e] == e && sm.selu[sm.upos[e]]) {
      const int u = sm.upos[e];
#ifndef MF_EMIT_SCAN
      const int c = spre[u];
#else
      int c = 0;
      for (int j = 0; j < u; j++) c += sm.selu[j];
#endif
      p = short(c);
      oidx[sb + Kc + c] = sm.id[e];
#ifdef SEAM_POS_SEL
      // a selected id whose sum is not positive (picked only when fewer
      // than Ki are): an exact zero, and no gradient to its entries
      const bool pos_ = sm.us[e] > 0.f;
      oval[sb + Kc + c] = fromf<TS>(pos_ ? sm.us[e] : 0.f);
      if (!pos_) p = -1;
#else
      oval[sb + Kc + c] = fromf<TS>(sm.us[e]);
#endif
    }
    sm.slot[e] = p;
  }
  // fewer than Ki distinct ids (the incumbents were not distinct): the
  // reference pads with its fill id (int64 max -> -1 as int32), value 0
  for (int p = sm.nsel + tid; p < Ki; p += BT) {
    oidx[sb + Kc + p] = -1;
    oval[sb + Kc + p] = fromf<TS>(0.f);
  }
  __syncthreads();
  // entry -> output slot of its id (the backward's map), and the number of
  // nonzero proposals whose id holds a slot (the layer's fill statistic)
  int lv = 0;
  for (int e = tid; e < W; e += BT) {
    const short d = sm.slot[sm.first[e]];
    dest[db + e] = d;
#ifdef SEAM_POS_SEL
    // "holds a slot" counts a zeroed id too (its d is -1)
    const bool held = sm.selu[sm.upos[sm.first[e]]] != 0;
#else
    const bool held = d >= 0;
#endif
    if (e >= Ki && held && tof(pval[pb + e - Ki]) != 0.f) lv++;
  }
  if (lv) atomicAdd(&sm.live, lv);
  __syncthreads();
  if (tid == 0) live[blockIdx.x] = sm.live;
}

// d(out) -> d(stream values), d(proposal values), per-token d(gamma).
// Proposal j with slot gradient ds (0 if its id lost): s = gamma u,
// u = round(v r), r = rsqrt(max(ums, MS_MIN)):
//   gu = round(ds gamma)            (autograd's product, a proposal-dtype
//                                    tensor), dgamma += round(ds u)
//   dv = gu r + (dums / Np) (2 v),  dums = -0.5 (sum_j gu v) r^3 [ums >
//                                   MS_MIN]
template <typename TS, typename TP>
__global__ void merge_bwd_kernel(const TS* dout, const short* dest,
                                 const TP* pval, const float* ums,
                                 const TP* gam, TS* dval, TP* dpval,
                                 float* dgam, int K, int Kc, int Np) {
  __shared__ float red[BTMAX];
  const int tid = threadIdx.x, BT = blockDim.x;
  const int Ki = K - Kc, W = Ki + Np;
  const int64_t sb = int64_t(blockIdx.x) * K;
  const int64_t pb = int64_t(blockIdx.x) * Np;
  const int64_t db = int64_t(blockIdx.x) * W;
  for (int j = tid; j < Kc; j += BT) dval[sb + j] = dout[sb + j];
  for (int e = tid; e < Ki; e += BT) {
    const short d = dest[db + e];
    dval[sb + Kc + e] = d >= 0 ? dout[sb + Kc + d] : fromf<TS>(0.f);
  }
  const float m = ums[blockIdx.x];
  const float r = rsqrtf(fmaxf(m, MS_MIN));
  const float g = tof(gam[0]);
  float pr = 0.f, pg = 0.f;
  for (int j = tid; j < Np; j += BT) {
    const short d = dest[db + Ki + j];
    const float ds = d >= 0 ? tof(dout[sb + Kc + d]) : 0.f;
    const float v = tof(pval[pb + j]);
    const float u = roundT<TP>(__fmul_rn(v, r));
    const float gu = roundT<TP>(__fmul_rn(ds, g));
    pr = __fadd_rn(pr, __fmul_rn(gu, v));
    pg = __fadd_rn(pg, roundT<TP>(__fmul_rn(ds, u)));
  }
  const float dr = block_sum(pr, red);
  const float dg = block_sum(pg, red);
  if (tid == 0) dgam[blockIdx.x] = dg;
  const float dms =
      m > MS_MIN ? __fmul_rn(__fmul_rn(-0.5f, dr),
                              __fmul_rn(__fmul_rn(r, r), r))
                  : 0.f;
  const float dsq = dms / float(Np);
  for (int j = tid; j < Np; j += BT) {
    const short d = dest[db + Ki + j];
    const float ds = d >= 0 ? tof(dout[sb + Kc + d]) : 0.f;
    const float v = tof(pval[pb + j]);
    const float gu = roundT<TP>(__fmul_rn(ds, g));
    dpval[pb + j] = fromf<TP>(
        __fadd_rn(__fmul_rn(gu, r), __fmul_rn(dsq, __fmul_rn(2.f, v))));
  }
}

// ---- rms + window inputs --------------------------------------------------
// sparse.rms_normalize followed by heads._pos_window_inputs on the core
// slots [0, Kc): per token the kp core entries of largest |x_hat|, in the
// order inductor's sort leaves them (bitonic_desc over the Kc slots), as
// (id, x_hat). Only the core x_hat are formed. K = 64 / 128 (tree_mean),
// Kc a power of two; one CTA of K threads per token.
struct TopSm {
  float s[128];
  float xs[128];
  float bk[128];
  short bi[128];
  float ms;
};

template <typename T, typename G>
__global__ void rms_top_fwd_kernel(const int* idx, const T* val,
                                   const G* gain, int* pid, T* pv,
                                   unsigned char* osel, float* ms, int K,
                                   int Kc, int Kp, float eps) {
  __shared__ TopSm sm;
  const int tid = threadIdx.x;
  const int64_t base = int64_t(blockIdx.x) * K;
  const float v = tof(val[base + tid]);
  sm.s[tid] = __fmul_rn(v, v);
  __syncthreads();
  if (tid < 32) {
    const float m = TREE_MEAN_W0(sm.s, K);
    if (tid == 0) {
      sm.ms = m;
      ms[blockIdx.x] = m;
    }
  }
  __syncthreads();
  if (tid < Kc) {
    const float r = rsqrtf(__fadd_rn(fmaxf(sm.ms, MS_MIN), eps));
    const float xh = roundT<T>(
        __fmul_rn(__fmul_rn(v, r), tof(gain[idx[base + tid]])));
    sm.xs[tid] = xh;
    sm.bk[tid] = fabsf(xh);
    sm.bi[tid] = short(tid);
  }
  __syncthreads();
#ifdef MF_SORT_SHARED
  bitonic_desc(sm.bk, sm.bi, Kc, Kc);
#else
  bitonic_desc_reg(sm.bk, sm.bi, Kc, Kc);
#endif
  if (tid < Kp) {
    const int e = sm.bi[tid];
    const int64_t o = int64_t(blockIdx.x) * Kp + tid;
    pid[o] = idx[base + e];
    pv[o] = fromf<T>(sm.xs[e]);
    osel[o] = (unsigned char)e;
  }
}

// rms_bwd_kernel with the output gradient given at the selected slots
// (zero elsewhere): the same sums in the same order
template <typename T, typename G>
__global__ void rms_top_bwd_kernel(const int* idx, const T* val,
                                   const G* gain, const float* ms,
                                   const T* dpv, const unsigned char* osel,
                                   T* dval, double* dgain, int K, int Kp,
                                   float eps, bool need_g) {
  __shared__ float red[BTMAX];
  __shared__ float sd[128];
  const int tid = threadIdx.x;
  const int64_t base = int64_t(blockIdx.x) * K;
  sd[tid] = 0.f;
  __syncthreads();
  if (tid < Kp) {
    const int64_t o = int64_t(blockIdx.x) * Kp + tid;
    sd[osel[o]] = tof(dpv[o]);
  }
  __syncthreads();
  const float m = ms[blockIdx.x];
  const float r = rsqrtf(__fadd_rn(fmaxf(m, MS_MIN), eps));
  const float d = sd[tid];
  const float v = tof(val[base + tid]);
  const int id = idx[base + tid];
  const float g = tof(gain[id]);
  if (need_g) {
    const float dg = __fmul_rn(d, __fmul_rn(v, r));
    if (dg != 0.f) atomicAdd(dgain + id, double(dg));
  }
  const float dr = block_sum(__fmul_rn(__fmul_rn(d, g), v), red);
  const float dms =
      m > MS_MIN ? __fmul_rn(__fmul_rn(-0.5f, dr),
                             __fmul_rn(__fmul_rn(r, r), r))
                 : 0.f;
  const float dsq = dms / float(K);
  dval[base + tid] = fromf<T>(__fadd_rn(
      __fmul_rn(__fmul_rn(d, g), r), __fmul_rn(dsq, __fmul_rn(2.f, v))));
}

// ---- evicted values -----------------------------------------------------
// sparse.evicted_values: out = val_old * [idx_old not in idx_new], rows of
// idx_new ascending (torch.searchsorted's left position, clamped, then an
// equality test). The product with 0 keeps the reference's signed zero.
template <typename T>
__global__ void evict_kernel(const int* io, const T* vo, const int* inew,
                             T* out, bool* gone, int Ko, int Kn, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int* r = inew + (i / Ko) * Kn;
  const int id = io[i];
  int lo = 0, hi = Kn;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (r[mid] < id) lo = mid + 1;
    else hi = mid;
  }
  if (lo > Kn - 1) lo = Kn - 1;
  const bool g = r[lo] != id;
  gone[i] = g;
  out[i] = fromf<T>(__fmul_rn(tof(vo[i]), g ? 1.f : 0.f));
}

// ---- masked value scores --------------------------------------------------
// heads.head_attention: sv * ((pool_c != 0) & (pool_id < m_c)).to(sv.dtype)
template <typename T, typename C>
__global__ void vmask_kernel(const T* sv, const C* c, const int* id, T* out,
                             bool* on, int mc, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const bool o = tof(c[i]) != 0.f && id[i] < mc;
  on[i] = o;
  out[i] = fromf<T>(__fmul_rn(tof(sv[i]), o ? 1.f : 0.f));
}

// ---- decay rate ---------------------------------------------------------
// attention.hashed_rho's tail with the caller's clamp:
//   rho = max(exp(-softplus(x)), lo), softplus(x) = x > 20 ? x : log1p(exp(x))
__global__ void rho_fwd_kernel(const float* x, float* out, float lo,
                               int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float a = x[i];
  const float sp = a > 20.f ? a : log1pf(expf(a));
  out[i] = fmaxf(expf(-sp), lo);
}

// d rho -> d x: [rho > lo] (torch.clamp_min passes no gradient at
// equality) through exp (d * rho), the negation and
// softplus (x > 20 ? g : g exp(x) / (exp(x) + 1))
__global__ void rho_bwd_kernel(const float* x, const float* dout, float* dx,
                               float lo, int64_t n) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float a = x[i];
  const float ez = expf(a);
  const float sp = a > 20.f ? a : log1pf(ez);
  const float e = expf(-sp);
  const float d = e > lo ? dout[i] : 0.f;
  const float g = -__fmul_rn(d, e);
  dx[i] = a > 20.f ? g : __fmul_rn(g, ez) / __fadd_rn(ez, 1.f);
}

// ---- host ---------------------------------------------------------------
bool is_f(const at::Tensor& t) { return t.scalar_type() == at::kFloat; }
bool is_b(const at::Tensor& t) { return t.scalar_type() == at::kBFloat16; }
void chk_fb(const at::Tensor& t, const char* what) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && (is_f(t) || is_b(t)), what,
              ": a contiguous fp32 / bf16 CUDA tensor");
}
int bt_for(int n) {           // threads per token CTA: a power of two
  int bt = 32;
  while (bt < n && bt < BTMAX) bt <<= 1;
  return bt;
}

at::Tensor sq(at::Tensor v) {
  chk_fb(v, "sq");
  auto out = at::empty(v.sizes(), v.options().dtype(at::kFloat));
  const int64_t n = v.numel();
  if (n == 0) return out;
  auto stream = at::cuda::getCurrentCUDAStream();
  const unsigned nb = unsigned((n + 255) / 256);
  if (is_f(v))
    sq_kernel<float><<<nb, 256, 0, stream>>>(v.data_ptr<float>(),
                                             out.data_ptr<float>(), n);
  else
    sq_kernel<__nv_bfloat16><<<nb, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
        out.data_ptr<float>(), n);
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

#define DISPATCH2(A, B, CALL)                                               \
  if (is_f(A) && is_f(B)) CALL(float, float)                                \
  else if (is_f(A)) CALL(float, __nv_bfloat16)                              \
  else if (is_f(B)) CALL(__nv_bfloat16, float)                              \
  else CALL(__nv_bfloat16, __nv_bfloat16)

at::Tensor rms_fwd(at::Tensor idx, at::Tensor val, at::Tensor gain,
                   at::Tensor ms, double eps) {
  chk_fb(val, "rms_fwd val");
  chk_fb(gain, "rms_fwd gain");
  const int K = val.size(-1);
  const int64_t n = val.numel();
  TORCH_CHECK(idx.scalar_type() == at::kInt && idx.is_contiguous() &&
              idx.numel() == n && is_f(ms) && ms.is_contiguous() &&
              ms.numel() * K == n && gain.dim() == 1);
  auto out = at::empty_like(val);
  if (n == 0) return out;
  auto stream = at::cuda::getCurrentCUDAStream();
  const unsigned nb = unsigned((n + 255) / 256);
#define RMS_FWD(T, G)                                                       \
  rms_fwd_kernel<T, G><<<nb, 256, 0, stream>>>(                             \
      idx.data_ptr<int>(), reinterpret_cast<const T*>(val.data_ptr()),      \
      reinterpret_cast<const G*>(gain.data_ptr()), ms.data_ptr<float>(),    \
      reinterpret_cast<T*>(out.data_ptr()), K, float(eps), n);
  DISPATCH2(val, gain, RMS_FWD)
#undef RMS_FWD
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

// K = 64 / 128: the mean of squares in the kernel -> (out, ms [..., 1])
std::vector<at::Tensor> rms_fwd_tree(at::Tensor idx, at::Tensor val,
                                     at::Tensor gain, double eps) {
  chk_fb(val, "rms_fwd_tree val");
  chk_fb(gain, "rms_fwd_tree gain");
  const int K = val.size(-1);
  const int64_t n = val.numel();
  TORCH_CHECK((K == 64 || K == 128) && idx.scalar_type() == at::kInt &&
              idx.is_contiguous() && idx.numel() == n && gain.dim() == 1);
  auto out = at::empty_like(val);
  auto lead = val.sizes().vec();
  lead.back() = 1;
  auto ms = at::empty(lead, val.options().dtype(at::kFloat));
  if (n == 0) return {out, ms};
  auto stream = at::cuda::getCurrentCUDAStream();
#define RMS_FWDT(T, G)                                                      \
  rms_fwd_tree_kernel<T, G><<<unsigned(n / K), K, 0, stream>>>(             \
      idx.data_ptr<int>(), reinterpret_cast<const T*>(val.data_ptr()),      \
      reinterpret_cast<const G*>(gain.data_ptr()),                          \
      reinterpret_cast<T*>(out.data_ptr()), ms.data_ptr<float>(), K,        \
      float(eps));
  DISPATCH2(val, gain, RMS_FWDT)
#undef RMS_FWDT
  C10_CUDA_CHECK(cudaGetLastError());
  return {out, ms};
}

// (pid [..., Kp] int32, pv [..., Kp], osel [..., Kp] uint8, ms [..., 1])
std::vector<at::Tensor> rms_top_fwd(at::Tensor idx, at::Tensor val,
                                    at::Tensor gain, double eps, int64_t Kc,
                                    int64_t Kp) {
  chk_fb(val, "rms_top_fwd val");
  chk_fb(gain, "rms_top_fwd gain");
  const int K = val.size(-1);
  const int64_t n = val.numel();
  TORCH_CHECK((K == 64 || K == 128) && Kc > 0 && Kc <= K &&
              (Kc & (Kc - 1)) == 0 && Kp > 0 && Kp <= Kc &&
              idx.scalar_type() == at::kInt && idx.is_contiguous() &&
              idx.numel() == n && gain.dim() == 1);
  auto lead = val.sizes().vec();
  lead.back() = Kp;
  auto pid = at::empty(lead, idx.options());
  auto pv = at::empty(lead, val.options());
  auto osel = at::empty(lead, idx.options().dtype(at::kByte));
  lead.back() = 1;
  auto ms = at::empty(lead, val.options().dtype(at::kFloat));
  if (n == 0) return {pid, pv, osel, ms};
  auto stream = at::cuda::getCurrentCUDAStream();
#define RMS_TOPF(T, G)                                                      \
  rms_top_fwd_kernel<T, G><<<unsigned(n / K), K, 0, stream>>>(              \
      idx.data_ptr<int>(), reinterpret_cast<const T*>(val.data_ptr()),      \
      reinterpret_cast<const G*>(gain.data_ptr()), pid.data_ptr<int>(),     \
      reinterpret_cast<T*>(pv.data_ptr()), osel.data_ptr<unsigned char>(),  \
      ms.data_ptr<float>(), K, int(Kc), int(Kp), float(eps));
  DISPATCH2(val, gain, RMS_TOPF)
#undef RMS_TOPF
  C10_CUDA_CHECK(cudaGetLastError());
  return {pid, pv, osel, ms};
}

std::vector<at::Tensor> rms_top_bwd(at::Tensor idx, at::Tensor val,
                                    at::Tensor gain, at::Tensor ms,
                                    at::Tensor dpv, at::Tensor osel,
                                    double eps, bool need_g) {
  chk_fb(val, "rms_top_bwd val");
  chk_fb(gain, "rms_top_bwd gain");
  const int K = val.size(-1), Kp = dpv.size(-1);
  const int64_t n = val.numel();
  TORCH_CHECK((K == 64 || K == 128) && idx.scalar_type() == at::kInt &&
              idx.is_contiguous() && idx.numel() == n && is_f(ms) &&
              ms.is_contiguous() && ms.numel() * K == n &&
              dpv.is_contiguous() &&
              dpv.scalar_type() == val.scalar_type() &&
              dpv.numel() == (n / K) * Kp &&
              osel.scalar_type() == at::kByte && osel.is_contiguous() &&
              osel.numel() == dpv.numel());
  auto dval = at::empty_like(val);
  const int64_t m = gain.numel();
  at::Tensor acc;
  if (need_g) acc = at::zeros({m}, gain.options().dtype(at::kDouble));
  auto stream = at::cuda::getCurrentCUDAStream();
  if (n > 0) {
#define RMS_TOPB(T, G)                                                      \
  rms_top_bwd_kernel<T, G><<<unsigned(n / K), K, 0, stream>>>(              \
      idx.data_ptr<int>(), reinterpret_cast<const T*>(val.data_ptr()),      \
      reinterpret_cast<const G*>(gain.data_ptr()), ms.data_ptr<float>(),    \
      reinterpret_cast<const T*>(dpv.data_ptr()),                           \
      osel.data_ptr<unsigned char>(), reinterpret_cast<T*>(dval.data_ptr()),\
      need_g ? acc.data_ptr<double>() : nullptr, K, Kp, float(eps),         \
      need_g);
    DISPATCH2(val, gain, RMS_TOPB)
#undef RMS_TOPB
    C10_CUDA_CHECK(cudaGetLastError());
  }
  if (!need_g) return {dval};
  auto dgain = at::empty_like(gain);
  const unsigned nb = unsigned((m + 255) / 256);
  if (is_f(gain))
    fin_kernel<float><<<nb, 256, 0, stream>>>(acc.data_ptr<double>(),
                                              dgain.data_ptr<float>(), m);
  else
    fin_kernel<__nv_bfloat16><<<nb, 256, 0, stream>>>(
        acc.data_ptr<double>(),
        reinterpret_cast<__nv_bfloat16*>(dgain.data_ptr()), m);
  C10_CUDA_CHECK(cudaGetLastError());
  return {dval, dgain};
}

// mean of squares over the last dim (K = 64 / 128) in torch.mean's
// association -> [..., 1] fp32
at::Tensor sq_mean(at::Tensor v) {
  chk_fb(v, "sq_mean");
  const int K = v.size(-1);
  TORCH_CHECK(K == 64 || K == 128, "sq_mean: K = 64 / 128");
  auto lead = v.sizes().vec();
  lead.back() = 1;
  auto out = at::empty(lead, v.options().dtype(at::kFloat));
  const int64_t n = v.numel();
  if (n == 0) return out;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (is_f(v))
    sqmean_kernel<float><<<unsigned(n / K), K, 0, stream>>>(
        v.data_ptr<float>(), out.data_ptr<float>(), K);
  else
    sqmean_kernel<__nv_bfloat16><<<unsigned(n / K), K, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
        out.data_ptr<float>(), K);
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

std::vector<at::Tensor> rms_bwd(at::Tensor idx, at::Tensor val,
                                at::Tensor gain, at::Tensor ms,
                                at::Tensor dout, double eps, bool need_g) {
  chk_fb(val, "rms_bwd val");
  chk_fb(gain, "rms_bwd gain");
  const int K = val.size(-1);
  const int64_t n = val.numel();
  TORCH_CHECK(idx.scalar_type() == at::kInt && idx.is_contiguous() &&
              idx.numel() == n && is_f(ms) && ms.is_contiguous() &&
              ms.numel() * K == n && dout.is_contiguous() &&
              dout.scalar_type() == val.scalar_type() && dout.numel() == n);
  auto dval = at::empty_like(val);
  const int64_t m = gain.numel();
  at::Tensor dgain;
  at::Tensor acc;
  if (need_g) acc = at::zeros({m}, gain.options().dtype(at::kDouble));
  if (n > 0) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int bt = bt_for(K);
    const unsigned nt = unsigned(n / K);
#define RMS_BWD(T, G)                                                       \
  rms_bwd_kernel<T, G><<<nt, bt, 0, stream>>>(                              \
      idx.data_ptr<int>(), reinterpret_cast<const T*>(val.data_ptr()),      \
      reinterpret_cast<const G*>(gain.data_ptr()), ms.data_ptr<float>(),    \
      reinterpret_cast<const T*>(dout.data_ptr()),                          \
      reinterpret_cast<T*>(dval.data_ptr()),                                \
      need_g ? acc.data_ptr<double>() : nullptr, K, float(eps), need_g);
    DISPATCH2(val, gain, RMS_BWD)
#undef RMS_BWD
    C10_CUDA_CHECK(cudaGetLastError());
  }
  if (need_g) {
    dgain = at::empty_like(gain);
    auto stream = at::cuda::getCurrentCUDAStream();
    const unsigned nb = unsigned((m + 255) / 256);
    if (is_f(gain))
      fin_kernel<float><<<nb, 256, 0, stream>>>(acc.data_ptr<double>(),
                                                dgain.data_ptr<float>(), m);
    else
      fin_kernel<__nv_bfloat16><<<nb, 256, 0, stream>>>(
          acc.data_ptr<double>(),
          reinterpret_cast<__nv_bfloat16*>(dgain.data_ptr()), m);
    C10_CUDA_CHECK(cudaGetLastError());
    return {dval, dgain};
  }
  return {dval};
}

// tree: the proposals' mean of squares is computed in the kernel (Np = 64 /
// 128) and returned; else `ums` holds torch.mean's
std::vector<at::Tensor> merge_fwd(at::Tensor idx, at::Tensor val,
                                  at::Tensor pid, at::Tensor pval,
                                  at::Tensor ums, at::Tensor gam,
                                  int64_t Kc, bool tree) {
  chk_fb(val, "merge_fwd val");
  chk_fb(pval, "merge_fwd pval");
  const int K = val.size(-1), Np = pval.size(-1);
  const int64_t N = val.numel() / K;
  const int Ki = K - int(Kc), W = Ki + Np;
  TORCH_CHECK(idx.scalar_type() == at::kInt && idx.is_contiguous() &&
              idx.sizes() == val.sizes() &&
              pid.scalar_type() == at::kLong && pid.is_contiguous() &&
              pid.sizes() == pval.sizes() && pval.numel() == N * Np &&
              gam.scalar_type() == pval.scalar_type() && gam.numel() == 1 &&
              gam.is_cuda());
  TORCH_CHECK(Kc >= 0 && Ki > 0 && W <= WMAX, "merge_fwd: widths");
  auto lead = val.sizes().vec();
  if (tree) {
    TORCH_CHECK(Np == 64 || Np == 128, "merge_fwd: tree mean needs 64 / 128");
    lead.back() = 1;
    ums = at::empty(lead, val.options().dtype(at::kFloat));
  } else {
    TORCH_CHECK(is_f(ums) && ums.is_contiguous() && ums.numel() == N);
  }
  auto oidx = at::empty_like(idx);
  auto oval = at::empty_like(val);
  lead.back() = W;
  auto dest = at::empty(lead, idx.options().dtype(at::kShort));
  lead.pop_back();
  auto live = at::empty(lead, idx.options());
  if (N == 0) return {oidx, oval, dest, live, ums};
  auto stream = at::cuda::getCurrentCUDAStream();
  const int bt = bt_for(W);
#define MERGE_FWD(TS, TP)                                                   \
  merge_fwd_kernel<TS, TP><<<unsigned(N), bt, 0, stream>>>(                 \
      idx.data_ptr<int>(), reinterpret_cast<const TS*>(val.data_ptr()),     \
      pid.data_ptr<int64_t>(), reinterpret_cast<const TP*>(pval.data_ptr()),\
      ums.data_ptr<float>(), reinterpret_cast<const TP*>(gam.data_ptr()),   \
      oidx.data_ptr<int>(), reinterpret_cast<TS*>(oval.data_ptr()),         \
      dest.data_ptr<short>(), live.data_ptr<int>(), K, int(Kc), Np, tree);
  DISPATCH2(val, pval, MERGE_FWD)
#undef MERGE_FWD
  C10_CUDA_CHECK(cudaGetLastError());
  return {oidx, oval, dest, live, ums};
}

std::vector<at::Tensor> merge_bwd(at::Tensor dout, at::Tensor dest,
                                  at::Tensor pval, at::Tensor ums,
                                  at::Tensor gam, int64_t Kc) {
  chk_fb(dout, "merge_bwd dout");
  chk_fb(pval, "merge_bwd pval");
  const int K = dout.size(-1), Np = pval.size(-1);
  const int64_t N = dout.numel() / K;
  const int Ki = K - int(Kc), W = Ki + Np;
  TORCH_CHECK(dest.scalar_type() == at::kShort && dest.is_contiguous() &&
              dest.numel() == N * W && pval.numel() == N * Np &&
              is_f(ums) && ums.is_contiguous() && ums.numel() == N &&
              gam.scalar_type() == pval.scalar_type() && gam.numel() == 1);
  TORCH_CHECK(Kc >= 0 && Ki > 0 && W <= WMAX, "merge_bwd: widths");
  auto dval = at::empty_like(dout);
  auto dpval = at::empty_like(pval);
  auto dgam = at::empty({N}, dout.options().dtype(at::kFloat));
  if (N == 0) return {dval, dpval, dgam};
  auto stream = at::cuda::getCurrentCUDAStream();
  const int bt = bt_for(std::max(Np, K));
#define MERGE_BWD(TS, TP)                                                   \
  merge_bwd_kernel<TS, TP><<<unsigned(N), bt, 0, stream>>>(                 \
      reinterpret_cast<const TS*>(dout.data_ptr()), dest.data_ptr<short>(), \
      reinterpret_cast<const TP*>(pval.data_ptr()), ums.data_ptr<float>(),  \
      reinterpret_cast<const TP*>(gam.data_ptr()),                          \
      reinterpret_cast<TS*>(dval.data_ptr()),                               \
      reinterpret_cast<TP*>(dpval.data_ptr()), dgam.data_ptr<float>(), K,   \
      int(Kc), Np);
  DISPATCH2(dout, pval, MERGE_BWD)
#undef MERGE_BWD
  C10_CUDA_CHECK(cudaGetLastError());
  return {dval, dpval, dgam};
}

std::vector<at::Tensor> evict(at::Tensor io, at::Tensor vo, at::Tensor inew) {
  chk_fb(vo, "evict val_old");
  const int Ko = vo.size(-1), Kn = inew.size(-1);
  const int64_t n = vo.numel();
  TORCH_CHECK(io.scalar_type() == at::kInt && io.is_contiguous() &&
              io.numel() == n && inew.scalar_type() == at::kInt &&
              inew.is_contiguous() && inew.is_cuda() && Kn > 0 &&
              inew.numel() / Kn == n / Ko);
  auto out = at::empty_like(vo);
  auto gone = at::empty(vo.sizes(), vo.options().dtype(at::kBool));
  if (n == 0) return {out, gone};
  auto stream = at::cuda::getCurrentCUDAStream();
  const unsigned nb = unsigned((n + 255) / 256);
  if (is_f(vo))
    evict_kernel<float><<<nb, 256, 0, stream>>>(
        io.data_ptr<int>(), vo.data_ptr<float>(), inew.data_ptr<int>(),
        out.data_ptr<float>(), gone.data_ptr<bool>(), Ko, Kn, n);
  else
    evict_kernel<__nv_bfloat16><<<nb, 256, 0, stream>>>(
        io.data_ptr<int>(),
        reinterpret_cast<const __nv_bfloat16*>(vo.data_ptr()),
        inew.data_ptr<int>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        gone.data_ptr<bool>(), Ko, Kn, n);
  C10_CUDA_CHECK(cudaGetLastError());
  return {out, gone};
}

std::vector<at::Tensor> vmask(at::Tensor sv, at::Tensor c, at::Tensor id,
                              int64_t mc) {
  chk_fb(sv, "vmask sv");
  chk_fb(c, "vmask c");
  const int64_t n = sv.numel();
  TORCH_CHECK(id.scalar_type() == at::kInt && id.is_contiguous() &&
              id.is_cuda() && id.numel() == n && c.numel() == n);
  auto out = at::empty_like(sv);
  auto on = at::empty(sv.sizes(), sv.options().dtype(at::kBool));
  if (n == 0) return {out, on};
  auto stream = at::cuda::getCurrentCUDAStream();
  const unsigned nb = unsigned((n + 255) / 256);
#define VMASK(T, C)                                                         \
  vmask_kernel<T, C><<<nb, 256, 0, stream>>>(                               \
      reinterpret_cast<const T*>(sv.data_ptr()),                            \
      reinterpret_cast<const C*>(c.data_ptr()), id.data_ptr<int>(),         \
      reinterpret_cast<T*>(out.data_ptr()), on.data_ptr<bool>(), int(mc),   \
      n);
  DISPATCH2(sv, c, VMASK)
#undef VMASK
  C10_CUDA_CHECK(cudaGetLastError());
  return {out, on};
}

at::Tensor rho_fwd(at::Tensor x, double lo) {
  TORCH_CHECK(x.is_cuda() && is_f(x) && x.is_contiguous());
  auto out = at::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return out;
  auto stream = at::cuda::getCurrentCUDAStream();
  rho_fwd_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(
      x.data_ptr<float>(), out.data_ptr<float>(), float(lo), n);
  C10_CUDA_CHECK(cudaGetLastError());
  return out;
}

at::Tensor rho_bwd(at::Tensor x, at::Tensor dout, double lo) {
  TORCH_CHECK(x.is_cuda() && is_f(x) && x.is_contiguous() && is_f(dout) &&
              dout.is_contiguous() && dout.numel() == x.numel());
  auto dx = at::empty_like(x);
  const int64_t n = x.numel();
  if (n == 0) return dx;
  auto stream = at::cuda::getCurrentCUDAStream();
  rho_bwd_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(
      x.data_ptr<float>(), dout.data_ptr<float>(), dx.data_ptr<float>(),
      float(lo), n);
  C10_CUDA_CHECK(cudaGetLastError());
  return dx;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("vmask", &vmask, "value scores of the live core pool entries");
  m.def("rho_fwd", &rho_fwd, "decay rate from its logit, clamped");
  m.def("rho_bwd", &rho_bwd, "decay rate backward");
  m.def("evict", &evict, "values of the ids absent from a new support");
  m.def("sq", &sq, "squares in fp32");
  m.def("sq_mean", &sq_mean, "mean of squares, torch.mean's association");
  m.def("rms_fwd_tree", &rms_fwd_tree, "stream RMSNorm forward, own mean");
  m.def("rms_top_fwd", &rms_top_fwd, "RMSNorm + top core entries");
  m.def("rms_top_bwd", &rms_top_bwd, "RMSNorm + top core entries, backward");
  m.def("rms_fwd", &rms_fwd, "stream RMSNorm forward");
  m.def("rms_bwd", &rms_bwd, "stream RMSNorm backward");
  m.def("merge_fwd", &merge_fwd, "proposal merge forward");
  m.def("merge_bwd", &merge_bwd, "proposal merge backward");
}

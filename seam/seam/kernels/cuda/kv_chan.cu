// Channel-split kv_sparse read for head-labelled attention (seam/heads.py).
// The single-channel kernels (kv_intra.cu, kv_carry.cu) with one change:
// every query feature carries a key channel qch in [0, G), and the
// outputs are split by it:
//
//   intra:  A[b,w,g,i,j] = P[i,j] * sum_{k: qch[i,k]=g} qc[i,k] *
//           kc[j,k'] over key-id matches qsid[i,k] == ksid[j,k']
//   carry:  out[b,t,g,v] = sum_{f: qch[t,f]=g} qc[t,f] * S_c[row(f), v]
//
// A query's key id already names its channel (the packed (g', j) id), so
// each match belongs to exactly one channel and the total work is the
// single-channel kernels'; only the zero/write of the per-channel outputs
// scales with G. Deterministic forward (in intra_fwd_ch each warp owns
// whole channels and sums them in query order), atomics only in the
// backward's shared-row gradients; the backward's per-query / per-row
// reductions are one warp each (shuffles, no block barrier per query).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace {

// A query's CAUSAL matches: the events [lo, hi) of key `row` with token <
// bound. The events are sorted by key and, within a key, by token (the
// stable sort of the keys laid out token-major; kv_chan_cuda._chan_forward),
// so the causal ones are a prefix of the key's range and hi is one search
// on (key, token); a key has one event per token, so hi <= lo + bound. On
// text a few steps into training ~40 keys per chunk are held by most of its
// tokens and a token queries ~14 of them: the kernels walked ~7,150 events
// per token and dropped the half with a later token (step 23, 8
// sequences: intra_fwd_ch 0.53 ms, intra_bwd_ch 0.56 ms per layer).
__device__ __forceinline__ void causal_range(
    const int* __restrict__ ev_key, const int* __restrict__ ev_tok, int E,
    int row, int bound, int& lo_out, int& hi_out) {
  int lo = 0, hi = E;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (ev_key[mid] < row) lo = mid + 1; else hi = mid;
  }
  lo_out = lo;
  int lo2 = lo, hi2 = min(E, lo + bound);
  while (lo2 < hi2) {
    const int mid = (lo2 + hi2) >> 1;
    const int km = ev_key[mid];
    if (km < row || (km == row && ev_tok[mid] < bound)) lo2 = mid + 1;
    else hi2 = mid;
  }
  hi_out = lo2;
}

// timing builds: IF_MINB / IB_MINB cap the
// registers for that many blocks per SM, IF_PAD / IB_PAD add unused shared
// memory per block (fewer blocks per SM)
#ifdef IF_MINB
#define IF_LB __launch_bounds__(THREADS, IF_MINB)
#else
#define IF_LB __launch_bounds__(THREADS)
#endif
#ifdef IB_MINB
#define IB_LB __launch_bounds__(THREADS, IB_MINB)
#else
#define IB_LB __launch_bounds__(THREADS)
#endif
template <int THREADS, typename out_t>
__global__ IF_LB void intra_fwd_ch_kernel(
    const int* __restrict__ qsid,    // [B, nc, C, kq]
    const float* __restrict__ qc,    // [B, nc, C, kq]
    const int* __restrict__ qch,     // [B, nc, C, kq]
    const int* __restrict__ ev_key,  // [B, nc, E]
    const int* __restrict__ ev_tok,
    const float* __restrict__ ev_kc,
    // the events as 8-byte records (token, coefficient bits): the walk
    // read ev_tok[e], then lc[that token], then ev_kc[e]: three loads in
    // a row per match, the second waiting for the first, and took an expf
    // per match. One record load per match, and the decay factor
    // expf(lread[i] - lc[j]) of every earlier token j computed once per
    // block into shared memory (the same expf of the same argument: A is
    // bit-identical). Captured step-23 layer: 0.213 -> 0.187 ms per call
    // with the records and lc staged.
    const int* __restrict__ ev_pk,   // [B, nc, E, 2]
    const float* __restrict__ lread, // [B, nc, C]
    const float* __restrict__ lc,
    out_t* __restrict__ A,           // [B, nc, G, C, C] (the stream dtype)
    int C, int kq, int E, int G, int lag,
    // CHANNELS PER PASS: the block's accumulator holds GP channels' rows
    // and the channels are taken GP at a time (zero, walk the pass's
    // queries, write). A slot (g, j) is still summed in query order: A is
    // bit-identical for every GP. Why: this kernel's time follows the
    // number of blocks an SM holds (a block's time is its threads'
    // dependent loads and barriers; captured step-23 layer, ms per call:
    // 11 blocks 0.219, padded to 8 blocks 0.266, to 5 blocks 0.382), and
    // the [G, C] accumulator (18.4 KB at the recipe) was what limited it
    // to 11; with GP = 5 of 9 channels 16 blocks fit (the thread limit).
    int GP) {
  extern __shared__ float ism[];
  float* a_sh = ism;                            // [GP * C]
  int* rng = reinterpret_cast<int*>(a_sh + size_t(GP) * C);  // [2 * kq]
  int* chs = rng + 2 * kq;                      // [kq]
  float* wq = reinterpret_cast<float*>(chs + kq);   // [kq] query weights
  int* ord = reinterpret_cast<int*>(wq + kq);   // [kq] the live queries
  int* nlive = ord + kq;                        // [1]
  float* lcs = reinterpret_cast<float*>(nlive + 1);   // [C] decay factors
  const int i = blockIdx.x;
  const int bw = blockIdx.y;
  const int t = threadIdx.x;
  const size_t ebase = size_t(bw) * E;
  const size_t cbase = size_t(bw) * C;
  const float lr_i = lread[cbase + i];
  const size_t qbase = (size_t(bw) * C + i) * kq;
#ifdef IF_WARP_WALK
  for (int j = t; j < G * C; j += THREADS) a_sh[j] = 0.0f;
#endif
#ifdef IF_NO_EXP
  for (int j = t; j <= i; j += THREADS)
    lcs[j] = 1.0f + 0.0f * (lr_i - lc[cbase + j]);
#else
  for (int j = t; j <= i; j += THREADS)
    lcs[j] = expf(lr_i - lc[cbase + j]);
#endif
  if (t < kq) {
    int lo = 0, hi = 0;
#ifndef IF_NO_SEARCH
    causal_range(ev_key + ebase, ev_tok + ebase, E, qsid[qbase + t],
                 lag ? i + 1 : i, lo, hi);
#endif
    rng[2 * t] = lo;
    rng[2 * t + 1] = hi;
    chs[t] = qch[qbase + t];
    wq[t] = qc[qbase + t];
  }
  __syncthreads();
#ifndef IF_NO_WALK   // timing builds: stage-skipping variants
#ifdef IF_WARP_WALK
  // (the walk this replaced, kept for the bench) each warp owns whole
  // channels and walks their queries in order, so a slot (g, j) is summed
  // by one warp in query order.
  {
    const int lane = t & 31, warp = t >> 5;
    constexpr int NW = THREADS / 32;
    for (int g = warp; g < G; g += NW) {
      float* ag = a_sh + size_t(g) * C;
      for (int k = 0; k < kq; k++) {
        const float w = qc[qbase + k];
        if (w == 0.0f || chs[k] != g) continue;      // warp-uniform
        for (int e = rng[2 * k] + lane; e < rng[2 * k + 1]; e += 32) {
          const int j = ev_tok[ebase + e];
          const float p = expf(lr_i - lc[cbase + j]);
          ag[j] += w * ev_kc[ebase + e] * p;
        }
        __syncwarp();
      }
    }
  }
  __syncthreads();
#ifndef IF_NO_WRITE
  for (int x = t; x < G * C; x += THREADS) {
    const int g = x / C, j = x - g * C;
    A[((size_t(bw) * G + g) * C + i) * C + j] = out_t(a_sh[x]);
  }
#endif
#else
  // The LIVE queries (a nonzero weight and a causal match), compacted in
  // query order; every one is walked by the whole block, 128 of its events
  // per step (the matched tokens of one query are distinct: one event per
  // (token, key), so the threads never collide), with a block barrier
  // only before a query whose channel was walked since the last barrier.
  // A slot (g, j) is therefore summed in query order, as before: A is
  // bit-identical. Before (IF_WARP_WALK), each warp owned whole channels
  // and scanned all kq queries per channel with a global load each (0.08
  // of the kernel's 0.39 ms on the captured step-23 layer), and one warp
  // walked two thirds of the token's matches 32 at a time (channel 0
  // holds half of them: 0.21 ms).
  if (t < kq) {
    const bool live = wq[t] != 0.0f && rng[2 * t + 1] > rng[2 * t];
    int pos = 0;
    for (int q = 0; q < t; q++)
      pos += wq[q] != 0.0f && rng[2 * q + 1] > rng[2 * q];
    if (live) ord[pos] = t;
    if (t == kq - 1) nlive[0] = pos + live;
  }
  __syncthreads();
  for (int g0 = 0; g0 < G; g0 += GP) {
    const int ng = min(GP, G - g0);    // this pass's channels
    for (int j = t; j < ng * C; j += THREADS) a_sh[j] = 0.0f;
    __syncthreads();
    const int nl = nlive[0];
    unsigned long long seen = 0;       // channels since the last barrier
    for (int x = 0; x < nl; x++) {
      const int k = ord[x];
      const int g = chs[k] - g0;
      if (unsigned(g) >= unsigned(ng)) continue;   // another pass's
      if ((seen >> g) & 1ull) {
        __syncthreads();
        seen = 0;
      }
      seen |= 1ull << g;
      float* ag = a_sh + size_t(g) * C;
      const float w = wq[k];
      for (int e = rng[2 * k] + t; e < rng[2 * k + 1]; e += THREADS) {
#ifdef IF_EV_SPLIT   // bench: three loads and an expf per match
        const int j = ev_tok[ebase + e];         // causal (causal_range)
        const float kce = ev_kc[ebase + e];
        const float p = expf(lr_i - lc[cbase + j]);
#else
        const int2 r = reinterpret_cast<const int2*>(ev_pk)[ebase + e];
        const int j = r.x;                       // causal (causal_range)
        const float kce = __int_as_float(r.y);
        const float p = lcs[j];
#endif
        ag[j] += w * kce * p;
      }
    }
    __syncthreads();
#ifndef IF_NO_WRITE
    for (int x = t; x < ng * C; x += THREADS) {
      const int g = x / C, j = x - g * C;
      A[((size_t(bw) * G + g0 + g) * C + i) * C + j] = out_t(a_sh[x]);
    }
#endif
    __syncthreads();
  }
#endif
#else
  // (IF_NO_WALK: the staging and the write alone)
  for (int j = t; j < G * C; j += THREADS) a_sh[j] = 0.0f;
  __syncthreads();
#ifndef IF_NO_WRITE
  for (int x = t; x < G * C; x += THREADS) {
    const int g = x / C, j = x - g * C;
    A[((size_t(bw) * G + g) * C + i) * C + j] = out_t(a_sh[x]);
  }
#endif
#endif
}

template <int THREADS>
__global__ IB_LB void intra_bwd_ch_kernel(
    const int* __restrict__ qsid, const float* __restrict__ qc,
    const int* __restrict__ qch,
    const int* __restrict__ ev_key, const int* __restrict__ ev_tok,
    const float* __restrict__ ev_kc, const float* __restrict__ lread,
    const float* __restrict__ lc, const float* __restrict__ dA,
    float* __restrict__ dqc,         // [B, nc, C, kq]
    float* __restrict__ dev_kc,      // [B, nc, E] atomicAdd
    float* __restrict__ dlread,      // [B, nc, C]
    float* __restrict__ dlc,         // [B, nc, C] atomicAdd
    int C, int kq, int E, int G, int lag) {
  extern __shared__ float ism[];
  float* da_sh = ism;                           // [G * C]
  float* red = da_sh + size_t(G) * C;           // [THREADS]
  int* rng = reinterpret_cast<int*>(red + THREADS);  // [2 * kq]
  int* chs = rng + 2 * kq;                      // [kq]
  const int i = blockIdx.x;
  const int bw = blockIdx.y;
  const int t = threadIdx.x;
  const size_t ebase = size_t(bw) * E;
  const size_t cbase = size_t(bw) * C;
  const float lr_i = lread[cbase + i];
  // the token's rows of dA, their causal part only (j <= i): the rest is
  // never read (causal_range) nor written (kv_chan_tri
  // _intra_bwd_gather_sp); dA is [B, nc, G, C, C] fp32, 151 MB at the
  // recipe, and this is its one full read
#ifndef IB_NO_STAGE   // timing builds: stage-skipping variants
  for (int g = 0; g < G; g++) {
    const float* dai = dA + ((size_t(bw) * G + g) * C + i) * C;
    for (int j = t; j <= i; j += THREADS) da_sh[g * C + j] = dai[j];
  }
#endif
  const size_t qbase = (size_t(bw) * C + i) * kq;
  if (t < kq) {
    int lo, hi;
    causal_range(ev_key + ebase, ev_tok + ebase, E, qsid[qbase + t],
                 lag ? i + 1 : i, lo, hi);
    rng[2 * t] = lo;
    rng[2 * t + 1] = hi;
    chs[t] = qch[qbase + t];
  }
  __syncthreads();
  // one warp per query (shuffle reduction for dqc): a block-wide tree
  // reduction per query was a block barrier chain per query.
  // The decay gradients are not accumulated per match: with a = kc_e p w g
  // the match's term, d lread[i] = sum_k w_k dqc[i, k] (written below, in
  // query order) and d lc[j] = -sum over token j's events of kc_e *
  // dev_kc[e] (the caller's, from the finished dev_kc): the same sums
  // regrouped, equal at fp32 rounding. Per match that was a second global
  // atomic, on an address shared by every later token (dlc[j]), and a
  // block-wide reduction per token.
#ifdef IB_DLC_ATOMIC   // bench: the per-match accumulation (the reference)
  float dlr = 0.0f;
#endif
  const int lane = t & 31, warp = t >> 5;
  constexpr int NW = THREADS / 32;
  for (int k = warp; k < kq; k += NW) {
    const float w = qc[qbase + k];
    const float* das = da_sh + size_t(chs[k]) * C;
    float part = 0.0f;
#ifndef IB_NO_WALK
    for (int e = rng[2 * k] + lane; e < rng[2 * k + 1]; e += 32) {
      const int j = ev_tok[ebase + e];           // causal (causal_range)
      const float p = expf(lr_i - lc[cbase + j]);
      const float g = das[j];
      const float kcp = ev_kc[ebase + e] * p;
      part += kcp * g;
      if (w != 0.0f) {
        const float wg = w * g;
#ifndef IB_NO_ATOM
        atomicAdd(&dev_kc[ebase + e], p * wg);
#endif
#ifdef IB_DLC_ATOMIC
        const float a = kcp * wg;
        dlr += a;
        atomicAdd(&dlc[cbase + j], -a);
#endif
      }
    }
#endif
    for (int o = 16; o > 0; o >>= 1)
      part += __shfl_down_sync(0xffffffff, part, o);
    if (lane == 0) {
      dqc[qbase + k] = part;
      red[k] = w * part;
    }
  }
  __syncthreads();
#ifdef IB_DLC_ATOMIC
  red[t] = dlr;
  __syncthreads();
  for (int s = THREADS / 2; s > 0; s >>= 1) {
    if (t < s) red[t] += red[t + s];
    __syncthreads();
  }
  if (t == 0) dlread[cbase + i] = red[0];
#else
  if (t == 0) {
    float sum = 0.0f;
    for (int k = 0; k < kq; k++) sum += red[k];
    dlread[cbase + i] = sum;
  }
#endif
}

// The intra read's backward at each token's SELECTED value slots, and the
// match gradients it feeds, in one kernel per (sequence, chunk, token):
//   da_g[i, j]   = sum_u dz_g[i, vs[j, u]] * vc[j, u]          (j <= i)
//   part[i, j, u] = sum_g A_g[i, j] * dz_g[i, vs[j, u]]
// (dz_g[i, v] = dzz[i, g, pos[i, v]], 0 where slot v is not among token
// i's selected ones), then intra_bwd_ch's walk over the token's matches on
// da, which stays in shared memory. part [B, nc, C, C * nu] is summed over
// i by the caller (the value coefficients' gradient).
// Before, kv_chan_tri._intra_bwd_gather_sp wrote da to a dA buffer [B, nc,
// G, C, C] fp32 (151 MB per layer at the recipe; ~9 KB per token written
// there and read back by intra_bwd_ch): 5.1 + 5.1 ms per micro-batch for
// the two kernels at step 23. Here the token's A rows are staged where da
// goes (each (g, j) slot is read and then overwritten by the thread that
// owns write j), with 16-byte loads, as the dzz rows are (a block's time
// is its threads' dependent loads; see chunk_read_kernel's W).
// The sums run in another order than the Triton kernel's (u ascending per
// da, g ascending per part): equal at fp32 rounding.
// SEAM_INTRA_BWD_REF=1 keeps the two kernels.
#ifdef IS_MINB
#define IS_LB __launch_bounds__(THREADS, IS_MINB)
#else
#define IS_LB __launch_bounds__(THREADS)
#endif
template <int THREADS, typename scalar_t>
__global__ IS_LB void intra_bwd_sel_kernel(
    const int* __restrict__ qsid, const float* __restrict__ qc,
    const int* __restrict__ qch,
    const int* __restrict__ ev_key, const int* __restrict__ ev_tok,
    const float* __restrict__ ev_kc, const float* __restrict__ lread,
    const float* __restrict__ lc,
    const int* __restrict__ ev_pk,       // [B, nc, E, 2] (see intra_fwd_ch)
    const short* __restrict__ pos,       // [B, T, Nv]
    const scalar_t* __restrict__ dzz,    // [B, T, G, KV]
    const scalar_t* __restrict__ A,      // [B, nc, G, C, C]
    const int* __restrict__ vs,          // [nc, B, C, nu]
    const scalar_t* __restrict__ vc,     // [nc, B, C, nu]
    float* __restrict__ dqc,             // [B, nc, C, kq]
    float* __restrict__ dev_kc,          // [B, nc, E] atomicAdd
    float* __restrict__ dlread,          // [B, nc, C]
    float* __restrict__ part,            // [B, nc, C, C * nu]
    int C, int kq, int E, int G, int lag, int nc, int B, int Nv, int KV,
    int nu,
    int wide) {      // bit 0: A / dzz rows by 16-byte loads; bit 1: a
                     // write's nu = 4 slots and coefficients by one load
  constexpr int NUM = 8;                        // nu <= NUM
  extern __shared__ float ism[];
  float* da_sh = ism;                           // [G * C]: A, then da
  float* red = da_sh + size_t(G) * C;           // [kq]
  int* rng = reinterpret_cast<int*>(red + kq);  // [2 * kq]
  int* chs = rng + 2 * kq;                      // [kq]
  float* pds = reinterpret_cast<float*>(chs + kq);     // [C] decay factors
  scalar_t* dzs = reinterpret_cast<scalar_t*>(pds + C);    // [G * KV]
  const int i = blockIdx.x;
  const int bw = blockIdx.y;
  const int t = threadIdx.x;
  const int b = bw / nc, w = bw - b * nc;
  const size_t tok = (size_t(b) * nc + w) * C + i;       // b * T + w * C + i
  const size_t ebase = size_t(bw) * E;
  const size_t cbase = size_t(bw) * C;
  const float lr_i = lread[cbase + i];
  // the token's dzz rows [G, KV]
  {
    const scalar_t* src = dzz + tok * G * KV;
    const int n = G * KV;
    if ((wide & 1) && sizeof(scalar_t) == 2 && (n & 7) == 0) {
      const uint4* s4 = reinterpret_cast<const uint4*>(src);
      uint4* d4 = reinterpret_cast<uint4*>(dzs);
      for (int x = t; x < (n >> 3); x += THREADS) d4[x] = s4[x];
    } else {
      for (int x = t; x < n; x += THREADS) dzs[x] = src[x];
    }
  }
  // the token's rows of A, their causal part (j <= i), as floats where da
  // will go
#ifndef IS_NO_STAGE
  for (int g = 0; g < G; g++) {
    const scalar_t* ai = A + ((size_t(bw) * G + g) * C + i) * C;
    float* dst = da_sh + size_t(g) * C;
    if ((wide & 1) && sizeof(scalar_t) == 2) {
      const uint4* a4 = reinterpret_cast<const uint4*>(ai);
      for (int q = t; q <= (i >> 3); q += THREADS) {
        const uint4 v = a4[q];
        const unsigned wd[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int e = 0; e < 4; e++) {
          scalar_t lo, hi;
          const unsigned short ul = (unsigned short)(wd[e] & 0xffffu);
          const unsigned short uh = (unsigned short)(wd[e] >> 16);
          memcpy(&lo, &ul, 2);
          memcpy(&hi, &uh, 2);
          dst[8 * q + 2 * e] = float(lo);
          dst[8 * q + 2 * e + 1] = float(hi);
        }
      }
    } else {
      for (int j = t; j <= i; j += THREADS) dst[j] = float(ai[j]);
    }
  }
#endif
  // the decay factor of every earlier token, once per block (the walk
  // took an expf and a dependent load of lc per match; intra_fwd_ch)
  for (int j = t; j <= i; j += THREADS) pds[j] = expf(lr_i - lc[cbase + j]);
  const size_t qbase = (size_t(bw) * C + i) * kq;
  if (t < kq) {
    int lo, hi;
    causal_range(ev_key + ebase, ev_tok + ebase, E, qsid[qbase + t],
                 lag ? i + 1 : i, lo, hi);
    rng[2 * t] = lo;
    rng[2 * t + 1] = hi;
    chs[t] = qch[qbase + t];
    red[t] = qc[qbase + t];           // the weight, until the walk is done
  }
  __syncthreads();
  // the writes j = t, t + THREADS, ...: their da for every channel and
  // their part row; writes after the token (j > i) get a zero part row
  {
    const size_t vbase = (size_t(w) * B + b) * C * nu;
    const size_t pbase = (size_t(bw) * C + i) * (size_t(C) * nu);
    const short* prow = pos + tok * Nv;
    for (int j = t; j < C; j += THREADS) {
      float acc[NUM];
#pragma unroll
      for (int u = 0; u < NUM; u++) acc[u] = 0.0f;
#ifndef IS_NO_GATHER
      if (j <= i) {
        int p[NUM];
        float vcv[NUM];
#pragma unroll
        for (int u = 0; u < NUM; u++) {
          p[u] = -1;
          vcv[u] = 0.0f;
        }
        if ((wide & 2) && sizeof(scalar_t) == 2) {
          // nu = 4: the write's slots in one 16-byte load, its
          // coefficients in one 8-byte load
          const int4 v4 =
              reinterpret_cast<const int4*>(vs + vbase)[j];
          const uint2 c2 =
              reinterpret_cast<const uint2*>(vc + vbase)[j];
          p[0] = prow[v4.x];
          p[1] = prow[v4.y];
          p[2] = prow[v4.z];
          p[3] = prow[v4.w];
          const unsigned short cb[4] = {
              (unsigned short)(c2.x & 0xffffu), (unsigned short)(c2.x >> 16),
              (unsigned short)(c2.y & 0xffffu), (unsigned short)(c2.y >> 16)};
#pragma unroll
          for (int u = 0; u < 4; u++) {
            scalar_t x;
            memcpy(&x, &cb[u], 2);
            vcv[u] = float(x);
          }
        } else {
#pragma unroll
          for (int u = 0; u < NUM; u++) {
            if (u < nu) {
              p[u] = prow[vs[vbase + size_t(j) * nu + u]];
              vcv[u] = float(vc[vbase + size_t(j) * nu + u]);
            }
          }
        }
        for (int g = 0; g < G; g++) {
          const float a = da_sh[g * C + j];
          const scalar_t* dzg = dzs + g * KV;
          float da = 0.0f;
#pragma unroll
          for (int u = 0; u < NUM; u++) {
            if (u < nu && p[u] >= 0) {
              const float dz = float(dzg[p[u]]);
              da += dz * vcv[u];
              acc[u] += a * dz;
            }
          }
          da_sh[g * C + j] = da;
        }
      }
#endif
      float* po = part + pbase + size_t(j) * nu;
      if (nu == 4) {
        *reinterpret_cast<float4*>(po) =
            make_float4(acc[0], acc[1], acc[2], acc[3]);
      } else {
#pragma unroll
        for (int u = 0; u < NUM; u++)
          if (u < nu) po[u] = acc[u];
      }
    }
  }
  __syncthreads();
  // one warp per query over its causal matches (intra_bwd_ch_kernel)
  const int lane = t & 31, warp = t >> 5;
  constexpr int NW = THREADS / 32;
  for (int k = warp; k < kq; k += NW) {
    const float wk = red[k];
    const float* das = da_sh + size_t(chs[k]) * C;
    float pt = 0.0f;
#ifndef IS_NO_WALK
    for (int e = rng[2 * k] + lane; e < rng[2 * k + 1]; e += 32) {
      const int2 r = reinterpret_cast<const int2*>(ev_pk)[ebase + e];
      const int j = r.x;                         // causal (causal_range)
      const float pd = pds[j];
      const float g = das[j];
      const float kcp = __int_as_float(r.y) * pd;
      pt += kcp * g;
      if (wk != 0.0f) atomicAdd(&dev_kc[ebase + e], pd * (wk * g));
    }
#endif
    for (int o = 16; o > 0; o >>= 1)
      pt += __shfl_down_sync(0xffffffff, pt, o);
    if (lane == 0) {
      dqc[qbase + k] = pt;
      red[k] = wk * pt;
    }
  }
  __syncthreads();
  if (t == 0) {
    float sum = 0.0f;
    for (int k = 0; k < kq; k++) sum += red[k];
    dlread[cbase + i] = sum;
  }
}

template <int THREADS>
__global__ __launch_bounds__(THREADS) void carry_fwd_ch_kernel(
    const int* __restrict__ sid, const float* __restrict__ sc,
    const long* __restrict__ qsid,   // [B, c, kq]
    const float* __restrict__ qc,
    const int* __restrict__ qch,
    float* __restrict__ out,         // [B, c, G, n1v]
    int c, int kq, int R, int Nk1, int n1v, int G) {
  extern __shared__ float acc[];               // [n1v]
  const int b = blockIdx.y;
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const size_t qbase = (size_t(b) * c + t) * kq;
  for (int g = 0; g < G; g++) {
    for (int v = tid; v < n1v; v += THREADS) acc[v] = 0.0f;
    __syncthreads();
    for (int row = 0; row < kq; row++) {
      const float w = qc[qbase + row];
      if (w != 0.0f && qch[qbase + row] == g) {
        const long rr = qsid[qbase + row];
        const size_t sbase = (size_t(b) * Nk1 + rr) * R;
        for (int e = tid; e < R; e += THREADS) {
          const int vs = sid[sbase + e];
          if (vs < n1v) acc[vs] += w * sc[sbase + e];
        }
        __syncthreads();
      }
    }
    float* o = out + ((size_t(b) * c + t) * G + g) * n1v;
    for (int v = tid; v < n1v; v += THREADS) o[v] = acc[v];
    __syncthreads();
  }
}

template <int THREADS>
__global__ __launch_bounds__(THREADS) void carry_bwd_ch_kernel(
    const int* __restrict__ sid, const float* __restrict__ sc,
    const long* __restrict__ qsid, const float* __restrict__ qc,
    const int* __restrict__ qch,
    const float* __restrict__ dout,  // [B, c, G, n1v]
    float* __restrict__ dqc,         // [B, c, kq]
    float* __restrict__ dsc,         // [B, Nk1, R] atomicAdd
    int c, int kq, int R, int Nk1, int n1v, int G) {
  extern __shared__ float sdz[];               // [n1v] + [THREADS]
  float* red = sdz + n1v;
  const int b = blockIdx.y;
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const size_t qbase = (size_t(b) * c + t) * kq;
  for (int g = 0; g < G; g++) {
    const float* dz = dout + ((size_t(b) * c + t) * G + g) * n1v;
    __syncthreads();
    for (int v = tid; v < n1v; v += THREADS) sdz[v] = dz[v];
    __syncthreads();
    // one warp per query row (shuffle reduction for dqc) instead of a
    // block-wide tree reduction, with its barriers, per row
    const int lane = tid & 31, warp = tid >> 5;
    for (int row = warp; row < kq; row += THREADS / 32) {
      if (qch[qbase + row] != g) continue;     // uniform across the warp
      const long rr = qsid[qbase + row];
      const float w = qc[qbase + row];
      const size_t sbase = (size_t(b) * Nk1 + rr) * R;
      float part = 0.0f;
      for (int e = lane; e < R; e += 32) {
        const int vs = sid[sbase + e];
        if (vs < n1v) {
          const float gg = sdz[vs];
          part += gg * sc[sbase + e];
          if (w != 0.0f) atomicAdd(&dsc[sbase + e], w * gg);
        }
      }
      for (int o = 16; o > 0; o >>= 1)
        part += __shfl_down_sync(0xffffffff, part, o);
      if (lane == 0) dqc[qbase + row] = part;
    }
  }
}

// Fused finish of a chunk's scores: Z[b, t0+t, g, v] = zin[b, g, t, v]
// + rscale[b, t0+t] * carry(b, t, g, v) for v < n1v (carry omitted when
// has_carry == 0), written in the score dtype. zin is the intra-chunk
// read (the bmm output, [B, G, c, n1v]); one CTA per (b, t).
template <int THREADS, typename scalar_t>
__global__ __launch_bounds__(THREADS) void carry_into_kernel(
    const int* __restrict__ sid, const float* __restrict__ sc,
    const long* __restrict__ qsid, const float* __restrict__ qc,
    const int* __restrict__ qch,
    const scalar_t* __restrict__ zin,   // [B, G, c, n1v]
    const float* __restrict__ rscale,   // [B, T]
    scalar_t* __restrict__ Z,           // [B, T, G, Nv]
    int c, int kq, int R, int Nk1, int n1v_all, int G, int T, int Nv,
    int t0, int has_carry, int inplace, const int* __restrict__ nused) {
  extern __shared__ float acc[];               // [n1v]
  const int b = blockIdx.y;
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  // in place, Z past sequence b's written slots is already zero (the
  // intra GEMM wrote it) and the carry never lands there
  const int n1v = (inplace && nused) ? min(n1v_all, nused[b]) : n1v_all;
  const size_t qbase = (size_t(b) * c + t) * kq;
  const float rs = has_carry ? rscale[size_t(b) * T + t0 + t] : 0.0f;
  // vectorized zero fill (float4) when the padded width fits the buffer
  const int n4 = (n1v + 3) >> 2;
  const bool vec_zero = (n4 << 2) <= n1v_all;
  for (int g = 0; g < G; g++) {
    if (vec_zero) {
      float4* a4 = reinterpret_cast<float4*>(acc);
      for (int v = tid; v < n4; v += THREADS)
        a4[v] = make_float4(0.f, 0.f, 0.f, 0.f);
    } else {
      for (int v = tid; v < n1v; v += THREADS) acc[v] = 0.0f;
    }
    __syncthreads();
    if (has_carry) {
      for (int row = 0; row < kq; row++) {
        const float w = qc[qbase + row];
        if (w != 0.0f && qch[qbase + row] == g) {
          const long rr = qsid[qbase + row];
          const size_t sbase = (size_t(b) * Nk1 + rr) * R;
          for (int e = tid; e < R; e += THREADS) {
            const int vs = sid[sbase + e];
            if (vs < n1v) acc[vs] += w * sc[sbase + e];
          }
          __syncthreads();
        }
      }
    }
    scalar_t* o = Z + ((size_t(b) * T + t0 + t) * G + g) * Nv;
    // inplace: the intra read is already in Z (kv_chan_tri.intra_gemm_into).
    // (Writing back only the slots the carry touches, <= kq * R of G * n1v,
    // was SLOWER: scattered 2-byte writes plus a second barrier pass per
    // channel cost more than this coalesced full-row rewrite; scan fwd+bwd
    // 7.79 -> 8.02 ms per layer at B = 16. Also slower: one warp per
    // channel with its own accumulator and no block barriers, 8.47 ms (the
    // row rewrite wants the whole block); 256 threads per block, 8.15 ms.)
    const scalar_t* zi = inplace ? o
        : zin + ((size_t(b) * G + g) * c + t) * n1v;
    if (inplace && sizeof(scalar_t) == 2 && (Nv & 3) == 0) {
      // four 2-byte scores per thread and access (same per-element math;
      // one per thread 0.93 ms, two 0.81)
      const int n4v = n1v >> 2;
      for (int v4 = tid; v4 < n4v; v4 += THREADS) {
        const int v = v4 << 2;
        uint2 w = reinterpret_cast<const uint2*>(o)[v4];
        unsigned short u[4] = {
            (unsigned short)(w.x & 0xffffu), (unsigned short)(w.x >> 16),
            (unsigned short)(w.y & 0xffffu), (unsigned short)(w.y >> 16)};
#pragma unroll
        for (int q = 0; q < 4; q++) {
          scalar_t z;
          memcpy(&z, &u[q], 2);
          z = scalar_t(float(z) + rs * acc[v + q]);
          memcpy(&u[q], &z, 2);
        }
        w.x = unsigned(u[0]) | (unsigned(u[1]) << 16);
        w.y = unsigned(u[2]) | (unsigned(u[3]) << 16);
        reinterpret_cast<uint2*>(o)[v4] = w;
      }
      for (int v = (n4v << 2) + tid; v < n1v; v += THREADS)
        o[v] = scalar_t(float(o[v]) + rs * acc[v]);
    } else {
      for (int v = tid; v < n1v; v += THREADS)
        o[v] = scalar_t(float(zi[v]) + rs * acc[v]);
    }
    __syncthreads();
  }
}

// One chunk's scores, both reads in one pass per (token, channel):
// Z[b, t0+t, g, v] = carry(b, t, g, v; rscale folded into each row's
// weight) + intra(b, t, g, v) for
// v < n1v (the sequence's used slots), 0 for v >= n1v up to Nv. The intra
// read sum_s A_g[t, s] Vw[s, v] is taken from the nonzero entries of the
// match row A_g[t, :t] (one warp, ascending s; a token's nu value slots are
// distinct, so its lanes never collide): Vw has nu nonzeros per row, so
// this is the ~0.1%-dense GEMM without the GEMM. Each row is written once
// (no read-back), zeros included. Deterministic. (Also accumulating the
// decode's selection key sum_g |Z| here, to drop abs_sum_channels' read of
// Z, was a wash or worse: 32 per-thread registers 1.05 -> 1.44 ms per
// layer against the 0.35 ms pass it saves; the sums in shared memory,
// bank-conflicted, 2.1 ms.)
// CR_MINB: the blocks per SM the register allocation aims at (a cap of
// 65,536 / (CR_MINB * THREADS) registers per thread). With the window
// sized by the slots in use the block's shared memory allows 9-10 blocks
// and the registers decide: captured step-23 chunks (first chunk / chunk
// with a carry), ms per call: no cap 0.226 / 0.297 (8 blocks fit), 9
// 0.222 / 0.294, 10 0.221 / 0.290, 12 0.268 / 0.345 and 14 0.285 / 0.362
// (spills), 1 (the compiler takes all it likes) 0.286 / 0.386.
#ifndef CR_MINB
#define CR_MINB 10
#endif
template <int THREADS, typename scalar_t>
__global__ __launch_bounds__(THREADS, CR_MINB) void chunk_read_kernel(
    const int* __restrict__ sid, const float* __restrict__ sc,
    const long* __restrict__ qsid, const float* __restrict__ qc,
    const int* __restrict__ qch,
    const scalar_t* __restrict__ A,     // [B, G, c, c], batch stride sa_b
    long long sa_b,
    const int* __restrict__ vs,         // [B, c, nu] value slots
    const scalar_t* __restrict__ vcw,   // [B, c, nu] value coefficients
    const float* __restrict__ rscale,   // [B, T]
    scalar_t* __restrict__ Z,           // [B, T, G, Nv]
    int c, int kq, int R, int Nk1, int n1v_all, int G, int T, int Nv,
    int t0, int nu, int has_carry, const int* __restrict__ nused, int nb,
    // every chunk's value writes in (slot, token) order (kv_prep.cu
    // writes_by_slot), or w_vs == nullptr for the walk over the match
    // row's nonzeros
    const int* __restrict__ w_vs,        // [B, T * nu] slot << 15 | token
    const float* __restrict__ w_c,       // [B, T * nu] coefficient
    int jch,                             // the chunk's index
    // PACKED STATE (qn != nullptr; kv_prep.cu state_pack): sid / sc are
    // [B, Lp] with every key row's live entries contiguous, qsid holds
    // each query's offset into its sequence's entries and qn its row's
    // entry count (0: the key holds nothing). The dense state [B, Nk + 1,
    // R] is 268 MB at the recipe for at most C * kk * nu entries per
    // sequence (4 MB for 8 sequences). Same entries in the same order: Z
    // is bit-identical. (What it buys is outside this kernel: no fills and
    // row copies of the dense state, no rebuild of it in the backward:
    // 2,220 -> 2,170 ms per step; this kernel's time did not move.)
    const int* __restrict__ qn, long long Lp,
    // zmin > 0: the caller reads a token's scores only below max(slots in
    // use, zmin) (scan_select.cu), so the zeros past that are not written
    int zmin,
    // THE ACCUMULATOR'S WINDOW: W floats (a multiple of 4) hold the scores
    // of W value slots. A sequence with more slots in use (nused[b] > W)
    // takes each channel in several passes over windows of W slots, every
    // pass doing the channel's whole carry and intra read and keeping the
    // terms of its window: the same terms in the same order per slot, so Z
    // is bit-identical for every W. Why: a block's time here is latency
    // (the dependent loads and barriers of its 4 warps), not issue slots,
    // so the kernel's time follows the number of blocks an SM holds, and
    // that is set by the block's shared memory. Captured step-23 chunks,
    // 8 sequences: with the accumulator at its
    // bound (n1v_all = 2,048 / 4,096 floats, 6 / 5 blocks per SM) 0.253 /
    // 0.405 ms per call; padded with unused shared memory to 5 / 4 blocks
    // 0.288 / 0.464, to 3 blocks 0.431 / 0.617; sized by the slots in use
    // (521 / 858 of them, 8 blocks) 0.220 / 0.309. The caller sizes W from
    // the slot counts of earlier calls (kv_chan_cuda.read).
    int W,
    // 16-BYTE LOADS (bit 0: a thread's slice of the sorted writes, bit 1:
    // the match row; set by the launcher where they are aligned): a
    // thread's slice was 2 * seg loads in a row and its part of the match
    // row up to 4 per channel; with 16-byte loads (4 slice entries, 8 bf16
    // match values) the captured calls read 0.221 / 0.289 -> 0.197 / 0.268
    // ms for the slices alone. The same values: bit-identical.
    int wide) {
  // shared: [W] accumulator | [c] the A row | with w_vs [seg * THREADS]
  // ints + floats (the slices) | [THREADS] hp | the token's queries (kq
  // each: weight, channel, row offset, entry count) | [G + 1] | bytes: [kq]
  // row order, [THREADS] hf. (The query arrays were static [256]s: 6 KB
  // of the block's 28-41.)
  extern __shared__ float acc[];
  float* as = acc + W;
  __shared__ float xs[32];
  const int ncw = c * nu;                // writes per chunk
  const int seg = (ncw + THREADS - 1) / THREADS;
  const int nsl = w_vs != nullptr ? seg * THREADS : 0;
  int* svs = reinterpret_cast<int*>(as + c);
  float* swc = as + c + nsl;
  float* hp = swc + nsl;                 // a slice's sum for an earlier owner
  // the token's queries, staged once for all channels
  float* qw_s = hp + THREADS;
  int* qch_s = reinterpret_cast<int*>(qw_s + kq);
  int* qoff_s = qch_s + kq;              // the row's first entry in sid / sc
  int* qn_s = qoff_s + kq;               // ... and its entry count
  // the carry's rows by channel: ord_s[cs_s[g] .. cs_s[g + 1]) are channel
  // g's queries with a nonzero weight and a non-empty row, in query order
  int* cs_s = qn_s + kq;
  unsigned char* ord_s = reinterpret_cast<unsigned char*>(cs_s + G + 1);
  unsigned char* hf = ord_s + kq;        // ... whose slot runs on further
  const int b = blockIdx.y;
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int n1v = nused ? min(n1v_all, nused[b]) : n1v_all;
  const int n1p = (n1v + 3) & ~3;        // ... to a multiple of 4
  const size_t qbase = (size_t(b) * c + t) * kq;
  const float rs = has_carry ? rscale[size_t(b) * T + t0 + t] : 0.0f;
  const size_t sbase0 = qn != nullptr ? size_t(b) * Lp
                                      : size_t(b) * Nk1 * R;
  if (has_carry) {
    for (int r = tid; r < kq; r += THREADS) {
      qw_s[r] = rs * qc[qbase + r];   // the read decay folded in
      qch_s[r] = qch[qbase + r];
      if (qn != nullptr) {
        qoff_s[r] = int(qsid[qbase + r]);
        qn_s[r] = qn[qbase + r];
      } else {
        qoff_s[r] = int(qsid[qbase + r]) * R;
        qn_s[r] = R;
      }
    }
    __syncthreads();
    // The rows in (channel, query) order, built once per token: every
    // thread of the block scanning the token's kq queries for each of the
    // G channels WAS the carry's cost (captured step-23 chunk: 0.49 ms of
    // the kernel's 0.78, unchanged without the state's loads, without the
    // adds and without the barriers between rows: 9 x 64 steps of three
    // shared loads on 128 threads per token). Here a query's thread counts
    // the live queries ordered before it once, and each channel walks its
    // slice of the list. The rows and their order are unchanged.
    for (int r = tid; r < kq; r += THREADS) {
      const bool live = qw_s[r] != 0.0f && qn_s[r] > 0;
      if (live) {
        const int g = qch_s[r];
        int pos = 0;
        for (int q = 0; q < kq; q++) {
          const bool lq = qw_s[q] != 0.0f && qn_s[q] > 0;
          pos += lq && (qch_s[q] < g || (qch_s[q] == g && q < r));
        }
        ord_s[pos] = (unsigned char)r;
      }
    }
    for (int g = tid; g <= G; g += THREADS) {
      int n = 0;
      for (int q = 0; q < kq; q++)
        n += qw_s[q] != 0.0f && qn_s[q] > 0 && qch_s[q] < g;
      cs_s[g] = n;
    }
  }
  // SLICES (w_vs != nullptr): the intra read over the chunk's value writes
  // sorted by (slot, token). On text a few steps into training the match
  // rows are ~80% dense (the positional channels' keys match most earlier
  // tokens: ~1,800 nonzeros per token over the 9 channels at step 23,
  // against a handful on random tokens), and the walk over a row's
  // nonzeros (below, w_vs == nullptr), one warp taking 32 / nu nonzeros
  // per step, was 45 of this kernel's 53 ms per micro-batch at 8
  // sequences. Here the block stages the chunk's sorted writes once for
  // all channels, every thread owns a fixed slice of them (c * nu /
  // THREADS: 16 at the recipe) and sums each slot's writes s <= t in its
  // slice in token order. A slot's sum is added to acc by the thread whose
  // slice holds the slot's FIRST write; where a slot's writes run on into
  // later slices, those slices' sums wait in hp[] and that thread adds
  // them in slice order after a barrier. (One thread per slot, each
  // walking all of its slot's writes, was no faster than the walk, 1.0 ms
  // per call: one value slot is written by nearly every token of a chunk
  // and two more by ~200, so a few threads ran serial chains of hundreds
  // of global loads.) Deterministic, no atomics: per slot the carry, then
  // its slices' sums in order, each the products in token order. The walk
  // adds the same products grouped by its steps: equal at fp32 rounding,
  // not bit for bit (after the cast to bf16, 1 entry in 1.5e8 differed by
  // one ulp on captured step-23 chunks).
  // the slices, staged slice-major: entry i of thread tid's slice at
  // [i * THREADS + tid], so a warp's loads of entry i fall in 32 distinct
  // banks (thread-major, [tid * seg + i], was a 16-way bank conflict on
  // every load: 0.33 ms of intra read per call against the walk's 0.93).
  // NEGATIVES (captured step-23 chunks): loading the slices
  // coalesced (thread tid takes entries tid, tid + THREADS, ...; the
  // neighbours' entries for the flags from shared memory after a barrier)
  // 0.254 / 0.405 against 0.254 / 0.388 ms; 256 threads per block with
  // half-length slices 0.303 / 0.463 against 0.253 / 0.405, 512 threads
  // 0.835 / 1.086; one accumulator PER CHANNEL for as many channels as fit
  // a budget, a pass over the slices adding each entry's product for all
  // of the pass's channels and the carry applying the k-th row of every
  // channel in one step (bit-identical; 9 passes -> 1-3): 0.295-0.305 /
  // 0.477 against 0.253 / 0.405, its larger block (per-channel match rows
  // and run-on sums) costs more blocks per SM than the passes save.
  const int q0 = min(ncw, tid * seg), q1 = min(ncw, q0 + seg);
  const int sl_n = q1 - q0;
  bool sl_cont = false, sl_own = false;
  if (w_vs != nullptr) {
    const size_t base = (size_t(b) * (T / c) + jch) * ncw;
    if (wide & 1) {
      // the slice by 16-byte loads, the neighbours' entries for the flags
      // from the staged slices after a barrier
      const int4* v4 = reinterpret_cast<const int4*>(w_vs + base + q0);
      const float4* c4 = reinterpret_cast<const float4*>(w_c + base + q0);
      for (int i4 = 0; i4 < (sl_n >> 2); i4++) {
        const int4 a = v4[i4];
        const float4 x = c4[i4];
        const int i = i4 << 2;
        svs[i * THREADS + tid] = a.x;
        svs[(i + 1) * THREADS + tid] = a.y;
        svs[(i + 2) * THREADS + tid] = a.z;
        svs[(i + 3) * THREADS + tid] = a.w;
        swc[i * THREADS + tid] = x.x;
        swc[(i + 1) * THREADS + tid] = x.y;
        swc[(i + 2) * THREADS + tid] = x.z;
        swc[(i + 3) * THREADS + tid] = x.w;
      }
      for (int i = sl_n & ~3; i < sl_n; i++) {
        svs[i * THREADS + tid] = w_vs[base + q0 + i];
        swc[i * THREADS + tid] = w_c[base + q0 + i];
      }
    } else {
      for (int i = 0; i < sl_n; i++) {
        svs[i * THREADS + tid] = w_vs[base + q0 + i];
        swc[i * THREADS + tid] = w_c[base + q0 + i];
      }
    }
    __syncthreads();
    bool full = false;
    if (sl_n) {
      // the slice starts inside a slot's writes / ends inside one (every
      // slice before this one is full: its last entry is entry seg - 1)
      const int vf = svs[tid] >> 15;
      const int vl = svs[(sl_n - 1) * THREADS + tid] >> 15;
      sl_cont = q0 > 0 &&
          (svs[(seg - 1) * THREADS + tid - 1] >> 15) == vf;
      const bool tail = q1 < ncw && (svs[tid + 1] >> 15) == vl;
      full = sl_cont && tail && vf == vl;       // sorted: a single slot
      sl_own = tail && !(sl_cont && vf == vl);
    }
    hf[tid] = full;
    hp[tid] = 0.0f;
  }
  const int nwv = zmin > 0 ? min(Nv, max(n1v, zmin)) : Nv;
  for (int g = 0; g < G; g++) {
    // the match row A_g[t, :t] staged by the whole block (warp 0 alone
    // walking it in global memory was a chain of dependent loads)
    {
      const scalar_t* arow = A + size_t(b) * sa_b + (size_t(g) * c + t) * c;
#ifdef CR_NO_STAGE   // bench: the row's values without reading A
      for (int s = tid; s <= t; s += THREADS) as[s] = 1.0f + 0.0f * g;
      (void)arow;
#else
      if ((wide & 2) && sizeof(scalar_t) == 2) {
        const uint4* a4 = reinterpret_cast<const uint4*>(arow);
        for (int q = tid; q <= (t >> 3); q += THREADS) {
          const uint4 v = a4[q];
          const unsigned wd[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
          for (int e = 0; e < 4; e++) {
            scalar_t lo, hi;
            const unsigned short ul = (unsigned short)(wd[e] & 0xffffu);
            const unsigned short uh = (unsigned short)(wd[e] >> 16);
            memcpy(&lo, &ul, 2);
            memcpy(&hi, &uh, 2);
            as[8 * q + 2 * e] = float(lo);
            as[8 * q + 2 * e + 1] = float(hi);
          }
        }
      } else {
        for (int s = tid; s <= t; s += THREADS) as[s] = float(arow[s]);
      }
#endif
    }
    // the channel's slots in windows of W (one window unless this sequence
    // uses more than W slots; see W above)
    int w0 = 0;
    do {
    const int w1 = min(w0 + W, n1p);
    // the window's slots in use: slot v is in it iff unsigned(v - w0) < wl
    const unsigned wl = unsigned(max(min(w1, n1v) - w0, 0));
    {
      float4* a4 = reinterpret_cast<float4*>(acc);
      for (int v = tid; v < ((w1 - w0) >> 2); v += THREADS)
        a4[v] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();
#ifndef CR_NO_CARRY   // timing builds: stage-skipping variants
    const int ci0 = has_carry ? cs_s[g] : 0;
    const int ci1 = has_carry ? cs_s[g + 1] : 0;
    if (has_carry && R <= THREADS && nb > 0) {
      // Rows applied in query order with a barrier between them
      // (deterministic: a row's entries have distinct value slots), their
      // entries LOADED nb rows at a time. A row is R scattered reads of
      // the state; on real text the queries hit populated rows that are
      // not in the cache, and the row-at-a-time form below (nb = 0) then
      // was thought to wait out one memory round trip per row. NEGATIVE:
      // on a trained state it is no faster (captured step-23 inputs,
      // chunk with a carry: 1.80 ms at nb = 8 against 1.67 at nb = 0;
      // in training 53-61 against 50-57 ms per micro-batch): the carry is
      // 0.56 ms of that call and not latency-bound; the kernel's time was
      // the intra read below. nb = 0 is the default. The adds and their
      // order are unchanged, so Z is bit-identical to nb = 0.
      for (int i = ci0; i < ci1; i += nb) {
        const int n = min(nb, ci1 - i);
        int vvb[8];
        float xb[8];
        for (int k = 0; k < n; k++) {
          const int r = ord_s[i + k];
          vvb[k] = n1v;
          xb[k] = 0.0f;
          if (tid < qn_s[r]) {
            const size_t sb = sbase0 + qoff_s[r] + tid;
            vvb[k] = sid[sb];
            xb[k] = sc[sb];
          }
        }
        for (int k = 0; k < n; k++) {
          if (unsigned(vvb[k] - w0) < wl)
            acc[vvb[k] - w0] += qw_s[ord_s[i + k]] * xb[k];
          __syncthreads();
        }
      }
    } else if (has_carry && R <= THREADS) {
      // rows serialized (deterministic), the next row's entries loaded
      // before the current row's adds and barrier (software pipelined)
      // NEGATIVES (captured step-23 chunk, 0.78 ms): skipping
      // the loads of a row's empty entries (a dense row's live entries are
      // packed at its front, ~30% of R on a trained state: a warp whose
      // first entry is empty skips its loads) is bit-identical and no
      // faster (0.798 against 0.775 ms); loading rows ahead (nb above) is
      // no faster; the packed state (qn) leaves this kernel's time where
      // it was. The carry was not waiting on memory: bench builds without
      // the loads, without the adds and without the barriers all took
      // 0.76-0.77 ms; the time was the per-channel scan of the queries
      // (see ord_s).
      auto load_row = [&](int r, int& vv, float& x) {
        vv = n1v;
        x = 0.0f;
        if (tid < qn_s[r]) {
          const size_t sb = sbase0 + qoff_s[r] + tid;
          vv = sid[sb];
          x = sc[sb];
        }
      };
      int vv_n = n1v;
      float x_n = 0.0f;
      if (ci0 < ci1) load_row(ord_s[ci0], vv_n, x_n);
      for (int i = ci0; i < ci1; i++) {
        const int vv = vv_n;
        const float x = x_n;
        const float wr = qw_s[ord_s[i]];
        if (i + 1 < ci1) load_row(ord_s[i + 1], vv_n, x_n);
        if (unsigned(vv - w0) < wl) acc[vv - w0] += wr * x;
        __syncthreads();
      }
    } else if (has_carry) {
      for (int i = ci0; i < ci1; i++) {
        const int row = ord_s[i];
        const float wr = qw_s[row];
        const size_t sbase = sbase0 + qoff_s[row];
        for (int e = tid; e < qn_s[row]; e += THREADS) {
          const int vv = sid[sbase + e];
          if (unsigned(vv - w0) < wl) acc[vv - w0] += wr * sc[sbase + e];
        }
        __syncthreads();
      }
    }
#endif
#ifndef CR_NO_INTRA
    if (w_vs != nullptr) {
      // phase 1: the slice's sums per slot (see SLICES above)
      float sum = 0.0f;
      int cur = sl_n ? (svs[tid] >> 15) : -1;
      bool head = sl_cont;
      for (int i = 0; i < sl_n; i++) {
        const int e = svs[i * THREADS + tid];
        const int v = e >> 15, s = e & 32767;
        if (v != cur) {
#ifndef CR_NO_FLUSH  // bench: the walk without the adds into the accumulator
          if (head) hp[tid] = sum;
          else if (unsigned(cur - w0) < wl)
            acc[cur - w0] = __fadd_rn(acc[cur - w0], sum);
#endif
          head = false;
          cur = v;
          sum = 0.0f;
        }
#ifndef CR_NO_PROD   // bench: the slices' walk without the products
        if (s <= t)
          sum = __fadd_rn(sum, __fmul_rn(as[s], swc[i * THREADS + tid]));
#endif
      }
      if (head) hp[tid] = sum;
      else if (sl_n && unsigned(cur - w0) < wl)
        acc[cur - w0] = __fadd_rn(acc[cur - w0], sum);
      __syncthreads();
      // phase 2: a slot whose writes run on into later slices
      if (sl_own && unsigned(cur - w0) < wl) {
        float a2 = acc[cur - w0];
        for (int k = tid + 1; k < THREADS; k++) {
          a2 = __fadd_rn(a2, hp[k]);
          if (!hf[k]) break;
        }
        acc[cur - w0] = a2;
      }
    } else if (warp == 0) {
      // the intra read from the match row's nonzeros, 32 / nu of them per
      // step (nu lanes each); lanes landing on the same value slot (two
      // tokens writing one slot) are summed by their lowest lane in lane
      // order, so the result is deterministic. (One nonzero per step:
      // 0.44 of the kernel's 1.26 ms.)
      const size_t vbase = size_t(b) * c * nu;
      const int per = 32 / nu;                   // nonzeros per step
      const int my = lane / nu, u = lane % nu;
      for (int s0 = 0; s0 <= t; s0 += 32) {
        const int s = s0 + lane;
        const float a = s <= t ? as[s] : 0.0f;
        unsigned nz = __ballot_sync(0xffffffffu, a != 0.0f);
        while (nz) {
          const unsigned pos = my < per ? __fns(nz, 0, my + 1) : 0xffffffffu;
          const bool act = pos != 0xffffffffu;
          const float aa = __shfl_sync(0xffffffffu, a, act ? int(pos) : 0);
          int vv = -1 - lane;
          float x = 0.0f;
          if (act) {
            const size_t xi = vbase + size_t(s0 + pos) * nu + u;
            const int v0 = vs[xi];
            if (unsigned(v0 - w0) < wl) {
              vv = v0;
              x = aa * float(vcw[xi]);
            }
          }
          const unsigned peers = __match_any_sync(0xffffffffu, vv);
          xs[lane] = x;
          __syncwarp();
          if (vv >= 0 && lane == __ffs(peers) - 1) {
            float sum = 0.0f;
            for (unsigned m = peers; m; m &= m - 1) sum += xs[__ffs(m) - 1];
            acc[vv - w0] += sum;
          }
          __syncwarp();
          const unsigned cut = __fns(nz, 0, per + 1);
          nz = cut == 0xffffffffu ? 0u : (nz & ~((1u << cut) - 1u));
        }
      }
    }
#endif
    __syncthreads();
#ifndef CR_NO_WRITE
    scalar_t* o = Z + ((size_t(b) * T + t0 + t) * G + g) * Nv;
    // the window's scores; the last window also writes the zeros past the
    // slots in use
    const bool lastw = w1 >= n1p;
    if (sizeof(scalar_t) == 2 && (Nv & 3) == 0) {
      const int e4 = lastw ? max(w1 >> 2, (nwv + 3) >> 2) : (w1 >> 2);
      for (int v4 = (w0 >> 2) + tid; v4 < e4; v4 += THREADS) {
        unsigned short u[4];
        // acc is zero from n1v to the next multiple of 4
        const float4 a = v4 < (w1 >> 2)
            ? reinterpret_cast<const float4*>(acc)[v4 - (w0 >> 2)]
            : make_float4(0.f, 0.f, 0.f, 0.f);
        const float af[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const scalar_t z = scalar_t(af[q]);
          memcpy(&u[q], &z, 2);
        }
        uint2 w;
        w.x = unsigned(u[0]) | (unsigned(u[1]) << 16);
        w.y = unsigned(u[2]) | (unsigned(u[3]) << 16);
        reinterpret_cast<uint2*>(o)[v4] = w;
      }
    } else {
      const int e1 = lastw ? max(w1, nwv) : w1;
      for (int v = w0 + tid; v < min(e1, Nv); v += THREADS)
        o[v] = scalar_t(v < w1 ? acc[v - w0] : 0.0f);
    }
#endif
    __syncthreads();
    w0 = w1;
    } while (w0 < n1p);
  }
}

// carry backward reading the score gradient dZ [B, T, G, Nv] directly and
// applying the read decay rscale inside (no dout copy).
template <int THREADS, typename scalar_t>
__global__ __launch_bounds__(THREADS) void carry_bwd_dz_kernel(
    const int* __restrict__ sid, const float* __restrict__ sc,
    const long* __restrict__ qsid, const float* __restrict__ qc,
    const int* __restrict__ qch,
    const scalar_t* __restrict__ dZ,    // [B, T, G, Nv]
    const float* __restrict__ rscale,   // [B, T]
    float* __restrict__ dqc,            // [B, c, kq]
    float* __restrict__ dsc,            // [B, Nk1, R] atomicAdd
    int c, int kq, int R, int Nk1, int n1v, int G, int T, int Nv, int t0) {
  extern __shared__ float sdz[];               // [n1v] + [THREADS]
  float* red = sdz + n1v;
  const int b = blockIdx.y;
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const size_t qbase = (size_t(b) * c + t) * kq;
  const float rs = rscale[size_t(b) * T + t0 + t];
  for (int g = 0; g < G; g++) {
    const scalar_t* dz = dZ + ((size_t(b) * T + t0 + t) * G + g) * Nv;
    __syncthreads();
    if (sizeof(scalar_t) == 2 && (Nv & 3) == 0) {
      // four 2-byte gradients per thread and load
      const int n4v = n1v >> 2;
      for (int v4 = tid; v4 < n4v; v4 += THREADS) {
        const uint2 w = reinterpret_cast<const uint2*>(dz)[v4];
        const unsigned short u[4] = {
            (unsigned short)(w.x & 0xffffu), (unsigned short)(w.x >> 16),
            (unsigned short)(w.y & 0xffffu), (unsigned short)(w.y >> 16)};
#pragma unroll
        for (int q = 0; q < 4; q++) {
          scalar_t z;
          memcpy(&z, &u[q], 2);
          sdz[(v4 << 2) + q] = float(z) * rs;
        }
      }
      for (int v = (n4v << 2) + tid; v < n1v; v += THREADS)
        sdz[v] = float(dz[v]) * rs;
    } else {
      for (int v = tid; v < n1v; v += THREADS) sdz[v] = float(dz[v]) * rs;
    }
    __syncthreads();
    // one warp per query row (shuffle reduction for dqc) instead of a
    // block-wide tree reduction, with its barriers, per row
    const int lane = tid & 31, warp = tid >> 5;
    for (int row = warp; row < kq; row += THREADS / 32) {
      if (qch[qbase + row] != g) continue;     // uniform across the warp
      const long rr = qsid[qbase + row];
      const float w = qc[qbase + row];
      const size_t sbase = (size_t(b) * Nk1 + rr) * R;
      float part = 0.0f;
      for (int e = lane; e < R; e += 32) {
        const int vs = sid[sbase + e];
        if (vs < n1v) {
          const float gg = sdz[vs];
          part += gg * sc[sbase + e];
          if (w != 0.0f) atomicAdd(&dsc[sbase + e], w * gg);
        }
      }
      for (int o = 16; o > 0; o >>= 1)
        part += __shfl_down_sync(0xffffffff, part, o);
      if (lane == 0) dqc[qbase + row] = part;
    }
  }
}

}  // namespace

void carry_into_impl(at::Tensor sid, at::Tensor sc, at::Tensor qsid,
                     at::Tensor qc, at::Tensor qch, at::Tensor zin,
                     at::Tensor rscale, at::Tensor Z, int64_t n1v,
                     int64_t G, int64_t t0, int64_t has_carry,
                     int64_t inplace, c10::optional<at::Tensor> nused) {
  const int* nu_p = nullptr;
  if (nused.has_value() && nused->defined()) {
    TORCH_CHECK(nused->dtype() == at::kInt && nused->is_contiguous());
    nu_p = nused->data_ptr<int>();
  }
  const int B = sid.size(0), Nk1 = sid.size(1), R = sid.size(2);
  const int c = qsid.size(1), kq = qsid.size(2);
  const int T = Z.size(1), Nv = Z.size(3);
  TORCH_CHECK(Z.is_contiguous() && zin.is_contiguous() && Z.scalar_type()
              == zin.scalar_type() && rscale.dtype() == at::kFloat
              && rscale.is_contiguous() && rscale.size(1) == T);
  constexpr int TH = 128;
  dim3 grid(c, B);
  const size_t smem = size_t(n1v) * 4;
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, Z.scalar_type(),
      "carry_into", [&] {
    carry_into_kernel<TH, scalar_t><<<grid, TH, smem, stream>>>(
        sid.data_ptr<int>(), sc.data_ptr<float>(), qsid.data_ptr<long>(),
        qc.data_ptr<float>(), qch.data_ptr<int>(),
        zin.data_ptr<scalar_t>(), rscale.data_ptr<float>(),
        Z.data_ptr<scalar_t>(), c, kq, R, Nk1, int(n1v), int(G), T, Nv,
        int(t0), int(has_carry), int(inplace), nu_p);
  });
  C10_CUDA_CHECK(cudaGetLastError());
}

#ifndef CR_TH
#define CR_TH 128   // chunk_read's threads per block (bench: -DCR_TH=256)
#endif
void chunk_read_impl(at::Tensor sid, at::Tensor sc, at::Tensor qsid,
                     at::Tensor qc, at::Tensor qch, at::Tensor A,
                     at::Tensor vs, at::Tensor vcw, at::Tensor rscale,
                     at::Tensor Z, int64_t n1v, int64_t G, int64_t t0,
                     int64_t has_carry, at::Tensor nused, int64_t nb,
                     c10::optional<at::Tensor> w_vs,
                     c10::optional<at::Tensor> w_c, int64_t jch,
                     c10::optional<at::Tensor> qn, int64_t Rp,
                     int64_t zmin, int64_t accw) {
  // qn: the packed state (sid / sc [B, Lp], qsid = entry offsets, Rp = the
  // most entries a row holds); see the kernel. accw: the accumulator's
  // window in value slots (0: the bound n1v, one window always; see W at
  // the kernel)
  const bool packed = qn.has_value();
  const int B = sid.size(0);
  const int Nk1 = packed ? 0 : sid.size(1);
  const int R = packed ? int(Rp) : sid.size(2);
  const long long Lp = packed ? sid.size(1) : 0;
  const int c = qsid.size(1), kq = qsid.size(2);
  const int T = Z.size(1), Nv = Z.size(3);
  const int nu = vs.size(2);
  TORCH_CHECK(nb >= 0 && nb <= 8, "chunk_read: 0 <= nb <= 8");
  TORCH_CHECK(!packed || (sid.dim() == 2 && sc.dim() == 2
                          && sid.is_contiguous() && sc.is_contiguous()
                          && sc.size(1) == Lp && qn->is_contiguous()
                          && qn->scalar_type() == at::kInt
                          && qn->numel() == (long)B * c * kq
                          && qsid.is_contiguous() && Rp > 0),
              "chunk_read: packed state");
  const int* p_vs = nullptr;
  const float* p_wc = nullptr;
  constexpr int TH = CR_TH;
  const int n1p = (int(n1v) + 3) & ~3;
  const int W = accw > 0 ? std::max(4, std::min(n1p, int((accw + 3) & ~3)))
                         : std::max(4, n1p);
  // the kernel's shared layout: accumulator, A row, [slices], hp, the
  // token's queries, the per-channel row offsets, then bytes
  size_t smem = (size_t(W) + c + TH + 4 * size_t(kq) + G + 1) * 4;
  if (w_vs.has_value()) {
    const long nw = (long)B * T * nu;
    TORCH_CHECK(w_vs->is_contiguous() && w_c->is_contiguous()
                && w_vs->scalar_type() == at::kInt
                && w_c->scalar_type() == at::kFloat && w_vs->numel() == nw
                && w_c->numel() == nw && T % c == 0 && jch >= 0
                && jch < T / c && c <= 32768, "chunk_read: sorted writes");
    p_vs = w_vs->data_ptr<int>();
    p_wc = w_c->data_ptr<float>();
    smem += size_t((c * nu + TH - 1) / TH) * TH * 8;   // TH slices
  }
  smem = (smem + kq + TH + 3) & ~size_t(3);
#ifdef CR_PAD   // bench: unused shared memory, i.e. fewer blocks per SM
  smem += CR_PAD;
#endif
  TORCH_CHECK(smem <= 200 * 1024, "chunk_read: ", smem,
              " bytes of shared memory per block");
  TORCH_CHECK(Z.is_contiguous() && A.scalar_type() == Z.scalar_type() &&
              vcw.scalar_type() == Z.scalar_type() && vcw.is_contiguous() &&
              vs.scalar_type() == at::kInt && vs.is_contiguous() &&
              A.dim() == 4 && A.stride(3) == 1 && A.stride(2) == c &&
              A.stride(1) == int64_t(c) * c && rscale.dtype() == at::kFloat &&
              rscale.is_contiguous() && rscale.size(1) == T &&
              nused.dtype() == at::kInt && nused.is_contiguous() && nu <= 32
              && kq <= 256 && G <= 64);
  dim3 grid(c, B);
  auto stream = at::cuda::getCurrentCUDAStream();
  // 16-byte loads where every thread's slice / every match row starts on a
  // 16-byte boundary (see `wide` at the kernel)
  int wide = 0;
#ifndef CR_NARROW   // bench: the 4- and 2-byte loads
  {
    const int seg = (c * nu + TH - 1) / TH;
    if (w_vs.has_value() && (seg & 3) == 0 && ((c * nu) & 3) == 0
        && (reinterpret_cast<uintptr_t>(p_vs) & 15) == 0
        && (reinterpret_cast<uintptr_t>(p_wc) & 15) == 0)
      wide |= 1;
    if (A.element_size() == 2 && (c & 7) == 0 && (A.stride(0) & 7) == 0
        && (reinterpret_cast<uintptr_t>(A.data_ptr()) & 15) == 0)
      wide |= 2;
  }
#endif
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, Z.scalar_type(),
      "chunk_read", [&] {
    if (smem > 48 * 1024)     // more than 48 KB has to be asked for
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          chunk_read_kernel<TH, scalar_t>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    chunk_read_kernel<TH, scalar_t><<<grid, TH, smem, stream>>>(
        sid.data_ptr<int>(), sc.data_ptr<float>(), qsid.data_ptr<long>(),
        qc.data_ptr<float>(), qch.data_ptr<int>(), A.data_ptr<scalar_t>(),
        (long long)A.stride(0), vs.data_ptr<int>(), vcw.data_ptr<scalar_t>(),
        rscale.data_ptr<float>(), Z.data_ptr<scalar_t>(), c, kq, R, Nk1,
        int(n1v), int(G), T, Nv, int(t0), nu, int(has_carry),
        nused.data_ptr<int>(), int(nb), p_vs, p_wc, int(jch),
        packed ? qn->data_ptr<int>() : nullptr, Lp, int(zmin), W, wide);
  });
  C10_CUDA_CHECK(cudaGetLastError());
}

void carry_bwd_dz_impl(at::Tensor sid, at::Tensor sc, at::Tensor qsid,
                       at::Tensor qc, at::Tensor qch, at::Tensor dZ,
                       at::Tensor rscale, at::Tensor dqc, at::Tensor dsc,
                       int64_t n1v, int64_t G, int64_t t0) {
  const int B = sid.size(0), Nk1 = sid.size(1), R = sid.size(2);
  const int c = qsid.size(1), kq = qsid.size(2);
  const int T = dZ.size(1), Nv = dZ.size(3);
  TORCH_CHECK(dZ.is_contiguous() && rscale.is_contiguous()
              && rscale.size(1) == T);
  constexpr int TH = 128;
  dim3 grid(c, B);
  const size_t smem = size_t(n1v) * 4 + TH * 4;
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, dZ.scalar_type(),
      "carry_bwd_dz", [&] {
    carry_bwd_dz_kernel<TH, scalar_t><<<grid, TH, smem, stream>>>(
        sid.data_ptr<int>(), sc.data_ptr<float>(), qsid.data_ptr<long>(),
        qc.data_ptr<float>(), qch.data_ptr<int>(),
        dZ.data_ptr<scalar_t>(), rscale.data_ptr<float>(),
        dqc.data_ptr<float>(), dsc.data_ptr<float>(), c, kq, R, Nk1,
        int(n1v), int(G), T, Nv, int(t0));
  });
  C10_CUDA_CHECK(cudaGetLastError());
}

void intra_fwd_ch_impl(at::Tensor qsid, at::Tensor qc, at::Tensor qch,
                       at::Tensor ev_key, at::Tensor ev_tok,
                       at::Tensor ev_kc, at::Tensor ev_pk, at::Tensor lread,
                       at::Tensor lc, at::Tensor A, int64_t G,
                       int64_t lag) {
  const int C = qsid.size(2), kq = qsid.size(3);
  const int E = ev_key.size(2);
  const int BW = qsid.size(0) * qsid.size(1);
  TORCH_CHECK(qsid.dtype() == at::kInt && qc.dtype() == at::kFloat
              && qch.dtype() == at::kInt);
  TORCH_CHECK(A.is_contiguous() && A.size(2) == G && A.size(3) == C
              && A.size(4) == C);
  TORCH_CHECK(ev_pk.dtype() == at::kInt && ev_pk.is_contiguous()
              && ev_pk.numel() == 2 * ev_tok.numel(),
              "intra_fwd_ch: ev_pk [B, nc, E, 2] int32");
  constexpr int T = 128;
  TORCH_CHECK(kq <= T, "kv_chan: kq <= THREADS required");
  dim3 grid(C, BW);
  TORCH_CHECK(G <= 64, "kv_chan: G <= 64 required");
  // channels per pass: the accumulator within ~14 KB so that 16 blocks
  // fit an SM (see GP at the kernel); the bench's stage builds (IF_NO_WALK,
  // IF_WARP_WALK) take all channels at once
#if defined(IF_GP)
  const int GP = std::min(int(G), IF_GP);
#elif defined(IF_NO_WALK) || defined(IF_WARP_WALK)
  const int GP = int(G);
#else
  const int gmax = std::max(1, int((14336 - size_t(kq) * 20 - 32
                                    - size_t(C) * 4) / (size_t(C) * 4)));
  const int npass = (int(G) + gmax - 1) / gmax;
  const int GP = (int(G) + npass - 1) / npass;
#endif
  size_t smem = size_t(GP) * C * 4 + size_t(kq) * 20 + 32 + size_t(C) * 4;
#ifdef IF_PAD
  smem += IF_PAD;
#endif
  // A is only consumed in the stream dtype (the read's bmm, the backward
  // gather): written in it directly, half the bytes in bf16, no cast
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, A.scalar_type(),
      "intra_fwd_ch", [&] {
    if (smem > 48 * 1024) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          intra_fwd_ch_kernel<T, scalar_t>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    }
    intra_fwd_ch_kernel<T, scalar_t><<<grid, T, smem,
                                       at::cuda::getCurrentCUDAStream()>>>(
        qsid.data_ptr<int>(), qc.data_ptr<float>(), qch.data_ptr<int>(),
        ev_key.data_ptr<int>(), ev_tok.data_ptr<int>(),
        ev_kc.data_ptr<float>(), ev_pk.data_ptr<int>(),
        lread.data_ptr<float>(), lc.data_ptr<float>(),
        A.data_ptr<scalar_t>(), C, kq, E, int(G), int(lag), GP);
  });
  C10_CUDA_CHECK(cudaGetLastError());
}

void intra_bwd_ch_impl(at::Tensor qsid, at::Tensor qc, at::Tensor qch,
                       at::Tensor ev_key, at::Tensor ev_tok,
                       at::Tensor ev_kc, at::Tensor lread, at::Tensor lc,
                       at::Tensor dA, at::Tensor dqc, at::Tensor dev_kc,
                       at::Tensor dlread, at::Tensor dlc, int64_t G,
                       int64_t lag) {
  const int C = qsid.size(2), kq = qsid.size(3);
  const int E = ev_key.size(2);
  const int BW = qsid.size(0) * qsid.size(1);
  constexpr int T = 128;
  TORCH_CHECK(kq <= T, "kv_chan: kq <= THREADS required");
  dim3 grid(C, BW);
  size_t smem = size_t(G) * C * 4 + size_t(T) * 4 + size_t(kq) * 12 + 16;
#ifdef IB_PAD
  smem += IB_PAD;
#endif
  auto kern = intra_bwd_ch_kernel<T>;
  if (smem > 48 * 1024) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(
        kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
  }
  kern<<<grid, T, smem, at::cuda::getCurrentCUDAStream()>>>(
      qsid.data_ptr<int>(), qc.data_ptr<float>(), qch.data_ptr<int>(),
      ev_key.data_ptr<int>(), ev_tok.data_ptr<int>(),
      ev_kc.data_ptr<float>(), lread.data_ptr<float>(),
      lc.data_ptr<float>(), dA.data_ptr<float>(), dqc.data_ptr<float>(),
      dev_kc.data_ptr<float>(), dlread.data_ptr<float>(),
      dlc.data_ptr<float>(), C, kq, E, int(G), int(lag));
  C10_CUDA_CHECK(cudaGetLastError());
}

void intra_bwd_sel_impl(at::Tensor qsid, at::Tensor qc, at::Tensor qch,
                        at::Tensor ev_key, at::Tensor ev_tok,
                        at::Tensor ev_kc, at::Tensor ev_pk, at::Tensor lread,
                        at::Tensor lc,
                        at::Tensor pos, at::Tensor dzz, at::Tensor A,
                        at::Tensor vs, at::Tensor vc, at::Tensor dqc,
                        at::Tensor dev_kc, at::Tensor dlread,
                        at::Tensor part, int64_t lag) {
  const int B = qsid.size(0), nc = qsid.size(1);
  const int C = qsid.size(2), kq = qsid.size(3);
  const int E = ev_key.size(2);
  const int G = A.size(2), KV = dzz.size(3), Nv = pos.size(2);
  const int nu = vs.size(3);
  constexpr int T = 128;
  TORCH_CHECK(kq <= T && nu <= 8 && G <= 64, "intra_bwd_sel: sizes");
  TORCH_CHECK(qsid.dtype() == at::kInt && qc.dtype() == at::kFloat
              && qch.dtype() == at::kInt && pos.dtype() == at::kShort
              && vs.dtype() == at::kInt && dzz.scalar_type() == A.scalar_type()
              && vc.scalar_type() == A.scalar_type()
              && part.dtype() == at::kFloat && ev_pk.dtype() == at::kInt
              && ev_pk.is_contiguous()
              && ev_pk.numel() == 2 * ev_tok.numel(),
              "intra_bwd_sel: dtypes");
  TORCH_CHECK(qsid.is_contiguous() && qc.is_contiguous()
              && qch.is_contiguous() && pos.is_contiguous()
              && dzz.is_contiguous() && A.is_contiguous()
              && vs.is_contiguous() && vc.is_contiguous()
              && part.is_contiguous() && dqc.is_contiguous()
              && dev_kc.is_contiguous() && dlread.is_contiguous()
              && lread.is_contiguous() && lc.is_contiguous()
              && ev_key.is_contiguous() && ev_tok.is_contiguous()
              && ev_kc.is_contiguous(), "intra_bwd_sel: contiguity");
  TORCH_CHECK(A.dim() == 5 && A.size(0) == B && A.size(1) == nc
              && A.size(3) == C && A.size(4) == C && pos.size(0) == B
              && pos.size(1) == (int64_t)nc * C && dzz.size(0) == B
              && dzz.size(1) == (int64_t)nc * C && dzz.size(2) == G
              && vs.size(0) == nc && vs.size(1) == B && vs.size(2) == C
              && vc.sizes() == vs.sizes() && part.size(0) == B
              && part.size(1) == nc && part.size(2) == C
              && part.size(3) == (int64_t)C * nu, "intra_bwd_sel: shapes");
  dim3 grid(C, B * nc);
  size_t smem = (size_t(G) * C + 4 * size_t(kq) + C) * 4
      + ((size_t(G) * KV * A.element_size() + 15) & ~size_t(15));
  // 16-byte loads of a token's A and dzz rows and stores into the staged
  // dzz: every row starts on a 16-byte boundary
  int wide = (A.element_size() == 2 && (C & 7) == 0
              && ((G * KV) & 7) == 0 && ((G * C + C) & 3) == 0
              && (reinterpret_cast<uintptr_t>(A.data_ptr()) & 15) == 0
              && (reinterpret_cast<uintptr_t>(dzz.data_ptr()) & 15) == 0)
      ? 1 : 0;
  if (A.element_size() == 2 && nu == 4
      && (reinterpret_cast<uintptr_t>(vs.data_ptr()) & 15) == 0
      && (reinterpret_cast<uintptr_t>(vc.data_ptr()) & 7) == 0)
    wide |= 2;
#ifdef IS_PAD
  smem += IS_PAD;
#endif
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, A.scalar_type(),
      "intra_bwd_sel", [&] {
    if (smem > 48 * 1024) {
      C10_CUDA_CHECK(cudaFuncSetAttribute(
          intra_bwd_sel_kernel<T, scalar_t>,
          cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem)));
    }
    intra_bwd_sel_kernel<T, scalar_t><<<grid, T, smem, stream>>>(
        qsid.data_ptr<int>(), qc.data_ptr<float>(), qch.data_ptr<int>(),
        ev_key.data_ptr<int>(), ev_tok.data_ptr<int>(),
        ev_kc.data_ptr<float>(), lread.data_ptr<float>(),
        lc.data_ptr<float>(), ev_pk.data_ptr<int>(), pos.data_ptr<short>(),
        dzz.data_ptr<scalar_t>(), A.data_ptr<scalar_t>(),
        vs.data_ptr<int>(), vc.data_ptr<scalar_t>(), dqc.data_ptr<float>(),
        dev_kc.data_ptr<float>(), dlread.data_ptr<float>(),
        part.data_ptr<float>(), C, kq, E, G, int(lag), nc, B, Nv, KV, nu,
        wide);
  });
  C10_CUDA_CHECK(cudaGetLastError());
}

void carry_fwd_ch_impl(at::Tensor sid, at::Tensor sc, at::Tensor qsid,
                       at::Tensor qc, at::Tensor qch, at::Tensor out,
                       int64_t n1v, int64_t G) {
  const int B = sid.size(0), Nk1 = sid.size(1), R = sid.size(2);
  const int c = qsid.size(1), kq = qsid.size(2);
  TORCH_CHECK(sid.dtype() == at::kInt && sc.dtype() == at::kFloat);
  TORCH_CHECK(qsid.dtype() == at::kLong && qc.dtype() == at::kFloat
              && qch.dtype() == at::kInt);
  TORCH_CHECK(out.dtype() == at::kFloat && out.size(2) == G
              && out.size(3) == n1v);
  constexpr int T = 128;
  dim3 grid(c, B);
  const size_t smem = size_t(n1v) * 4;
  carry_fwd_ch_kernel<T><<<grid, T, smem,
                           at::cuda::getCurrentCUDAStream()>>>(
      sid.data_ptr<int>(), sc.data_ptr<float>(), qsid.data_ptr<long>(),
      qc.data_ptr<float>(), qch.data_ptr<int>(), out.data_ptr<float>(),
      c, kq, R, Nk1, int(n1v), int(G));
  C10_CUDA_CHECK(cudaGetLastError());
}

void carry_bwd_ch_impl(at::Tensor sid, at::Tensor sc, at::Tensor qsid,
                       at::Tensor qc, at::Tensor qch, at::Tensor dout,
                       at::Tensor dqc, at::Tensor dsc, int64_t n1v,
                       int64_t G) {
  const int B = sid.size(0), Nk1 = sid.size(1), R = sid.size(2);
  const int c = qsid.size(1), kq = qsid.size(2);
  constexpr int T = 128;
  dim3 grid(c, B);
  const size_t smem = size_t(n1v) * 4 + T * 4;
  carry_bwd_ch_kernel<T><<<grid, T, smem,
                           at::cuda::getCurrentCUDAStream()>>>(
      sid.data_ptr<int>(), sc.data_ptr<float>(), qsid.data_ptr<long>(),
      qc.data_ptr<float>(), qch.data_ptr<int>(), dout.data_ptr<float>(),
      dqc.data_ptr<float>(), dsc.data_ptr<float>(), c, kq, R, Nk1,
      int(n1v), int(G));
  C10_CUDA_CHECK(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("intra_fwd_ch", &intra_fwd_ch_impl, "channel-split posting-A fwd");
  m.def("intra_bwd_ch", &intra_bwd_ch_impl, "channel-split posting-A bwd");
  m.def("intra_bwd_sel", &intra_bwd_sel_impl,
        "selected-slot intra read bwd + posting-A bwd");
  m.def("carry_fwd_ch", &carry_fwd_ch_impl, "channel-split carry read fwd");
  m.def("carry_bwd_ch", &carry_bwd_ch_impl, "channel-split carry read bwd");
  m.def("carry_into", &carry_into_impl, "fused chunk score finish");
  m.def("chunk_read", &chunk_read_impl, "chunk scores: carry + sparse intra");
  m.def("carry_bwd_dz", &carry_bwd_dz_impl, "carry bwd reading dZ");
}

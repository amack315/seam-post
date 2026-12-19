// The channel scan's index and dtype bookkeeping as four kernels
// (seam/kernels/kv_chan_cuda._chan_forward and KvChanScanFn.backward). All
// of it is integer bookkeeping, copies, dtype casts and one exact product,
// so every output is bit-identical to the torch chain it replaces
// (tests/test_kv_prep.py).
//
//   scan_prep       per token: the sort keys (pad -> INT_MAX), the key
//                   coefficients in fp32, the queries clamped / cast, and
//                   CHUNK-MAJOR copies [nc, B, C, .] of what each chunk's
//                   read takes, so a chunk is a contiguous tensor (the
//                   torch chain sliced and copied per chunk); the number of
//                   value slots written by each chunk's end.
//   scan_post_sort  after torch's sort of the keys: each event's token and
//                   key coefficient (order // kk, a gather).
//   bnd_inv         boundary: first position of every key row in the
//                   chunk (atomicMin: order-independent).
//   bnd_deposit     boundary: the canonical-column map, and the deposits
//                   (row, value slot, (kc * winv) * vc) of every (key,
//                   value) pair of the chunk.
//
// BACKWARD, for a boundary that merged deposits only (the first boundary:
// the state before it is empty, so no carried entries are compacted; with
// two chunks per sequence it is the only one):
//   bnd_replay0     rebuilds the post-boundary state straight into the
//                   fresh state rows from the forward's map `dest`
//                   (deposit -> surviving slot): ids written, coefficients
//                   added with atomics. The torch chain scatter_add_'ed
//                   them into a [W * R] buffer and copied whole rows; both
//                   are sums of the same deposits in an unspecified order
//                   (the replayed state feeds gradients only).
//   bnd_ddep0       the transpose: each deposit's gradient is the state
//                   gradient at its slot; one block per token sums it into
//                   d kc, d vc and d winv (fp32, fixed order).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <climits>

namespace {

template <typename scalar_t>
__global__ void scan_prep_kernel(
    const int* __restrict__ ksid,        // [B, T, kk]
    const scalar_t* __restrict__ kc,     // [B, T, kk]
    const int* __restrict__ qsid,        // [B, T, kq]
    const scalar_t* __restrict__ qc,     // [B, T, kq]
    const int* __restrict__ qch,         // [B, T, kq]
    const int* __restrict__ vsid,        // [B, T, nu]
    const scalar_t* __restrict__ vc,     // [B, T, nu]
    int* __restrict__ ksm,               // [B, T, kk]
    float* __restrict__ kcf,             // [B, T, kk]
    int* __restrict__ qsi,               // [B, T, kq]
    float* __restrict__ qcf,             // [B, T, kq]
    long* __restrict__ qs_cm,            // [nc, B, C, kq]
    float* __restrict__ qc_cm,           // [nc, B, C, kq]
    int* __restrict__ qch_cm,            // [nc, B, C, kq]
    int* __restrict__ vs_cm,             // [nc, B, C, nu]
    scalar_t* __restrict__ vc_cm,        // [nc, B, C, nu]
    int* __restrict__ nused,             // [nc, B] zeroed
    int* __restrict__ wkey,              // [B, T, nu]: chunk * (Nv+1) + slot
    int B, int T, int C, int kk, int kq, int nu, int Nk, int Nv) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)B * T) return;
  const int b = i / T, t = i % T;
  const int j = t / C, tau = t % C, nc = T / C;
  const long cm = ((long)j * B + b) * C + tau;       // chunk-major token
  for (int k = 0; k < kk; k++) {
    const int s = ksid[i * kk + k];
    ksm[i * kk + k] = s == Nk ? INT_MAX : s;
    kcf[i * kk + k] = static_cast<float>(kc[i * kk + k]);
  }
  for (int k = 0; k < kq; k++) {
    const int s = min(qsid[i * kq + k], Nk);
    const float c = static_cast<float>(qc[i * kq + k]);
    qsi[i * kq + k] = s;
    qcf[i * kq + k] = c;
    qs_cm[cm * kq + k] = s;
    qc_cm[cm * kq + k] = c;
    qch_cm[cm * kq + k] = qch[i * kq + k];
  }
  int mx = 0;
  for (int u = 0; u < nu; u++) {
    const int s = vsid[i * nu + u];
    vs_cm[cm * nu + u] = s;
    vc_cm[cm * nu + u] = vc[i * nu + u];
    wkey[i * nu + u] = j * (Nv + 1) + s;
    mx = max(mx, s + 1);
  }
  // value slots written by the end of chunk j' >= j
  for (int jj = j; jj < nc; jj++) atomicMax(&nused[jj * B + b], mx);
}

__global__ void scan_post_sort_kernel(const long* __restrict__ order,
                                      const float* __restrict__ kcf,
                                      int* __restrict__ ev_tok,
                                      float* __restrict__ ev_kc,
                                      long n, int W, int kk) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const long o = order[i];
  ev_tok[i] = (int)(o / kk);
  ev_kc[i] = kcf[(i / W) * W + o];
}

__global__ void bnd_inv_kernel(const int* __restrict__ ks,   // [B, W] view
                               long long* __restrict__ inv,  // [B, Nk + 1] = W
                               long sks, int B, int W, int Nk) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)B * W) return;
  const int b = i / W, w = i % W;
  const int s = ks[b * sks + w];
  if (s != Nk) atomicMin(&inv[(long)b * (Nk + 1) + s], (long long)w);
}

template <typename scalar_t>
__global__ void bnd_deposit_kernel(
    const int* __restrict__ ks,          // chunk's [C, kk] per b (stride sks)
    const scalar_t* __restrict__ kc,     // same layout
    const int* __restrict__ vs,          // chunk's [C, nu] per b (stride svs)
    const scalar_t* __restrict__ vc,
    const float* __restrict__ winv,      // chunk's [C] per b (stride sw)
    const long long* __restrict__ inv,   // [B, Nk + 1]
    long* __restrict__ ks_l,             // [B, W]
    long* __restrict__ colrow,           // [B, W]
    bool* __restrict__ canon,            // [B, W]
    long* __restrict__ dep_row,          // [B, W * nu]
    long* __restrict__ dep_val,          // [B, W * nu]
    float* __restrict__ dep_c,           // [B, W * nu]
    long sks, long svs, long sw, int B, int C, int kk, int nu, int Nk) {
  const int W = C * kk;
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)B * W) return;
  const int b = i / W, w = i % W;
  const int t = w / kk;
  const int s = ks[b * sks + w];
  const long long f = inv[(long)b * (Nk + 1) + s];   // inv[Nk] stays W
  const bool cn = s != Nk && f == w;
  ks_l[i] = s;
  canon[i] = cn;
  colrow[i] = cn ? s : Nk;
  const float kw = __fmul_rn(static_cast<float>(kc[b * sks + w]),
                             winv[b * sw + t]);
  for (int u = 0; u < nu; u++) {
    const long o = i * nu + u;
    dep_row[o] = f;
    dep_val[o] = vs[b * svs + (long)t * nu + u];
    dep_c[o] = __fmul_rn(kw, static_cast<float>(vc[b * svs + (long)t * nu + u]));
  }
}

template <typename scalar_t>
__global__ void bnd_replay0_kernel(
    const scalar_t* __restrict__ kc,     // chunk's [C, kk] per b (stride sks)
    const int* __restrict__ vs,          // chunk's [C, nu] per b (stride svs)
    const scalar_t* __restrict__ vc,
    const float* __restrict__ winv,      // chunk's [C] per b (stride sw)
    const long* __restrict__ dest,       // [B, W * nu]
    const long* __restrict__ wrow,       // [B, W]
    int* __restrict__ S_id,              // [B, Nk1, R]
    float* __restrict__ S_c,
    long sks, long svs, long sw, int B, int C, int kk, int nu, int R,
    int Nk1) {
  const int W = C * kk;
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)B * W * nu) return;
  const int b = i / ((long)W * nu);
  const long p = i % ((long)W * nu);
  const long d = dest[i];
  if (d >= (long)W * R) return;                    // evicted / dead
  const int w = p / nu, u = p % nu, t = w / kk;
  const long row = wrow[(long)b * W + d / R];
  const long o = ((long)b * Nk1 + row) * R + d % R;
  S_id[o] = vs[b * svs + (long)t * nu + u];        // one id per slot
  const float kw = __fmul_rn(static_cast<float>(kc[b * sks + w]),
                             winv[b * sw + t]);
  atomicAdd(&S_c[o], __fmul_rn(
      kw, static_cast<float>(vc[b * svs + (long)t * nu + u])));
}

#define DT 128
// one block per (b, token of the chunk)
template <typename scalar_t>
__global__ __launch_bounds__(DT) void bnd_ddep0_kernel(
    const float* __restrict__ Gs,        // [B, Nk1, R]
    const long* __restrict__ wrow,       // [B, W]
    const long* __restrict__ dest,       // [B, W * nu]
    const scalar_t* __restrict__ kc,     // chunk's [C, kk] per b (stride sks)
    const scalar_t* __restrict__ vc,     // chunk's [C, nu] per b (stride svs)
    const float* __restrict__ winv,      // chunk's [C] per b (stride sw)
    float* __restrict__ dkc,             // chunk's [C, kk] per b (stride sks)
    float* __restrict__ dvc,             // chunk's [C, nu] per b (stride svs)
    float* __restrict__ dwi,             // chunk's [C] per b, or null
    long sks, long svs, long sw, int C, int kk, int nu, int R, int Nk1,
    // packed state (state_pack below): Gs is [B, W * nu], cnt / pend [B, W]
    const int* __restrict__ cnt, const int* __restrict__ pend) {
  extern __shared__ float sg[];          // g[kk * nu], dv_sum[kk]
  float* sdv = sg + kk * nu;
  const int b = blockIdx.y, t = blockIdx.x, tid = threadIdx.x;
  const int W = C * kk;
  const float wi = winv[b * sw + t];
  for (int k = tid; k < kk; k += DT) {
    const int w = t * kk + k;
    float s = 0.0f;
    for (int u = 0; u < nu; u++) {
      const long d = dest[((long)b * W + w) * nu + u];
      float g = 0.0f;
      if (d < (long)W * R) {
        if (cnt != nullptr) {
          const long col = (long)b * W + d / R;
          g = Gs[(long)b * W * nu + pend[col] - cnt[col] + d % R];
        } else {
          g = Gs[((long)b * Nk1 + wrow[(long)b * W + d / R]) * R + d % R];
        }
      }
      sg[k * nu + u] = g;
      s += g * static_cast<float>(vc[b * svs + (long)t * nu + u]);
    }
    sdv[k] = s;
    dkc[b * sks + w] += s * wi;
  }
  __syncthreads();
  for (int u = tid; u < nu; u += DT) {
    float s = 0.0f;
    for (int k = 0; k < kk; k++)
      s += sg[k * nu + u] * static_cast<float>(kc[b * sks + t * kk + k]);
    dvc[b * svs + (long)t * nu + u] += s * wi;
  }
  if (dwi != nullptr && tid == 0) {
    float s = 0.0f;
    for (int k = 0; k < kk; k++)
      s += sdv[k] * static_cast<float>(kc[b * sks + t * kk + k]);
    dwi[b * sw + t] += s;
  }
}

// kv_chan.cu's carry_bwd_dz for a score gradient that is nonzero only at
// each token's KV selected value slots (KvChanScanOutFn: the decode keeps
// out_kv slots per token). The dense kernel loaded the token's whole
// gradient row [n1v] per channel from a [B, T, G, Nv] block (74 KB per
// token); here the shared row is zeroed once and each channel writes its KV
// values over the same slots. Same products and sums in the same order.
template <int THREADS, typename scalar_t>
__global__ __launch_bounds__(THREADS) void carry_bwd_sp_kernel(
    const int* __restrict__ sid, const float* __restrict__ sc,
    const long* __restrict__ qsid, const float* __restrict__ qc,
    const int* __restrict__ qch,
    const long* __restrict__ vsel,      // [B, T, KV]
    const scalar_t* __restrict__ dzz,   // [B, T, G, KV]
    const float* __restrict__ rscale,   // [B, T]
    float* __restrict__ dqc,            // [B, c, kq]
    float* __restrict__ dsc,            // [B, Nk1, R] atomicAdd
    int c, int kq, int R, int Nk1, int n1v, int G, int T, int KV, int t0,
    // packed state (state_pack below): sid / sc / dsc are [B, Lp], qsid
    // the queries' entry offsets, qn their rows' entry counts
    const int* __restrict__ qn, long long Lp) {
  // [n1v] the channel's score gradient by slot | the token's queries,
  // staged once: every warp testing each of its rows' channels in global
  // memory for every channel was 16 * G loads in a row per warp, and a
  // block's time is its threads' dependent loads (kv_chan.cu
  // chunk_read_kernel, W)
  extern __shared__ float sdz[];               // [n1v]
  float* qw_s = sdz + n1v;                     // [kq] weights
  int* qch_s = reinterpret_cast<int*>(qw_s + kq);   // [kq] channels
  int* qoff_s = qch_s + kq;                    // [kq] row offsets
  int* qn_s = qoff_s + kq;                     // [kq] row entry counts
  const int b = blockIdx.y;
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const size_t qbase = (size_t(b) * c + t) * kq;
  const size_t tok = size_t(b) * T + t0 + t;
  const float rs = rscale[tok];
  const long* vs_t = vsel + tok * KV;
  const size_t sbase0 = qn ? size_t(b) * Lp : size_t(b) * Nk1 * R;
  for (int v = tid; v < n1v; v += THREADS) sdz[v] = 0.0f;
  for (int r = tid; r < kq; r += THREADS) {
    qw_s[r] = qc[qbase + r];
    qch_s[r] = qch[qbase + r];
    qoff_s[r] = qn ? int(qsid[qbase + r]) : int(qsid[qbase + r]) * R;
    qn_s[r] = qn ? qn[qbase + r] : R;
  }
  for (int g = 0; g < G; g++) {
    const scalar_t* dz = dzz + (tok * G + g) * KV;
    __syncthreads();
    for (int i = tid; i < KV; i += THREADS) {
      const long v = vs_t[i];
      if (v < n1v) sdz[v] = static_cast<float>(dz[i]) * rs;
    }
    __syncthreads();
    const int lane = tid & 31, warp = tid >> 5;
    for (int row = warp; row < kq; row += THREADS / 32) {
      if (qch_s[row] != g) continue;           // uniform across the warp
      const float w = qw_s[row];
      const size_t sbase = sbase0 + qoff_s[row];
      const int nr = qn_s[row];
      float part = 0.0f;
      for (int e = lane; e < nr; e += 32) {
        const int vs = sid[sbase + e];
        if (vs < n1v) {
          const float gg = sdz[vs];
          part += gg * sc[sbase + e];
          if (w != 0.0f && gg != 0.0f) atomicAdd(&dsc[sbase + e], w * gg);
        }
      }
      for (int o = 16; o > 0; o >>= 1)
        part += __shfl_down_sync(0xffffffff, part, o);
      if (lane == 0) dqc[qbase + row] = part;
    }
  }
}

// Every chunk's value writes in (slot, token) order, for chunk_read's intra
// read (kv_chan.cu "SLICES"). Input: the writes' keys chunk * (Nv + 1) +
// slot, stably sorted (torch.sort), with the sort's order (positions
// t * nu + u). A chunk's C * nu writes stay contiguous (the chunk leads the
// key). Output per sorted write: (slot << 15 | token within the chunk) and
// its coefficient as fp32.
template <typename scalar_t>
__global__ void writes_by_slot_kernel(
    const int* __restrict__ skey,        // [B, n] sorted keys
    const long* __restrict__ sord,       // [B, n] their positions t * nu + u
    const scalar_t* __restrict__ vc,     // [B, T, nu]
    int* __restrict__ w_vs,              // [B, n]
    float* __restrict__ w_c,             // [B, n]
    long total, int n, int C, int nu, int Nv) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const long b = i / n;
  const long pos = sord[i];
  w_vs[i] = ((skey[i] % (Nv + 1)) << 15) | (int)((pos / nu) % C);
  w_c[i] = static_cast<float>(vc[b * n + pos]);
}

// PACKED STATE. The state after the FIRST boundary holds, per key row, the
// top-R (value slot, coefficient) entries of that chunk's deposits; the
// dense layout [B, Nk + 1, R] is 268 MB at the recipe (8 sequences, Nk =
// 32,768, R = 128) for at most C * kk * nu entries per sequence (4 MB).
// With two chunks per sequence nothing merges into that state again, so
// the read (kv_chan.cu chunk_read) and the backward (carry_bwd_sp,
// bnd_ddep0) take it packed: every canonical column's entries contiguous,
// in rank order, at [pend[col] - cnt[col], pend[col]) of its sequence's
// [W * nu] entries. dest [B, W * nu] is the boundary's map deposit ->
// col * R + rank (W * R: evicted or dead); a row's ranks are 0 .. cnt - 1
// with no holes (the boundary ranks the survivors of a row).
// state_cnt: cnt[col] = the row's entry count (integer atomicMax).
__global__ void state_cnt_kernel(const long* __restrict__ dest,
                                 int* __restrict__ cnt, long total, long n,
                                 int W, int R) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const long d = dest[i];
  if (d < (long)W * R)
    atomicMax(&cnt[(i / n) * W + d / R], (int)(d % R) + 1);
}

// state_pack: every surviving deposit writes its entry (deposits merged
// into one entry write the same id and the same merged coefficient, read
// from the boundary's replacement rows rep_c [B, W, R], batch stride srep).
__global__ void state_pack_kernel(
    const long* __restrict__ dest, const long* __restrict__ dep_val,
    const float* __restrict__ rep_c, long srep,
    const int* __restrict__ cnt, const int* __restrict__ pend,
    int* __restrict__ P_id, float* __restrict__ P_c, long total, long n,
    int W, int R) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const long d = dest[i];
  if (d >= (long)W * R) return;
  const long b = i / n;
  const long col = b * W + d / R;
  const long p = b * n + pend[col] - cnt[col] + d % R;
  P_id[p] = (int)dep_val[i];
  P_c[p] = rep_c[b * srep + d];
}

// q_resolve: a query's key row -> its entries (offset within the sequence's
// packed entries, count); inv [B, Nk + 1] is the key's canonical column in
// the chunk that wrote the state (W: the key was not in it).
__global__ void q_resolve_kernel(
    const long* __restrict__ qs, const long long* __restrict__ inv,
    const int* __restrict__ cnt, const int* __restrict__ pend,
    long* __restrict__ qoff, int* __restrict__ qn, long total, long per_b,
    int W, int Nk1) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const long b = i / per_b;
  const long long col = inv[b * Nk1 + qs[i]];
  if (col >= W) {
    qoff[i] = 0;
    qn[i] = 0;
  } else {
    const int c = cnt[b * W + col];
    qoff[i] = pend[b * W + col] - c;
    qn[i] = c;
  }
}

void chk(const at::Tensor& t, at::ScalarType st, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == st,
              name, ": expected a contiguous CUDA tensor of the right dtype");
}

}  // namespace

void scan_prep(at::Tensor ksid, at::Tensor kc, at::Tensor qsid, at::Tensor qc,
               at::Tensor qch, at::Tensor vsid, at::Tensor vc, at::Tensor ksm,
               at::Tensor kcf, at::Tensor qsi, at::Tensor qcf,
               at::Tensor qs_cm, at::Tensor qc_cm, at::Tensor qch_cm,
               at::Tensor vs_cm, at::Tensor vc_cm, at::Tensor nused,
               at::Tensor wkey, int64_t C, int64_t Nk, int64_t Nv) {
  chk(ksid, at::kInt, "ksid");
  chk(qsid, at::kInt, "qsid");
  chk(qch, at::kInt, "qch");
  chk(vsid, at::kInt, "vsid");
  chk(ksm, at::kInt, "ksm");
  chk(kcf, at::kFloat, "kcf");
  chk(qsi, at::kInt, "qsi");
  chk(qcf, at::kFloat, "qcf");
  chk(qs_cm, at::kLong, "qs_cm");
  chk(qc_cm, at::kFloat, "qc_cm");
  chk(qch_cm, at::kInt, "qch_cm");
  chk(vs_cm, at::kInt, "vs_cm");
  chk(nused, at::kInt, "nused");
  chk(wkey, at::kInt, "wkey");
  const int B = ksid.size(0), T = ksid.size(1), kk = ksid.size(2);
  const int kq = qsid.size(2), nu = vsid.size(2);
  const long n = (long)B * T;
  TORCH_CHECK(wkey.numel() == n * nu
              && (T / C) * (Nv + 1) < 2147483647LL, "scan_prep wkey");
  TORCH_CHECK(kc.is_contiguous() && qc.is_contiguous() && vc.is_contiguous()
              && vc_cm.is_contiguous()
              && kc.scalar_type() == qc.scalar_type()
              && kc.scalar_type() == vc.scalar_type()
              && kc.scalar_type() == vc_cm.scalar_type()
              && T % C == 0 && kc.numel() == n * kk && qc.numel() == n * kq
              && qch.numel() == n * kq && vc.numel() == n * nu
              && ksm.numel() == n * kk && kcf.numel() == n * kk
              && qsi.numel() == n * kq && qcf.numel() == n * kq
              && qs_cm.numel() == n * kq && qc_cm.numel() == n * kq
              && qch_cm.numel() == n * kq && vs_cm.numel() == n * nu
              && vc_cm.numel() == n * nu && nused.numel() == (T / C) * B,
              "scan_prep shapes");
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, kc.scalar_type(),
      "scan_prep", [&] {
    scan_prep_kernel<scalar_t><<<(unsigned)((n + 127) / 128), 128, 0,
                                 stream>>>(
        ksid.data_ptr<int>(), kc.data_ptr<scalar_t>(), qsid.data_ptr<int>(),
        qc.data_ptr<scalar_t>(), qch.data_ptr<int>(), vsid.data_ptr<int>(),
        vc.data_ptr<scalar_t>(), ksm.data_ptr<int>(), kcf.data_ptr<float>(),
        qsi.data_ptr<int>(), qcf.data_ptr<float>(), qs_cm.data_ptr<long>(),
        qc_cm.data_ptr<float>(), qch_cm.data_ptr<int>(),
        vs_cm.data_ptr<int>(), vc_cm.data_ptr<scalar_t>(),
        nused.data_ptr<int>(), wkey.data_ptr<int>(), B, T, (int)C, kk, kq,
        nu, (int)Nk, (int)Nv);
  });
  C10_CUDA_CHECK(cudaGetLastError());
}

void scan_post_sort(at::Tensor order, at::Tensor kcf, at::Tensor ev_tok,
                    at::Tensor ev_kc, int64_t kk) {
  chk(order, at::kLong, "order");
  chk(kcf, at::kFloat, "kcf");
  chk(ev_tok, at::kInt, "ev_tok");
  chk(ev_kc, at::kFloat, "ev_kc");
  const long n = order.numel();
  const int W = order.size(-1);
  TORCH_CHECK(kcf.numel() == n && ev_tok.numel() == n && ev_kc.numel() == n,
              "scan_post_sort shapes");
  auto stream = at::cuda::getCurrentCUDAStream();
  scan_post_sort_kernel<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(
      order.data_ptr<long>(), kcf.data_ptr<float>(), ev_tok.data_ptr<int>(),
      ev_kc.data_ptr<float>(), n, W, (int)kk);
}

// ksid / kc [B, T, kk], vsid / vc [B, T, nu], winv [B, T]: chunk j's slices
// are read in place through the batch strides.
void bnd_prep(at::Tensor ksid, at::Tensor kc, at::Tensor vsid, at::Tensor vc,
              at::Tensor winv, at::Tensor inv, at::Tensor ks_l,
              at::Tensor colrow, at::Tensor canon, at::Tensor dep_row,
              at::Tensor dep_val, at::Tensor dep_c, int64_t j, int64_t C,
              int64_t Nk) {
  chk(ksid, at::kInt, "ksid");
  chk(vsid, at::kInt, "vsid");
  chk(winv, at::kFloat, "winv");
  chk(inv, at::kLong, "inv");
  chk(ks_l, at::kLong, "ks_l");
  chk(colrow, at::kLong, "colrow");
  chk(canon, at::kBool, "canon");
  chk(dep_row, at::kLong, "dep_row");
  chk(dep_val, at::kLong, "dep_val");
  chk(dep_c, at::kFloat, "dep_c");
  const int B = ksid.size(0), T = ksid.size(1), kk = ksid.size(2);
  const int nu = vsid.size(2);
  const int W = C * kk;
  TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous()
              && kc.scalar_type() == vc.scalar_type()
              && winv.size(0) == B && winv.size(1) == T
              && inv.size(0) == B && inv.size(1) == Nk + 1
              && ks_l.numel() == (long)B * W && colrow.numel() == (long)B * W
              && canon.numel() == (long)B * W
              && dep_row.numel() == (long)B * W * nu
              && dep_val.numel() == (long)B * W * nu
              && dep_c.numel() == (long)B * W * nu && (j + 1) * C <= T,
              "bnd_prep shapes");
  const long n = (long)B * W;
  const long t0 = j * C;
  auto stream = at::cuda::getCurrentCUDAStream();
  const unsigned blocks = (unsigned)((n + 255) / 256);
  bnd_inv_kernel<<<blocks, 256, 0, stream>>>(
      ksid.data_ptr<int>() + t0 * kk, (long long*)inv.data_ptr<long>(),
      (long)T * kk, B, W, (int)Nk);
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, kc.scalar_type(),
      "bnd_prep", [&] {
    bnd_deposit_kernel<scalar_t><<<blocks, 256, 0, stream>>>(
        ksid.data_ptr<int>() + t0 * kk, kc.data_ptr<scalar_t>() + t0 * kk,
        vsid.data_ptr<int>() + t0 * nu, vc.data_ptr<scalar_t>() + t0 * nu,
        winv.data_ptr<float>() + t0, (const long long*)inv.data_ptr<long>(),
        ks_l.data_ptr<long>(), colrow.data_ptr<long>(),
        canon.data_ptr<bool>(), dep_row.data_ptr<long>(),
        dep_val.data_ptr<long>(), dep_c.data_ptr<float>(), (long)T * kk,
        (long)T * nu, (long)T, B, (int)C, kk, nu, (int)Nk);
  });
  C10_CUDA_CHECK(cudaGetLastError());
}

// S_id / S_c: the fresh state (ids Nv, coefficients 0) the first boundary
// writes; kc [B, T, kk], vsid / vc [B, T, nu], winv [B, T] read in place.
void bnd_replay0(at::Tensor kc, at::Tensor vsid, at::Tensor vc,
                 at::Tensor winv, at::Tensor dest, at::Tensor wrow,
                 at::Tensor S_id, at::Tensor S_c, int64_t j, int64_t C) {
  chk(vsid, at::kInt, "vsid");
  chk(winv, at::kFloat, "winv");
  chk(dest, at::kLong, "dest");
  chk(wrow, at::kLong, "wrow");
  chk(S_id, at::kInt, "S_id");
  chk(S_c, at::kFloat, "S_c");
  const int B = kc.size(0), T = kc.size(1), kk = kc.size(2);
  const int nu = vsid.size(2), R = S_id.size(2), Nk1 = S_id.size(1);
  const int W = C * kk;
  TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous()
              && kc.scalar_type() == vc.scalar_type()
              && winv.size(0) == B && winv.size(1) == T
              && dest.size(0) == B && dest.size(1) == (long)W * nu
              && wrow.size(0) == B && wrow.size(1) == W
              && S_c.sizes() == S_id.sizes() && (j + 1) * C <= T,
              "bnd_replay0 shapes");
  const long n = (long)B * W * nu;
  const long t0 = j * C;
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, kc.scalar_type(),
      "bnd_replay0", [&] {
    bnd_replay0_kernel<scalar_t><<<(unsigned)((n + 255) / 256), 256, 0,
                                   stream>>>(
        kc.data_ptr<scalar_t>() + t0 * kk, vsid.data_ptr<int>() + t0 * nu,
        vc.data_ptr<scalar_t>() + t0 * nu, winv.data_ptr<float>() + t0,
        dest.data_ptr<long>(), wrow.data_ptr<long>(), S_id.data_ptr<int>(),
        S_c.data_ptr<float>(), (long)T * kk, (long)T * nu, (long)T, B,
        (int)C, kk, nu, R, Nk1);
  });
  C10_CUDA_CHECK(cudaGetLastError());
}

// dkc [B, T, kk], dvc [B, T, nu] (and dwi [B, T]) fp32, accumulated in
// place on chunk j's slices.
void bnd_ddep0(at::Tensor Gs, at::Tensor wrow, at::Tensor dest, at::Tensor kc,
               at::Tensor vc, at::Tensor winv, at::Tensor dkc, at::Tensor dvc,
               c10::optional<at::Tensor> dwi, int64_t j, int64_t C,
               c10::optional<at::Tensor> cnt,
               c10::optional<at::Tensor> pend, int64_t Rp) {
  chk(Gs, at::kFloat, "Gs");
  chk(wrow, at::kLong, "wrow");
  chk(dest, at::kLong, "dest");
  chk(winv, at::kFloat, "winv");
  chk(dkc, at::kFloat, "dkc");
  chk(dvc, at::kFloat, "dvc");
  const bool packed = cnt.has_value();     // Gs [B, W * nu]: state_pack
  const int B = kc.size(0), T = kc.size(1), kk = kc.size(2);
  const int nu = vc.size(2);
  const int R = packed ? int(Rp) : Gs.size(2);
  const int Nk1 = packed ? 0 : Gs.size(1);
  const int W = C * kk;
  if (packed) {
    chk(*cnt, at::kInt, "cnt");
    chk(*pend, at::kInt, "pend");
    TORCH_CHECK(Gs.numel() == (long)B * W * nu && cnt->numel() == (long)B * W
                && pend->numel() == (long)B * W && Rp > 0,
                "bnd_ddep0: packed state");
  }
  TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous()
              && kc.scalar_type() == vc.scalar_type()
              && winv.size(0) == B && winv.size(1) == T
              && dest.size(0) == B && dest.size(1) == (long)W * nu
              && wrow.size(0) == B && wrow.size(1) == W
              && dkc.numel() == kc.numel() && dvc.numel() == vc.numel()
              && (j + 1) * C <= T && (kk * nu + kk) * 4 <= 40000,
              "bnd_ddep0 shapes");
  float* pw = nullptr;
  if (dwi.has_value()) {
    chk(*dwi, at::kFloat, "dwi");
    TORCH_CHECK(dwi->numel() == (long)B * T, "dwi size");
    pw = dwi->data_ptr<float>() + j * C;
  }
  const long t0 = j * C;
  auto stream = at::cuda::getCurrentCUDAStream();
  dim3 grid((unsigned)C, (unsigned)B);
  const size_t smem = (size_t(kk) * nu + kk) * sizeof(float);
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, kc.scalar_type(),
      "bnd_ddep0", [&] {
    bnd_ddep0_kernel<scalar_t><<<grid, DT, smem, stream>>>(
        Gs.data_ptr<float>(), wrow.data_ptr<long>(), dest.data_ptr<long>(),
        kc.data_ptr<scalar_t>() + t0 * kk, vc.data_ptr<scalar_t>() + t0 * nu,
        winv.data_ptr<float>() + t0, dkc.data_ptr<float>() + t0 * kk,
        dvc.data_ptr<float>() + t0 * nu, pw, (long)T * kk, (long)T * nu,
        (long)T, (int)C, kk, nu, R, Nk1,
        packed ? cnt->data_ptr<int>() : nullptr,
        packed ? pend->data_ptr<int>() : nullptr);
  });
  C10_CUDA_CHECK(cudaGetLastError());
}

void carry_bwd_sp(at::Tensor sid, at::Tensor sc, at::Tensor qsid,
                  at::Tensor qc, at::Tensor qch, at::Tensor vsel,
                  at::Tensor dzz, at::Tensor rscale, at::Tensor dqc,
                  at::Tensor dsc, int64_t n1v, int64_t G, int64_t t0,
                  c10::optional<at::Tensor> qn, int64_t Rp) {
  chk(sid, at::kInt, "sid");
  chk(sc, at::kFloat, "sc");
  chk(qsid, at::kLong, "qsid");
  chk(qc, at::kFloat, "qc");
  chk(qch, at::kInt, "qch");
  chk(vsel, at::kLong, "vsel");
  chk(rscale, at::kFloat, "rscale");
  chk(dqc, at::kFloat, "dqc");
  chk(dsc, at::kFloat, "dsc");
  const bool packed = qn.has_value();      // sid / sc / dsc [B, Lp]
  const int B = sid.size(0);
  const int Nk1 = packed ? 0 : sid.size(1);
  const int R = packed ? int(Rp) : sid.size(2);
  const long long Lp = packed ? sid.size(1) : 0;
  if (packed) {
    chk(*qn, at::kInt, "qn");
    TORCH_CHECK(sid.dim() == 2 && qn->numel() == qsid.numel() && Rp > 0,
                "carry_bwd_sp: packed state");
  }
  const int c = qsid.size(1), kq = qsid.size(2);
  const int T = vsel.size(1), KV = vsel.size(2);
  TORCH_CHECK(dzz.is_cuda() && dzz.is_contiguous() && dzz.dim() == 4
              && dzz.size(0) == B && dzz.size(1) == T && dzz.size(2) == G
              && dzz.size(3) == KV && rscale.size(1) == T
              && dqc.numel() == (long)B * c * kq
              && dsc.sizes() == sid.sizes() && t0 + c <= T,
              "carry_bwd_sp shapes");
  constexpr int TH = 128;
  dim3 grid(c, B);
  const size_t smem = size_t(n1v) * 4 + size_t(kq) * 16;
  TORCH_CHECK(smem <= 48 * 1024, "carry_bwd_sp: shared memory");
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, dzz.scalar_type(),
      "carry_bwd_sp", [&] {
    carry_bwd_sp_kernel<TH, scalar_t><<<grid, TH, smem, stream>>>(
        sid.data_ptr<int>(), sc.data_ptr<float>(), qsid.data_ptr<long>(),
        qc.data_ptr<float>(), qch.data_ptr<int>(), vsel.data_ptr<long>(),
        dzz.data_ptr<scalar_t>(), rscale.data_ptr<float>(),
        dqc.data_ptr<float>(), dsc.data_ptr<float>(), c, kq, R, Nk1,
        int(n1v), int(G), T, KV, int(t0),
        packed ? qn->data_ptr<int>() : nullptr, Lp);
  });
  C10_CUDA_CHECK(cudaGetLastError());
}

void writes_by_slot(at::Tensor skey, at::Tensor sord, at::Tensor vc,
                    at::Tensor w_vs, at::Tensor w_c, int64_t C, int64_t Nv) {
  chk(skey, at::kInt, "skey");
  chk(sord, at::kLong, "sord");
  chk(w_vs, at::kInt, "w_vs");
  chk(w_c, at::kFloat, "w_c");
  const int B = vc.size(0), T = vc.size(1), nu = vc.size(2);
  const int n = T * nu;
  const long total = (long)B * n;
  TORCH_CHECK(vc.is_cuda() && vc.is_contiguous() && T % C == 0
              && C <= 32768 && Nv < 65535 && skey.numel() == total
              && sord.numel() == total && w_vs.numel() == total
              && w_c.numel() == total, "writes_by_slot shapes");
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES_AND2(at::kBFloat16, at::kHalf, vc.scalar_type(),
      "writes_by_slot", [&] {
    writes_by_slot_kernel<scalar_t><<<(total + 255) / 256, 256, 0, stream>>>(
        skey.data_ptr<int>(), sord.data_ptr<long>(), vc.data_ptr<scalar_t>(),
        w_vs.data_ptr<int>(), w_c.data_ptr<float>(), total, n, (int)C, nu,
        (int)Nv);
  });
  C10_CUDA_CHECK(cudaGetLastError());
}

// The packed state after the first boundary (see state_cnt_kernel): cnt
// [B, W] zeros in; then, with pend = cumsum(cnt), the entries.
void state_cnt(at::Tensor dest, at::Tensor cnt, int64_t R) {
  chk(dest, at::kLong, "dest");
  chk(cnt, at::kInt, "cnt");
  const long B = dest.size(0), n = dest.size(1);
  const int W = cnt.size(1);
  TORCH_CHECK(cnt.size(0) == B && R > 0, "state_cnt shapes");
  const long total = B * n;
  state_cnt_kernel<<<(unsigned)((total + 255) / 256), 256, 0,
                     at::cuda::getCurrentCUDAStream()>>>(
      dest.data_ptr<long>(), cnt.data_ptr<int>(), total, n, W, (int)R);
  C10_CUDA_CHECK(cudaGetLastError());
}

void state_pack(at::Tensor dest, at::Tensor dep_val, at::Tensor rep_c,
                at::Tensor cnt, at::Tensor pend, at::Tensor P_id,
                at::Tensor P_c, int64_t R) {
  chk(dest, at::kLong, "dest");
  chk(dep_val, at::kLong, "dep_val");
  chk(cnt, at::kInt, "cnt");
  chk(pend, at::kInt, "pend");
  chk(P_id, at::kInt, "P_id");
  chk(P_c, at::kFloat, "P_c");
  const long B = dest.size(0), n = dest.size(1);
  const int W = cnt.size(1);
  TORCH_CHECK(rep_c.is_cuda() && rep_c.scalar_type() == at::kFloat
              && rep_c.dim() == 3 && rep_c.size(0) == B && rep_c.size(1) == W
              && rep_c.size(2) == R && rep_c.stride(2) == 1
              && rep_c.stride(1) == R && dep_val.numel() == B * n
              && cnt.size(0) == B && pend.numel() == cnt.numel()
              && P_id.numel() == B * n && P_c.numel() == B * n,
              "state_pack shapes");
  const long total = B * n;
  state_pack_kernel<<<(unsigned)((total + 255) / 256), 256, 0,
                      at::cuda::getCurrentCUDAStream()>>>(
      dest.data_ptr<long>(), dep_val.data_ptr<long>(),
      rep_c.data_ptr<float>(), (long)rep_c.stride(0), cnt.data_ptr<int>(),
      pend.data_ptr<int>(), P_id.data_ptr<int>(), P_c.data_ptr<float>(),
      total, n, W, (int)R);
  C10_CUDA_CHECK(cudaGetLastError());
}

void q_resolve(at::Tensor qs, at::Tensor inv, at::Tensor cnt, at::Tensor pend,
               at::Tensor qoff, at::Tensor qn) {
  chk(qs, at::kLong, "qs");
  chk(inv, at::kLong, "inv");
  chk(cnt, at::kInt, "cnt");
  chk(pend, at::kInt, "pend");
  chk(qoff, at::kLong, "qoff");
  chk(qn, at::kInt, "qn");
  const long B = qs.size(0);
  const long total = qs.numel();
  TORCH_CHECK(inv.size(0) == B && cnt.size(0) == B
              && pend.numel() == cnt.numel() && qoff.numel() == total
              && qn.numel() == total, "q_resolve shapes");
  q_resolve_kernel<<<(unsigned)((total + 255) / 256), 256, 0,
                     at::cuda::getCurrentCUDAStream()>>>(
      qs.data_ptr<long>(), (const long long*)inv.data_ptr<long>(),
      cnt.data_ptr<int>(), pend.data_ptr<int>(), qoff.data_ptr<long>(),
      qn.data_ptr<int>(), total, total / B, (int)cnt.size(1),
      (int)inv.size(1));
  C10_CUDA_CHECK(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("state_cnt", &state_cnt, "packed state: entries per key row");
  m.def("state_pack", &state_pack, "packed state: the entries");
  m.def("q_resolve", &q_resolve, "packed state: a query's entries");
  m.def("scan_prep", &scan_prep, "scan keys / queries / values bookkeeping");
  m.def("scan_post_sort", &scan_post_sort, "event token + coefficient");
  m.def("bnd_prep", &bnd_prep, "boundary canonical columns + deposits");
  m.def("bnd_replay0", &bnd_replay0, "first boundary's state, replayed");
  m.def("bnd_ddep0", &bnd_ddep0, "first boundary's deposit gradients");
  m.def("carry_bwd_sp", &carry_bwd_sp, "carry backward, selected slots");
  m.def("writes_by_slot", &writes_by_slot,
        "every chunk's value writes in (slot, token) order");
}

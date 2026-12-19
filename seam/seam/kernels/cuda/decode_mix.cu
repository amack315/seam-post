// heads.decode_mix fused per token (kernels/decode_mix.py): one CTA per
// (b, t) does what the torch.compile'd stage does with ~17 launches per
// layer forward and backward.
//
// Forward, for token t with the kv selected value slots' channel scores
// zz[g, v] (g < G channels, v < kv):
//   1. per channel, the top kc of |zz[g, :]|: the first kc of inductor's
//      sort of the kv keys (a bitonic network without a tie rule,
//      triton_helpers.sort_with_index(descending=True, stable=False); the
//      same network as stream_ops' bitonic_desc), so equal keys at the cut
//      keep the entries the compiled stage keeps -> keep[g, v];
//   2. o[v, h] = sum_g (zz[g, v] * keep) * W_out[h, g], fp32, g in order
//      by fused multiply-adds from 0 (cutlass' simt sgemm of the compiled
//      stage accumulates the same way; checked bit for bit on captures);
//      times valid[v] = (some channel kept v) & (some zz[., v] != 0) &
//      (vid < m_head), vid = cand_v[b, vsel[v]];
//   3. the top k_out of the kv * n_h candidates c = v * n_h + h by |o|
//      (-1 when invalid; bf16-rounded under KEY16), ties to the lowest c
//      (row_topk's rule: block_topk), in index order;
//   4. their packed ids m_core + h * m_head + vid % m_head sorted ascending
//      by inductor's ascending bitonic network (equal ids: the network's
//      order), values carried along.
// Saved for the backward: each output's candidate c and the keep mask.
// With a value map (dm_fwd_vm / dm_bwd_vm, cfg.head_vmap; VM = true) vmt
// [m_core, n_h] int32 holds sigma_h(i) at [i, h]: candidate (v, h) is
// valid where sigma_h(vid) >= 0 (instead of vid < m_head, so validity is
// per candidate, not per value) and its packed id is m_core + h * m_head +
// sigma_h(vid) (vid % m_head where it has none), as heads.decode_mix's
// map path; two values sharing a slot are two candidates. VM = false is
// the kernel without a map, unchanged.
//
// (dm_bwd re-reads zz from global memory for each value slot's nonzero
// test; staging that test in shared memory: no change, 0.307 vs 0.306 ms
// forward + backward.)
// Backward: do[c] at the selected candidates (times valid), dzz[g, v] =
// keep * sum_h do[v, h] W_out[h, g] (in zz's dtype) and per token
// dW[h, g] = sum_v do[v, h] zz[g, v] keep (summed over tokens by the
// caller in token order): equal to autograd's at fp32 rounding.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

#include "topk_select.cuh"

namespace {

#ifndef DM_THREADS
#define DM_THREADS 256
#endif
constexpr int THREADS = DM_THREADS;
constexpr int NW = THREADS / 32;
constexpr int GMAX = 16;
constexpr int KVMAX = 64;
constexpr int NHMAX = 16;
constexpr int CMAX = KVMAX * NHMAX;    // candidates
constexpr int KOMAX = 256;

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

// inductor's descending bitonic network over P = n (a power of two)
// entries of one row, one warp: pairs (p, p + s) with (p / s) even; the
// last merge unflipped. Keys float (NaN on the right swaps), as
// stream_ops' bitonic_desc (no padding here).
__device__ __forceinline__ void warp_bitonic_desc(float* bk, short* bi,
                                                  int P) {
  const int lane = threadIdx.x & 31;
  int nd = 0;
  while ((1 << nd) < P) nd++;
  for (int stage = 1; stage <= nd; stage++) {
    for (int j = 0; j < stage; j++) {
      const int s = 1 << (stage - 1 - j);
      for (int q = lane; q < P / 2; q += 32) {
        const int p = (q / s) * 2 * s + q % s;
        const bool flip = stage < nd && ((p >> stage) & 1);
        const int r = p + s;
        const float l = bk[p], rr = bk[r];
        const bool c = (l < rr) || (rr != rr);
        if (c != flip) {
          bk[p] = rr;
          bk[r] = l;
          const short t = bi[p];
          bi[p] = bi[r];
          bi[r] = t;
        }
      }
      __syncwarp();
    }
  }
}

// The same descending network over exactly 64 entries held in one warp's
// registers: lane l holds positions l (slot 0) and l + 32 (slot 1); a step
// of stride s < 32 exchanges with lane l ^ s by shuffles, stride 32 is the
// lane's own two slots. Both members of a pair evaluate the compare on
// (lower, upper) and take the partner's entry when it swaps. Same data
// movement as warp_bitonic_desc, bit for bit.
__device__ __forceinline__ void warp_bitonic_desc64(float (&k)[2],
                                                    short (&ix)[2]) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int stage = 1; stage <= 6; stage++) {
#pragma unroll
    for (int j = 0; j < stage; j++) {
      const int s = 1 << (stage - 1 - j);
      if (s == 32) {
        // stage 6, the last merge: no flip
        const float l = k[0], r = k[1];
        const bool c = (l < r) || (r != r);
        if (c) {
          k[0] = r;
          k[1] = l;
          const short t = ix[0];
          ix[0] = ix[1];
          ix[1] = t;
        }
      } else {
#pragma unroll
        for (int q = 0; q < 2; q++) {
          const int p = lane + 32 * q;
          const float pk = __shfl_xor_sync(0xffffffffu, k[q], s);
          const short pi = short(__shfl_xor_sync(0xffffffffu, int(ix[q]), s));
          const bool upper = (p & s) != 0;
          const int plow = upper ? p - s : p;
          const bool flip = stage < 6 && ((plow >> stage) & 1);
          const float l = upper ? pk : k[q], r = upper ? k[q] : pk;
          const bool c = (l < r) || (r != r);
          if (c != flip) {
            k[q] = pk;
            ix[q] = pi;
          }
        }
      }
    }
  }
}

// the ascending network over exactly 64 int64 keys in one warp's registers
// (as warp_bitonic_desc64)
__device__ __forceinline__ void warp_bitonic_asc64(long long (&k)[2],
                                                   short (&ix)[2]) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int stage = 1; stage <= 6; stage++) {
#pragma unroll
    for (int j = 0; j < stage; j++) {
      const int s = 1 << (stage - 1 - j);
      if (s == 32) {
        if (k[0] > k[1]) {
          const long long t = k[0];
          k[0] = k[1];
          k[1] = t;
          const short u = ix[0];
          ix[0] = ix[1];
          ix[1] = u;
        }
      } else {
#pragma unroll
        for (int q = 0; q < 2; q++) {
          const int p = lane + 32 * q;
          const long long pk = __shfl_xor_sync(0xffffffffu, k[q], s);
          const short pi = short(__shfl_xor_sync(0xffffffffu, int(ix[q]), s));
          const bool upper = (p & s) != 0;
          const int plow = upper ? p - s : p;
          const bool flip = stage < 6 && ((plow >> stage) & 1);
          const long long l = upper ? pk : k[q], r = upper ? k[q] : pk;
          if ((l > r) != flip) {
            k[q] = pk;
            ix[q] = pi;
          }
        }
      }
    }
  }
}

// the ascending network (sort_with_index(descending=False)) over int64
// keys, the whole block
__device__ __forceinline__ void block_bitonic_asc(long long* bk, short* bi,
                                                  int P) {
  int nd = 0;
  while ((1 << nd) < P) nd++;
  for (int stage = 1; stage <= nd; stage++) {
    for (int j = 0; j < stage; j++) {
      const int s = 1 << (stage - 1 - j);
      for (int q = threadIdx.x; q < P / 2; q += THREADS) {
        const int p = (q / s) * 2 * s + q % s;
        const bool flip = stage < nd && ((p >> stage) & 1);
        const int r = p + s;
        const long long l = bk[p], rr = bk[r];
        const bool c = l > rr;
        if (c != flip) {
          bk[p] = rr;
          bk[r] = l;
          const short t = bi[p];
          bi[p] = bi[r];
          bi[r] = t;
        }
      }
      __syncthreads();
    }
  }
}

struct Fwd {
  float zz[GMAX * KVMAX];
  float sk[GMAX * KVMAX];
  short si[GMAX * KVMAX];
  unsigned char keep[GMAX * KVMAX];
  long long vid[KVMAX];
  unsigned char valid[KVMAX];
  float o[CMAX];
  unsigned su[CMAX];
  float w[NHMAX * GMAX];
  int sel[KOMAX];
  long long ids[KOMAX];
  short ord[KOMAX];
};

template <typename T, typename WT, bool KEY16, typename CV, bool VM>
__global__ __launch_bounds__(THREADS) void dm_fwd_kernel(
    const T* __restrict__ zz, const int64_t* __restrict__ vsel,
    const CV* __restrict__ cand_v, const WT* __restrict__ w_out,
    const int* __restrict__ vmt,
    int64_t* __restrict__ o_ids, float* __restrict__ o_val,
    short* __restrict__ osel, unsigned char* __restrict__ keep_out, int T_,
    int G, int KV, int NH, int Nc, int kc, int k_out, int64_t m_core,
    int64_t mh) {
  __shared__ Fwd S;
  __shared__ seam_topk::Scratch<THREADS> sc;
  // VM: sigma_h(vid) of candidate v * NH + h (one entry without a map: the
  // kernel without a map keeps its shared memory footprint)
  __shared__ int vslot[VM ? CMAX : 1];
  const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
  const int bt = blockIdx.x, b = bt / T_;
  const int GK = G * KV;
  for (int i = tid; i < GK; i += THREADS) {
    const float z = tof(zz[size_t(bt) * GK + i]);
    S.zz[i] = z;
    S.sk[i] = fabsf(z);
    S.si[i] = short(i % KV);
    S.keep[i] = 0;
  }
  for (int i = tid; i < NH * G; i += THREADS) S.w[i] = tof(w_out[i]);
  for (int v = tid; v < KV; v += THREADS)
    S.vid[v] = int64_t(cand_v[size_t(b) * Nc + vsel[size_t(bt) * KV + v]]);
  __syncthreads();
  if (KV == 64) {
    for (int g = wi; g < G; g += NW) {
      float k2[2] = {S.sk[g * 64 + lane], S.sk[g * 64 + lane + 32]};
      short i2[2] = {short(lane), short(lane + 32)};
      warp_bitonic_desc64(k2, i2);
      S.si[g * 64 + lane] = i2[0];
      S.si[g * 64 + lane + 32] = i2[1];
    }
  } else {
    for (int g = wi; g < G; g += NW)
      warp_bitonic_desc(S.sk + g * KV, S.si + g * KV, KV);
  }
  __syncthreads();
  for (int i = tid; i < G * kc; i += THREADS) {
    const int g = i / kc, r = i % kc;
    S.keep[g * KV + S.si[g * KV + r]] = 1;
  }
  __syncthreads();
  for (int v = tid; v < KV; v += THREADS) {
    bool kept = false, nz = false;
    for (int g = 0; g < G; g++) {
      kept |= S.keep[g * KV + v] != 0;
      nz |= S.zz[g * KV + v] != 0.0f;
    }
    S.valid[v] = kept && nz && (VM || S.vid[v] < mh);
  }
  if (VM) {
    for (int c = tid; c < KV * NH; c += THREADS)
      vslot[c] = vmt[size_t(S.vid[c / NH]) * NH + c % NH];
  }
  for (int i = tid; i < GK; i += THREADS)
    keep_out[size_t(bt) * GK + i] = S.keep[i];
  __syncthreads();
  const int C = KV * NH;
  unsigned m = 0;
  for (int c = tid; c < C; c += THREADS) {
    const int v = c / NH, h = c % NH;
    float acc = 0.0f;
    for (int g = 0; g < G; g++) {
      const float zk = S.zz[g * KV + v] * (S.keep[g * KV + v] ? 1.0f : 0.0f);
      acc = fmaf(zk, S.w[h * G + g], acc);
    }
    const bool ok = S.valid[v] != 0 && (!VM || vslot[c] >= 0);
    const float o = acc * (ok ? 1.0f : 0.0f);
    S.o[c] = o;
    float key = ok ? fabsf(o) : -1.0f;
    const unsigned u = KEY16 ? seam_topk::ord_key(__float2bfloat16(key))
                             : seam_topk::ord_key(key);
    S.su[c] = u;
    m = max(m, u);
  }
  __syncthreads();
  // (block_topk's refinement at 64 / 96 / 128 candidates: 0.177 / 0.168 /
  // 0.168 ms per call against 0.169 without: not taken)
  seam_topk::block_topk<THREADS, int, 0>(S.su, C, k_out, m, S.sel, sc);
  for (int j = tid; j < k_out; j += THREADS) {
    const int c = S.sel[j], v = c / NH, h = c % NH;
    if (VM) {
      const int sl = vslot[c];
      S.ids[j] = m_core + int64_t(h) * mh +
                 (sl >= 0 ? int64_t(sl) : S.vid[v] % mh);
    } else {
      S.ids[j] = m_core + int64_t(h) * mh + S.vid[v] % mh;
    }
    S.ord[j] = short(j);
  }
  __syncthreads();
  if (k_out == 64) {
    if (wi == 0) {
      long long k2[2] = {S.ids[lane], S.ids[lane + 32]};
      short i2[2] = {short(lane), short(lane + 32)};
      warp_bitonic_asc64(k2, i2);
      S.ids[lane] = k2[0];
      S.ids[lane + 32] = k2[1];
      S.ord[lane] = i2[0];
      S.ord[lane + 32] = i2[1];
    }
    __syncthreads();
  } else {
    block_bitonic_asc(S.ids, S.ord, k_out);
  }
  for (int j = tid; j < k_out; j += THREADS) {
    const int c = S.sel[S.ord[j]];
    const size_t o = size_t(bt) * k_out + j;
    o_ids[o] = S.ids[j];
    o_val[o] = S.o[c];
    osel[o] = short(c);
  }
}

template <typename T, typename WT, typename CV, bool VM>
__global__ __launch_bounds__(THREADS) void dm_bwd_kernel(
    const T* __restrict__ zz, const WT* __restrict__ w_out,
    const int* __restrict__ vmt,
    const short* __restrict__ osel, const unsigned char* __restrict__ keep,
    const int64_t* __restrict__ vsel, const CV* __restrict__ cand_v,
    const float* __restrict__ dval, T* __restrict__ dzz,
    float* __restrict__ dwp, int T_, int G, int KV, int NH, int Nc,
    int k_out, int64_t mh) {
  __shared__ float zk[GMAX * KVMAX];
  __shared__ float dO[CMAX];
  __shared__ float w[NHMAX * GMAX];
  __shared__ unsigned char kp[GMAX * KVMAX];
  __shared__ unsigned char valid[KVMAX];
  __shared__ int64_t vids[VM ? KVMAX : 1];
  const int tid = threadIdx.x;
  const int bt = blockIdx.x, b = bt / T_;
  const int GK = G * KV, C = KV * NH;
  for (int i = tid; i < GK; i += THREADS) {
    const unsigned char k = keep[size_t(bt) * GK + i];
    kp[i] = k;
    zk[i] = tof(zz[size_t(bt) * GK + i]) * (k ? 1.0f : 0.0f);
  }
  for (int i = tid; i < NH * G; i += THREADS) w[i] = tof(w_out[i]);
  for (int c = tid; c < C; c += THREADS) dO[c] = 0.0f;
  __syncthreads();
  for (int v = tid; v < KV; v += THREADS) {
    bool kept = false, nz = false;
    for (int g = 0; g < G; g++) {
      kept |= kp[g * KV + v] != 0;
      nz |= tof(zz[size_t(bt) * GK + g * KV + v]) != 0.0f;
    }
    const int64_t vid =
        int64_t(cand_v[size_t(b) * Nc + vsel[size_t(bt) * KV + v]]);
    valid[v] = kept && nz && (VM || vid < mh);
    if (VM) vids[v] = vid;
  }
  for (int j = tid; j < k_out; j += THREADS)
    dO[osel[size_t(bt) * k_out + j]] = dval[size_t(bt) * k_out + j];
  __syncthreads();
  for (int c = tid; c < C; c += THREADS) {
    const bool ok = valid[c / NH] &&
                    (!VM || vmt[size_t(vids[c / NH]) * NH + c % NH] >= 0);
    dO[c] = dO[c] * (ok ? 1.0f : 0.0f);
  }
  __syncthreads();
  for (int i = tid; i < GK; i += THREADS) {
    const int g = i / KV, v = i % KV;
    float a = 0.0f;
    for (int h = 0; h < NH; h++) a = fmaf(dO[v * NH + h], w[h * G + g], a);
    dzz[size_t(bt) * GK + i] = fromf<T>(a * (kp[i] ? 1.0f : 0.0f));
  }
  for (int x = tid; x < NH * G; x += THREADS) {
    const int h = x / G, g = x % G;
    float a = 0.0f;
    for (int v = 0; v < KV; v++) a = fmaf(dO[v * NH + h], zk[g * KV + v], a);
    dwp[size_t(bt) * NH * G + x] = a;
  }
}

template <typename F>
void dispatch(const at::Tensor& zz, const at::Tensor& w, F f) {
  const bool zb = zz.scalar_type() == at::kBFloat16;
  const bool wb = w.scalar_type() == at::kBFloat16;
  if (zb && wb) f(__nv_bfloat16(), __nv_bfloat16());
  else if (zb) f(__nv_bfloat16(), float());
  else if (wb) f(float(), __nv_bfloat16());
  else f(float(), float());
}

}  // namespace

// zz [B, T, G, kv], vsel [B, T, kv] int64, cand_v [B, Nc] int64, w_out
// [n_h, G] -> {o_ids [B, T, k] int64, o_val [B, T, k] fp32, osel [B, T, k]
// int16, keep [B, T, G, kv] uint8}
std::vector<at::Tensor> dm_fwd_impl(at::Tensor zz, at::Tensor vsel,
                                    at::Tensor cand_v, at::Tensor w_out,
                                    const at::Tensor* vmt, int64_t kc,
                                    int64_t k_out, int64_t m_core,
                                    int64_t mh, bool key16) {
  TORCH_CHECK(zz.is_cuda() && zz.dim() == 4 && zz.is_contiguous());
  TORCH_CHECK(vsel.scalar_type() == at::kLong && vsel.is_contiguous() &&
              (cand_v.scalar_type() == at::kLong ||
               cand_v.scalar_type() == at::kInt) && cand_v.is_contiguous() &&
              w_out.is_contiguous() && w_out.dim() == 2);
  const int B = zz.size(0), T_ = zz.size(1), G = zz.size(2),
            KV = zz.size(3), NH = w_out.size(0), Nc = cand_v.size(1);
  TORCH_CHECK(w_out.size(1) == G && G <= GMAX && KV <= KVMAX &&
                  NH <= NHMAX && (KV & (KV - 1)) == 0 &&
                  (k_out & (k_out - 1)) == 0 && k_out <= KOMAX &&
                  k_out <= KV * NH && kc <= KV,
              "decode_mix: shape out of range");
  if (vmt != nullptr)
    TORCH_CHECK(vmt->is_cuda() && vmt->scalar_type() == at::kInt &&
                    vmt->is_contiguous() && vmt->dim() == 2 &&
                    vmt->size(0) == m_core && vmt->size(1) == NH,
                "decode_mix: value map [m_core, n_h] int32");
  const int* vp = vmt != nullptr ? vmt->data_ptr<int>() : nullptr;
  auto o_ids = at::empty({B, T_, k_out}, vsel.options());
  auto o_val = at::empty({B, T_, k_out}, zz.options().dtype(at::kFloat));
  auto osel = at::empty({B, T_, k_out}, vsel.options().dtype(at::kShort));
  auto keep = at::empty({B, T_, G, KV}, vsel.options().dtype(at::kByte));
  if (B * T_ == 0) return {o_ids, o_val, osel, keep};
  auto stream = at::cuda::getCurrentCUDAStream();
  dispatch(zz, w_out, [&](auto zt, auto wt) {
    using T = decltype(zt);
    using W = decltype(wt);
    const bool c32 = cand_v.scalar_type() == at::kInt;
    auto launch = [&](auto kern, auto cvt) {
      using CVT = decltype(cvt);
      kern<<<B * T_, THREADS, 0, stream>>>(
          reinterpret_cast<const T*>(zz.data_ptr()),
          vsel.data_ptr<int64_t>(),
          reinterpret_cast<const CVT*>(cand_v.data_ptr()),
          reinterpret_cast<const W*>(w_out.data_ptr()), vp,
          o_ids.data_ptr<int64_t>(), o_val.data_ptr<float>(),
          osel.data_ptr<short>(), keep.data_ptr<unsigned char>(), T_, G, KV,
          NH, Nc, int(kc), int(k_out), m_core, mh);
    };
    if (vp == nullptr) {
      if (c32) {
        if (key16) launch(dm_fwd_kernel<T, W, true, int, false>, int());
        else launch(dm_fwd_kernel<T, W, false, int, false>, int());
      } else {
        if (key16)
          launch(dm_fwd_kernel<T, W, true, int64_t, false>, int64_t());
        else launch(dm_fwd_kernel<T, W, false, int64_t, false>, int64_t());
      }
    } else {
      if (c32) {
        if (key16) launch(dm_fwd_kernel<T, W, true, int, true>, int());
        else launch(dm_fwd_kernel<T, W, false, int, true>, int());
      } else {
        if (key16)
          launch(dm_fwd_kernel<T, W, true, int64_t, true>, int64_t());
        else launch(dm_fwd_kernel<T, W, false, int64_t, true>, int64_t());
      }
    }
  });
  C10_CUDA_CHECK(cudaGetLastError());
  return {o_ids, o_val, osel, keep};
}

// -> {dzz [B, T, G, kv] (zz's dtype), dW [n_h, G] fp32}
std::vector<at::Tensor> dm_bwd_impl(at::Tensor zz, at::Tensor w_out,
                                    const at::Tensor* vmt, at::Tensor osel,
                                    at::Tensor keep, at::Tensor vsel,
                                    at::Tensor cand_v, at::Tensor dval,
                                    int64_t mh) {
  TORCH_CHECK(dval.scalar_type() == at::kFloat && dval.is_contiguous() &&
              dval.sizes() == osel.sizes());
  const int B = zz.size(0), T_ = zz.size(1), G = zz.size(2),
            KV = zz.size(3), NH = w_out.size(0), Nc = cand_v.size(1),
            k_out = osel.size(2);
  auto dzz = at::empty_like(zz);
  auto dwp = at::empty({std::max(B * T_, 1), NH * G},
                       zz.options().dtype(at::kFloat));
  if (B * T_ == 0) return {dzz, at::zeros({NH, G}, dwp.options())};
  const int* vp = vmt != nullptr ? vmt->data_ptr<int>() : nullptr;
  auto stream = at::cuda::getCurrentCUDAStream();
  dispatch(zz, w_out, [&](auto zt, auto wt) {
    using T = decltype(zt);
    using W = decltype(wt);
    auto launch = [&](auto kern, auto cvt) {
      using CVT = decltype(cvt);
      kern<<<B * T_, THREADS, 0, stream>>>(
          reinterpret_cast<const T*>(zz.data_ptr()),
          reinterpret_cast<const W*>(w_out.data_ptr()), vp,
          osel.data_ptr<short>(), keep.data_ptr<unsigned char>(),
          vsel.data_ptr<int64_t>(),
          reinterpret_cast<const CVT*>(cand_v.data_ptr()),
          dval.data_ptr<float>(), reinterpret_cast<T*>(dzz.data_ptr()),
          dwp.data_ptr<float>(), T_, G, KV, NH, Nc, int(k_out), mh);
    };
    const bool c32 = cand_v.scalar_type() == at::kInt;
    if (vp == nullptr) {
      if (c32) launch(dm_bwd_kernel<T, W, int, false>, int());
      else launch(dm_bwd_kernel<T, W, int64_t, false>, int64_t());
    } else {
      if (c32) launch(dm_bwd_kernel<T, W, int, true>, int());
      else launch(dm_bwd_kernel<T, W, int64_t, true>, int64_t());
    }
  });
  C10_CUDA_CHECK(cudaGetLastError());
  return {dzz, dwp.sum(0).view({NH, G})};
}

std::vector<at::Tensor> dm_fwd(at::Tensor zz, at::Tensor vsel,
                               at::Tensor cand_v, at::Tensor w_out,
                               int64_t kc, int64_t k_out, int64_t m_core,
                               int64_t mh, bool key16) {
  return dm_fwd_impl(zz, vsel, cand_v, w_out, nullptr, kc, k_out, m_core,
                     mh, key16);
}

std::vector<at::Tensor> dm_bwd(at::Tensor zz, at::Tensor w_out,
                               at::Tensor osel, at::Tensor keep,
                               at::Tensor vsel, at::Tensor cand_v,
                               at::Tensor dval, int64_t mh) {
  return dm_bwd_impl(zz, w_out, nullptr, osel, keep, vsel, cand_v, dval,
                     mh);
}

// with a value map vmt [m_core, n_h] int32 (sigma_h(i) at [i, h])
std::vector<at::Tensor> dm_fwd_vm(at::Tensor zz, at::Tensor vsel,
                                  at::Tensor cand_v, at::Tensor w_out,
                                  at::Tensor vmt, int64_t kc, int64_t k_out,
                                  int64_t m_core, int64_t mh, bool key16) {
  return dm_fwd_impl(zz, vsel, cand_v, w_out, &vmt, kc, k_out, m_core, mh,
                     key16);
}

std::vector<at::Tensor> dm_bwd_vm(at::Tensor zz, at::Tensor w_out,
                                  at::Tensor vmt, at::Tensor osel,
                                  at::Tensor keep, at::Tensor vsel,
                                  at::Tensor cand_v, at::Tensor dval,
                                  int64_t mh) {
  return dm_bwd_impl(zz, w_out, &vmt, osel, keep, vsel, cand_v, dval, mh);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("dm_fwd", &dm_fwd, "decode_mix forward");
  m.def("dm_bwd", &dm_bwd, "decode_mix backward");
  m.def("dm_fwd_vm", &dm_fwd_vm, "decode_mix forward through a value map");
  m.def("dm_bwd_vm", &dm_bwd_vm, "decode_mix backward through a value map");
}

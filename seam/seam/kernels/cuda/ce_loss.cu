// Mean cross-entropy on the logits as the unembedding GEMM leaves them
// (bf16 or fp32), forward and backward as one kernel each.
//
// The torch path (F.cross_entropy(logits.float(), targets)) copies the
// [tokens, vocab] logits to fp32 (1.65 GB at 8,192 tokens x 50,304), takes
// log_softmax of the copy, and on the way back writes an fp32 gradient of
// the same size before casting it to the logits' dtype: 3.3 ms of GPU time
// per micro-batch and 3.3 GB of transients. Here:
//
//   ce_fwd  one block per token: max over the row, sum of exp(x - max),
//           lse = max + log(sum); loss_n = lse - x[target] (0 for an
//           ignored target). All in fp32 from the stored logits.
//   ce_bwd  one block per token: d x_v = go_v - exp(x_v - lse) * sgo with
//           go_v = -g / n_valid at the target and 0 elsewhere, sgo their
//           sum over the row (torch's log_softmax backward, term by term),
//           rounded to the logits' dtype.
//
// EXACTNESS: the row sums are taken in this kernel's order (256 strided
// partial sums, then a tree), torch's in its own, and exp(x - lse) stands
// for torch's exp((x - max) - log(sum)): the loss and the fp32 gradient
// equal torch's at fp32 rounding, not bit for bit. With bf16 logits the
// gradient is the fp32 value rounded to nearest-even, as torch's cast: an
// fp32-rounding difference that straddles a bf16 rounding boundary moves
// that element by one bf16 step (tests/test_ce_loss.py bounds both).
// Deterministic: no atomics, fixed order.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

namespace {

__device__ __forceinline__ float to_f(float x) { return x; }
__device__ __forceinline__ float to_f(__nv_bfloat16 x) {
  return __bfloat162float(x);
}
__device__ __forceinline__ void put(float* p, float v) { *p = v; }
__device__ __forceinline__ void put(__nv_bfloat16* p, float v) {
  *p = __float2bfloat16(v);                 // round to nearest, ties to even
}

constexpr int CT = 256;

template <typename T>
__global__ __launch_bounds__(CT) void ce_fwd_kernel(
    const T* __restrict__ logits,       // [N, V]
    const long* __restrict__ tgt,       // [N]
    float* __restrict__ loss,           // [N]
    float* __restrict__ lse,            // [N]
    long V, long ignore) {
  __shared__ float s_r[CT];
  const long n = blockIdx.x;
  const int t = threadIdx.x;
  const T* row = logits + n * V;
  float m = -INFINITY;
  for (long v = t; v < V; v += CT) m = fmaxf(m, to_f(row[v]));
  s_r[t] = m;
  __syncthreads();
  for (int s = CT / 2; s > 0; s >>= 1) {
    if (t < s) s_r[t] = fmaxf(s_r[t], s_r[t + s]);
    __syncthreads();
  }
  const float M = s_r[0];
  __syncthreads();
  float acc = 0.0f;
  for (long v = t; v < V; v += CT) acc += expf(to_f(row[v]) - M);
  s_r[t] = acc;
  __syncthreads();
  for (int s = CT / 2; s > 0; s >>= 1) {
    if (t < s) s_r[t] += s_r[t + s];
    __syncthreads();
  }
  if (t == 0) {
    const float l = M + logf(s_r[0]);
    lse[n] = l;
    const long tg = tgt[n];
    // a target outside the vocabulary (torch raises a device assert):
    // NaN, never an out-of-bounds read
    loss[n] = tg == ignore ? 0.0f
              : (tg < 0 || tg >= V) ? NAN : l - to_f(row[tg]);
  }
}

template <typename T>
__global__ __launch_bounds__(CT) void ce_bwd_kernel(
    const T* __restrict__ logits,       // [N, V]
    const long* __restrict__ tgt,       // [N]
    const float* __restrict__ lse,      // [N]
    const float* __restrict__ g,        // [1] d loss
    const float* __restrict__ nvalid,   // [1] targets that are not ignored
    T* __restrict__ out,                // [N, V]
    long V, long ignore) {
  const long n = blockIdx.x;
  const int t = threadIdx.x;
  const T* row = logits + n * V;
  T* o = out + n * V;
  const long tg = tgt[n];
  const float l = lse[n];
  // the row's upstream gradient: -g / n_valid at the target, 0 elsewhere
  const float sgo = tg == ignore ? 0.0f : -__fdiv_rn(g[0], nvalid[0]);
  for (long v = t; v < V; v += CT) {
    const float p = expf(to_f(row[v]) - l);
    const float go = v == tg ? sgo : 0.0f;
    put(o + v, __fsub_rn(go, __fmul_rn(p, sgo)));
  }
}

void chk(const at::Tensor& t, at::ScalarType st, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == st,
              name, ": expected a contiguous CUDA tensor of the right dtype");
}

}  // namespace

// loss_n, lse: [N] fp32, written
void ce_fwd(at::Tensor logits, at::Tensor targets, at::Tensor loss,
            at::Tensor lse, int64_t ignore) {
  TORCH_CHECK(logits.is_cuda() && logits.is_contiguous()
              && logits.dim() == 2, "logits: a contiguous CUDA [N, V]");
  chk(targets, at::kLong, "targets");
  chk(loss, at::kFloat, "loss");
  chk(lse, at::kFloat, "lse");
  const long N = logits.size(0), V = logits.size(1);
  TORCH_CHECK(targets.numel() == N && loss.numel() == N && lse.numel() == N
              && V > 0, "ce_fwd shapes");
  if (N == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (logits.scalar_type() == at::kBFloat16)
    ce_fwd_kernel<__nv_bfloat16><<<(unsigned)N, CT, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
        targets.data_ptr<long>(), loss.data_ptr<float>(),
        lse.data_ptr<float>(), V, (long)ignore);
  else if (logits.scalar_type() == at::kFloat)
    ce_fwd_kernel<float><<<(unsigned)N, CT, 0, stream>>>(
        logits.data_ptr<float>(), targets.data_ptr<long>(),
        loss.data_ptr<float>(), lse.data_ptr<float>(), V, (long)ignore);
  else
    TORCH_CHECK(false, "ce_fwd: logits must be bf16 or fp32");
  C10_CUDA_CHECK(cudaGetLastError());
}

// g, nvalid: one fp32 element each; out: logits' shape and dtype, written
void ce_bwd(at::Tensor logits, at::Tensor targets, at::Tensor lse,
            at::Tensor g, at::Tensor nvalid, at::Tensor out,
            int64_t ignore) {
  TORCH_CHECK(logits.is_cuda() && logits.is_contiguous()
              && logits.dim() == 2, "logits: a contiguous CUDA [N, V]");
  chk(targets, at::kLong, "targets");
  chk(lse, at::kFloat, "lse");
  chk(g, at::kFloat, "g");
  chk(nvalid, at::kFloat, "nvalid");
  chk(out, logits.scalar_type(), "out");
  const long N = logits.size(0), V = logits.size(1);
  TORCH_CHECK(targets.numel() == N && lse.numel() == N && g.numel() == 1
              && nvalid.numel() == 1 && out.sizes() == logits.sizes(),
              "ce_bwd shapes");
  if (N == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  if (logits.scalar_type() == at::kBFloat16)
    ce_bwd_kernel<__nv_bfloat16><<<(unsigned)N, CT, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
        targets.data_ptr<long>(), lse.data_ptr<float>(),
        g.data_ptr<float>(), nvalid.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), V, (long)ignore);
  else if (logits.scalar_type() == at::kFloat)
    ce_bwd_kernel<float><<<(unsigned)N, CT, 0, stream>>>(
        logits.data_ptr<float>(), targets.data_ptr<long>(),
        lse.data_ptr<float>(), g.data_ptr<float>(),
        nvalid.data_ptr<float>(), out.data_ptr<float>(), V, (long)ignore);
  else
    TORCH_CHECK(false, "ce_bwd: logits must be bf16 or fp32");
  C10_CUDA_CHECK(cudaGetLastError());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("ce_fwd", &ce_fwd, "per-token cross-entropy and log-sum-exp");
  m.def("ce_bwd", &ce_bwd, "d logits of the mean cross-entropy");
}

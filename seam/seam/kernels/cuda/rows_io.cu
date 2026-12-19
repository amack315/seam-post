// The same rows of up to 64 tables in one launch (seam/kernels/rows_io.py):
//   rows_cat:  out[l * nr + r] = tables[l][rows[r]]   (torch.cat of the
//              tables' row gathers)
//   rows_put:  tables[l][rows[r]] = src[l * nr + r]  (the per-table
//              index_put write-backs; rows distinct)
// Plain copies of whole rows, in units of the widest power of two (up to 16
// bytes) dividing the row's byte width: the same bytes as the torch ops.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

namespace {

constexpr int RIO_MAXT = 64;
struct RioPtrs {
  char* p[RIO_MAXT];
};

template <typename U, bool PUT>
__global__ void rows_kernel(RioPtrs tabs, const long* __restrict__ rows,
                            char* __restrict__ flat, long nr, long upr,
                            long total) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const long u = i % upr;
  const long lr = i / upr;               // l * nr + r
  const long r = lr % nr;
  const int l = int(lr / nr);
  U* tab = reinterpret_cast<U*>(tabs.p[l]) + rows[r] * upr + u;
  U* f = reinterpret_cast<U*>(flat) + lr * upr + u;
  if (PUT) *tab = *f;
  else *f = *tab;
}

template <bool PUT>
void launch(const std::vector<at::Tensor>& tabs, const at::Tensor& rows,
            at::Tensor& flat) {
  const long L = (long)tabs.size();
  const long nr = rows.numel();
  if (L == 0 || nr == 0) return;
  TORCH_CHECK(L <= RIO_MAXT, "rows_io: at most 64 tables");
  const long rb = tabs[0].numel() / tabs[0].size(0) * tabs[0].element_size();
  RioPtrs P;
  for (long l = 0; l < L; l++) P.p[l] = static_cast<char*>(tabs[l].data_ptr());
  int w = 16;
  auto misal = [&](int ww) {
    if (rb % ww) return true;
    if (reinterpret_cast<uintptr_t>(flat.data_ptr()) % ww) return true;
    for (long l = 0; l < L; l++)
      if (reinterpret_cast<uintptr_t>(P.p[l]) % ww) return true;
    return false;
  };
  while (w > 1 && misal(w)) w >>= 1;
  const long upr = rb / w, total = L * nr * upr;
  const unsigned nb = (unsigned)((total + 255) / 256);
  auto st = at::cuda::getCurrentCUDAStream();
  const long* rp = rows.data_ptr<long>();
  char* fp = static_cast<char*>(flat.data_ptr());
#define RIO_GO(U)                                                           \
  rows_kernel<U, PUT><<<nb, 256, 0, st>>>(P, rp, fp, nr, upr, total)
  if (w == 16) RIO_GO(int4);
  else if (w == 8) RIO_GO(long long);
  else if (w == 4) RIO_GO(int);
  else if (w == 2) RIO_GO(short);
  else RIO_GO(char);
#undef RIO_GO
  C10_CUDA_CHECK(cudaGetLastError());
}

void check(const std::vector<at::Tensor>& tabs, const at::Tensor& rows,
           const at::Tensor& flat) {
  TORCH_CHECK(rows.is_cuda() && rows.dtype() == at::kLong &&
              rows.is_contiguous() && rows.dim() == 1);
  TORCH_CHECK(!tabs.empty());
  for (const auto& t : tabs) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.dim() >= 1,
                "rows_io: CUDA contiguous tables");
    TORCH_CHECK(t.dtype() == tabs[0].dtype() &&
                    t.sizes().slice(1) == tabs[0].sizes().slice(1),
                "rows_io: tables of one dtype and row shape");
  }
  TORCH_CHECK(flat.is_contiguous() && flat.dtype() == tabs[0].dtype() &&
                  flat.size(0) == (long)tabs.size() * rows.numel() &&
                  flat.sizes().slice(1) == tabs[0].sizes().slice(1),
              "rows_io: flat is [tables * rows, *row]");
}

// zero_at: for k < K, tables[sr[k] / nr][rows[sr[k] % nr], col[sr[k]]] = 0
// (fp32 tables [m, D]; the (row, col) pairs distinct)
__global__ void zero_at_kernel(RioPtrs tabs, const long* __restrict__ rows,
                               const long* __restrict__ sr,
                               const long* __restrict__ col, long K, long nr,
                               int D) {
  const long k = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= K) return;
  const long s = sr[k];
  const int l = int(s / nr);
  float* t = reinterpret_cast<float*>(tabs.p[l]);
  t[rows[s % nr] * D + col[s]] = 0.0f;
}

}  // namespace

void rows_zero_at(std::vector<at::Tensor> tabs, at::Tensor rows,
                  at::Tensor sr, at::Tensor col) {
  TORCH_CHECK(!tabs.empty() && tabs.size() <= RIO_MAXT);
  for (const auto& t : tabs)
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.dim() == 2 &&
                t.dtype() == at::kFloat && t.size(1) == tabs[0].size(1),
                "rows_zero_at: fp32 [m, D] tables");
  for (const auto* x : {&rows, &sr, &col})
    TORCH_CHECK(x->is_cuda() && x->dtype() == at::kLong &&
                x->is_contiguous() && x->dim() == 1);
  const long K = sr.numel();
  if (K == 0) return;
  RioPtrs P;
  for (size_t l = 0; l < tabs.size(); l++)
    P.p[l] = static_cast<char*>(tabs[l].data_ptr());
  zero_at_kernel<<<(unsigned)((K + 255) / 256), 256, 0,
                   at::cuda::getCurrentCUDAStream()>>>(
      P, rows.data_ptr<long>(), sr.data_ptr<long>(), col.data_ptr<long>(),
      K, rows.numel(), (int)tabs[0].size(1));
  C10_CUDA_CHECK(cudaGetLastError());
}

void rows_cat(std::vector<at::Tensor> tabs, at::Tensor rows,
              at::Tensor out) {
  check(tabs, rows, out);
  launch<false>(tabs, rows, out);
}

void rows_put(std::vector<at::Tensor> tabs, at::Tensor rows,
              at::Tensor src) {
  check(tabs, rows, src);
  launch<true>(tabs, rows, src);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rows_cat", &rows_cat, "out[l * nr + r] = tables[l][rows[r]]");
  m.def("rows_put", &rows_put, "tables[l][rows[r]] = src[l * nr + r]");
  m.def("rows_zero_at", &rows_zero_at,
        "tables[s / nr][rows[s % nr], col[s]] = 0 for s in sr");
}

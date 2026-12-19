// The block's halving-tree sum in shared memory,
//     for (s = T / 2; s > 0; s >>= 1) {
//       if (t < s) red[t] += red[t + s];
//       __syncthreads();
//     }
// (log2(T) barriers), computed BIT FOR BIT in two barriers: the
// levels s >= 32 add red[l + 32 j] + red[l + 32 (j + h)] for the same pairs,
// held in warp 0's registers; the levels s < 32 are the same pairs again
// through __shfl_down (lane l adds lane l + s). IEEE addition is
// commutative, the pairing and the order of the levels are the tree's, so
// the total is the tree's total to the bit. red is NOT updated (the tree
// left its partial sums and the total in red[0 ..]; callers use the return
// value).
//
// Call it with red[0 .. T) written by the block (it starts with the barrier
// that publishes them); it returns the total to every thread.
// -DTREE_SUM_LOOP builds the loop instead (the reference for tests and
// benches).
#pragma once

template <int T>
__device__ __forceinline__ float tree_sum_exact(float* red) {
  static_assert(T >= 32 && T <= 1024 && (T & (T - 1)) == 0,
                "tree_sum_exact: T a power of two in [32, 1024]");
  constexpr int J = T / 32;
  // the total goes out through its own word: red is only read before the
  // last barrier, so the caller may rewrite red as soon as this returns,
  // and a second call cannot overwrite the word before every thread has
  // read the first total (it writes only after its own first barrier)
  __shared__ float tree_tot;
#ifdef TREE_SUM_LOOP                  // the loop itself (bench / test reference)
  __syncthreads();
  for (int s = T / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float tot = red[0];
  __syncthreads();
  return tot;
#endif
  __syncthreads();
  if (threadIdx.x < 32) {
    float a[J];
#pragma unroll
    for (int j = 0; j < J; j++) a[j] = red[threadIdx.x + 32 * j];
#pragma unroll
    for (int h = J / 2; h >= 1; h >>= 1) {
#pragma unroll
      for (int j = 0; j < h; j++) a[j] = a[j] + a[j + h];
    }
    float v = a[0];
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1)
      v = v + __shfl_down_sync(0xffffffffu, v, o);
    if (threadIdx.x == 0) tree_tot = v;
  }
  __syncthreads();
  return tree_tot;
}

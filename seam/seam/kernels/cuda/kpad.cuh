// Blocks-per-SM diagnostic (bench builds only). -DKPAD=bytes
// launches a kernel with that much extra (unused) dynamic shared memory, so
// fewer of its blocks fit an SM; -DKPAD_REPORT prints, once per kernel,
// the blocks per SM the launch allows (cudaOccupancyMaxActiveBlocksPer-
// Multiprocessor). If a kernel's time follows 1 / blocks, it is latency-
// bound and a smaller footprint pays; if not, it is issue- or memory-bound.
// Without the macros kpad() returns the launch's own bytes and does nothing.
#pragma once
#include <cstdio>
#include <cuda_runtime.h>

#ifndef KPAD
#define KPAD 0
#endif

template <typename Kern>
inline size_t kpad(Kern kernel, int threads, size_t dyn, const char* name) {
#if KPAD > 0 || defined(KPAD_REPORT)
  const size_t d = dyn + KPAD;
  cudaFuncAttributes fa;
  cudaFuncGetAttributes(&fa, kernel);
  if ((size_t)fa.maxDynamicSharedSizeBytes < d)
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         int(d));
#ifdef KPAD_REPORT
  static bool once = false;
  if (!once) {
    int b = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kernel, threads, d);
    printf("[kpad] %s: %d blocks/SM (threads %d, regs %d, static %zu B, "
           "dynamic %zu B)\n", name, b, threads, fa.numRegs,
           (size_t)fa.sharedSizeBytes, d);
    fflush(stdout);
    once = true;
  }
#endif
  return d;
#else
  (void)kernel; (void)threads; (void)name;
  return dyn;
#endif
}

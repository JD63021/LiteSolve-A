// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "common.hpp"
// All 32 lanes take part in every row, including short rows. The OpenMP
// replay can execute the same lane products and pairwise summation order.
#ifdef __CUDACC__
#define WARP_ROWS(i, n)                                                        \
  for (int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32; i < (n);          \
       i += gridDim.x * (blockDim.x / 32))
DEV bool leader() { return threadIdx.x % 32 == 0; }
#else
#define WARP_ROWS(i, n) FOR(i, n)
DEV bool leader() { return true; }
#endif
template <class Product> DEV float sumWarp(Product part) {
#ifdef __CUDACC__
  float x = part(threadIdx.x % 32);
  for (int k = 16; k; k >>= 1)
    x += __shfl_down_sync(0xffffffff, x, k);
  return x;
#else
  float x[32];
  for (int i = 0; i < 32; i++)
    x[i] = part(i);
  for (int k = 16; k; k >>= 1)
    for (int i = 0; i < k; i++)
      x[i] += x[i + k];
  return x[0];
#endif
}
DEV float laneProduct(Row row, const float *a, const float *x, int i,
                      int lane) {
  float sum = 0;
  for (int k = row.start[i] + lane; k < row.start[i + 1]; k += 32)
    sum += a[k] * x[row.col[k]];
  return sum;
}
KERNEL void coupledRows(Mesh m, State s, const float *x, float *y,
                        const float *r, int n) {
  if (!s.h->active)
    return;
  WARP_ROWS(i, n) {
    float v = sumWarp([&](int lane) {
      if (i >= m.n) {
        if (lane >= 16)
          return 0.f;
        int l = 16 * (i - m.n) + lane;
        return m.bf[l] * x[m.id[l]];
      }
      float z = laneProduct(m.A, s.a, x, i, lane);
      for (int k = m.ind[i] + lane; k < m.ind[i + 1]; k += 32) {
        int l = m.perm[k];
        z += m.bf[l] * x[m.n + l / 16];
      }
      return z;
    });
    if (leader())
      y[i] = r ? r[i] - v : v;
  }
}
KERNEL void pressureSmooth(Level a, float omega) {
  if (!a.h->active)
    return;
  WARP_ROWS(i, a.n) {
    float ax = sumWarp(
        [&](int lane) { return laneProduct(a.row, a.a, a.x, i, lane); });
    if (leader())
      a.r[i] = a.x[i] + omega * a.inv[i] * (a.b[i] - ax);
  }
}
KERNEL void pressureRestrict(Level a, float *f) {
  if (!a.h->active)
    return;
  WARP_ROWS(i, a.nc) {
    float sum = sumWarp([&](int lane) {
      float v = 0;
      for (int k = a.off[i]; k < a.off[i + 1]; k++) {
        int j = a.list[k];
        if (!lane)
          v += a.b[j];
        v -= laneProduct(a.row, a.a, a.x, j, lane);
      }
      return v;
    });
    if (leader())
      f[i] = sum;
  }
}
#undef WARP_ROWS

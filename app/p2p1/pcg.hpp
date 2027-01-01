// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "simple.hpp"
#include "stages.hpp"
#include <vector>
// Apply rows in difference form to retain the pressure reference supplied
// by the natural outlet on stretched grids.
template <class T = Inner> DEV T action(Level a, int i, R *x) {
  T v = x[i], s = v * T(a.balance[i]);
  for (int j = a.row.start[i]; j < a.row.start[i + 1]; j++)
    s += a.a[j] * (T(x[a.row.col[j]]) - v);
  return s;
}
KERNEL void smooth(Level a, bool post) {
  if (!a.h->active)
    return;
  FOR(i, a.n) {
    if (!post)
      a.x[i] = a.b[i] * a.inv[i];
    else
      a.r[i] = a.x[i] + a.inv[i] * (a.b[i] - action(a, i, a.x));
  }
}
KERNEL void restrictResidual(Level a, Level b) {
  if (!a.h->active)
    return;
  FOR(I, b.n) {
    Inner sum = 0;
    for (int j = a.off[I]; j < a.off[I + 1]; j++) {
      int i = a.list[j];
      sum += a.b[i] - action(a, i, a.x);
    }
    b.b[I] = sum;
  }
}
KERNEL void prolong(Level a, Level b) {
  if (!a.h->active)
    return;
  FOR(i, a.n) a.x[i] += b.r[a.group[i]];
}
KERNEL void coarseSolve(Level a) {
  if (!a.h->active)
    return;
  FOR(i, a.n) {
    Inner s = 0;
    for (int j = 0; j < a.n; j++)
#ifdef FP32_INNER
      s += a.leaf32[j * a.n + i] * a.b[j];
#else
      s += a.coarse[j * a.n + i] * a.b[j];
#endif
    a.r[i] = s;
  }
}
inline void vcycle(std::vector<Level> &L) {
  for (int i = 0; i < int(L.size()) - 1; i++) {
    auto a = L[i];
    RUN(smooth, a.n, a, false);
    RUN(restrictResidual, L[i + 1].n, a, L[i + 1]);
  }
  auto b = L.back();
  RUN(coarseSolve, b.n, b);
  for (int i = int(L.size()) - 2; i >= 0; i--) {
    auto a = L[i];
    RUN(prolong, a.n, a, L[i + 1]);
    RUN(smooth, a.n, a, true);
  }
}
// Reduce with one global FP64 add per block, including for the dot products
// in PCG. The OpenMP backend executes the same recurrence.
KERNEL void reduce(Mesh m, Level a, int mode) {
  auto h = m.h;
  if (mode > 0 && mode < 4 && !h->active)
    return;
  D sum = 0;
#ifdef __CUDACC__
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < m.n;
       i += gridDim.x * blockDim.x) {
#else
#pragma omp parallel for reduction(+ : sum)
  for (int i = 0; i < m.n; i++) {
#endif
    if (mode == 1)
      sum += D(m.r[i]) * a.r[i];
    else if (mode == 2) {
      R z = action(a, i, m.d);
      m.ad[i] = z;
      sum += D(z) * m.d[i];
    } else if (mode == 4) {
      D x = m.rhs[i] - action<D>(a, i, m.dp);
      sum += x * x;
    } else {
      if (mode == 3) {
        m.dp[i] += Inner(h->alpha) * m.d[i];
        m.r[i] -= Inner(h->alpha) * m.ad[i];
      }
      sum += D(m.r[i]) * m.r[i];
    }
  }
#ifdef __CUDACC__
  SHARED D partial[4];
  int lane = threadIdx.x & 31;
  for (int j = 16; j; j /= 2)
    sum += __shfl_down_sync(0xffffffff, sum, j);
  if (!lane)
    partial[threadIdx.x / 32] = sum;
  SYNC;
  if (!threadIdx.x)
    atomicAdd(&h->beta, partial[0] + partial[1] + partial[2] + partial[3]);
#else
  h->beta += sum;
#endif
}
KERNEL void scalar(Control *h, int mode, R tol) {
  if (mode > 0 && mode < 4 && !h->active)
    return;
  D s = h->beta;
  h->beta = 0;
  if (!std::isfinite(s)) {
    fail(h, 7);
    h->active = 0;
    return;
  }
  if (mode == 0) {
    h->norm = s;
    h->active = s > 0;
    h->rho = 0;
    h->count = 0;
  }
  if (mode == 1) {
    h->alpha = h->count ? s / h->rho : 0;
    h->rho = s;
  }
  if (mode == 2)
    h->alpha = h->rho / s;
  if ((mode == 1 || mode == 2) && !(s > 0)) {
    fail(h, 8);
    h->active = 0;
  }
  if (mode == 3) {
    h->count++;
    h->active = s > tol * tol * h->norm;
  }
  if (mode == 4)
    h->rel = h->norm > 0 ? sqrt(s / h->norm) : 0;
}
KERNEL void direction(Mesh m, Level a) {
  if (!m.h->active)
    return;
  FOR(i, m.n)
  m.d[i] = a.r[i] + (m.h->count ? Inner(m.h->alpha) * m.d[i] : Inner(0));
}
inline void pressure(Mesh m, std::vector<Level> &L, int cap,
                     const Profile &prof) {
  auto a = L.front();
  RUN(schur, m.n, m, a);
  prof.mark(SCHUR);
  for (size_t i = 0; i < L.size(); i++) {
    if (i) {
      RUN(galerkin, L[i].n, L[i - 1], L[i]);
    }
    RUN(finalizeRows, L[i].n, L[i]);
  }
  BLOCK(factorLeaf, 1, L.back());
  prof.mark(HIERARCHY);
  auto dotProduct = [&](int mode) {
    RUN(reduce, m.n, m, a, mode);
    ONCE(scalar, m.h, mode, m.rtol);
  };
  dotProduct(0);
  for (int it = 0; it < cap; it++) {
#ifndef __CUDACC__
    if (!m.h->active)
      break;
#endif
    vcycle(L);
    dotProduct(1);
    RUN(direction, m.n, m, a);
    dotProduct(2);
    dotProduct(3);
  }
  dotProduct(4);
}

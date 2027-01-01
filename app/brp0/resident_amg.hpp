// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "common.hpp"

// NodalS BR aggregation AMG. P has one unit entry in every row.
// Only the graph, aggregate labels and transpose lists are mesh data.
// A single thread owns each strict lower row and its transpose entries.
// No atomics or element-slot tables are needed for numerical values.
KERNEL void freeze(Mesh m, State s) {
  if (s.h->halt)
    return;
  FOR(j, m.n) s.d[j] = s.w[j];
}
DEV void clearRow(Level a, int i) {
  for (int p = a.row.start[i]; p < a.row.start[i + 1] && a.row.col[p] < i; p++)
    a.a[p] = 0;
}
DEV void mirrorLower(Level a, int i, double sum) {
  a.balance[i] = sum;
  for (int p = a.row.start[i]; p < a.row.start[i + 1] && a.row.col[p] < i; p++)
    a.a[slot(a.row, a.row.col[p], i)] = a.a[p];
}
// Preserve the action on constants when coarsening the almost-null pressure
// mode in a long pipe. Accumulate S*1 separately in FP64, then restore the
// diagonal after rounding the off-diagonal entries to FP32.
DEV double diagonalFromSum(Level a, int i) {
  double d = a.balance[i];
  for (int p = a.row.start[i]; p < a.row.start[i + 1]; p++)
    if (a.row.col[p] != i)
      d -= double(a.a[p]);
  return d;
}
KERNEL void finalizeRows(Level a) {
  if (a.h->halt)
    return;
  FOR(i, a.n) {
    double d = diagonalFromSum(a, i);
    a.a[slot(a.row, i, i)] = float(d);
    a.inv[i] = float(1. / d);
    if (!(d > 0 && d < 1.e300)) {
#ifdef __CUDACC__
      atomicExch(&a.h->error, 1);
#else
#pragma omp atomic write
      a.h->error = 1;
#endif
    }
  }
}
KERNEL void schurValues(Mesh m, State s, Level a) {
  if (s.h->halt)
    return;
  FOR(i, m.t) {
    clearRow(a, i);
    double sum = 0;
    for (int l = 16 * i; l < 16 * i + 16; l++) {
      if (m.b[l] == 0)
        continue;
      int v = m.id[l];
      double w = m.b[l] * s.d[v], t = 0;
      for (int k = m.ind[v]; k < m.ind[v + 1]; k++) {
        int b = m.perm[k], j = b / 16;
        double z = m.b[b];
        t += z;
        if (j < i && z != 0)
          a.a[slot(a.row, i, j)] += float(w * z);
      }
      sum += t * w;
    }
    mirrorLower(a, i, sum);
  }
}
KERNEL void galerkin(Level a, Level b) {
  if (a.h->halt)
    return;
  FOR(I, b.n) {
    clearRow(b, I);
    double sum = 0;
    for (int k = a.off[I]; k < a.off[I + 1]; k++) {
      int i = a.list[k];
      sum += a.balance[i];
      for (int l = a.row.start[i]; l < a.row.start[i + 1]; l++) {
        int J = a.group[a.row.col[l]];
        if (J < I)
          b.a[slot(b.row, I, J)] += a.a[l];
      }
    }
    mirrorLower(b, I, sum);
  }
}
// One block factors the symmetric leaf in FP64. Solve one identity column
// per thread. Store the inverse by column for the device coarse application.
KERNEL void factorLeaf(Level a) {
  if (a.h->halt || a.h->error)
    return;
  int n = a.n;
  double *L = a.factor;
  LANES(i, n) {
    for (int j = 0; j < n; j++)
      L[i * n + j] = 0;
    for (int t = a.row.start[i]; t < a.row.start[i + 1]; t++) {
      int j = a.row.col[t];
      L[i * n + j] = j == i ? diagonalFromSum(a, i) : double(a.a[t]);
    }
  }
  SYNC;
  for (int j = 0; j < n; j++) {
    LANES(lane, 1) {
      double d = L[j * n + j];
      for (int k = 0; k < j; k++)
        d -= L[j * n + k] * L[j * n + k];
      if (!(d > 0 && d < 1.e300)) {
        a.h->error = 2;
        d = 1;
      }
      L[j * n + j] = sqrt(d);
    }
    SYNC;
    LANES(i, n) if (i > j) {
      double v = L[i * n + j];
      for (int k = 0; k < j; k++)
        v -= L[i * n + k] * L[j * n + k];
      L[i * n + j] = v / L[j * n + j];
    }
    SYNC;
  }
  LANES(j, n) {
    for (int i = 0; i < n; i++) {
      double x = double(i == j);
      for (int k = 0; k < i; k++)
        x -= L[i * n + k] * a.coarse[j * n + k];
      a.coarse[j * n + i] = x / L[i * n + i];
    }
    for (int i = n - 1; i >= 0; i--) {
      double x = a.coarse[j * n + i];
      for (int k = i + 1; k < n; k++)
        x -= L[k * n + i] * a.coarse[j * n + k];
      a.coarse[j * n + i] = x / L[i * n + i];
      a.leaf[j * n + i] = float(a.coarse[j * n + i]);
    }
  }
}
inline void refresh(const Params &p) {
  RUN(freeze, p.m.n, p.m, p.s);
  RUN(schurValues, p.m.t, p.m, p.s, p.level[0]);
  for (int i = 0; i < p.nl; i++) {
    if (i) {
      RUN(galerkin, p.level[i].n, p.level[i - 1], p.level[i]);
    }
    RUN(finalizeRows, p.level[i].n, p.level[i]);
  }
  BLOCK(factorLeaf, 1, p.level[p.nl - 1]);
}

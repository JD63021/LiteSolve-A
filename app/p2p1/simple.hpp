// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "mg.hpp"
DEV Mat product(Mat a, Mat b) {
  Mat c{};
#pragma unroll
  for (int i = 0; i < 9; i++)
    for (int k = 0; k < 3; k++)
      c.x[i] += a.x[3 * (i / 3) + k] * b.x[3 * k + i % 3];
  return c;
}
template <class T> DEV Vec<T> mv(Mat a, Vec<T> v) {
  Vec<T> b{};
#pragma unroll
  for (int d = 0; d < 9; d++)
    b[d / 3] += a.x[d] * v[d % 3];
  return b;
}
DEV Mat inverse(Mat a, Control *h, bool spd) {
  Mat b;
#pragma unroll
  for (int i = 0; i < 9; i++) {
    int r = i % 3, c = i / 3, r1 = (r + 1) % 3, r2 = (r + 2) % 3,
        c1 = (c + 1) % 3, c2 = (c + 2) % 3;
    b.x[i] = a.x[3 * r1 + c1] * a.x[3 * r2 + c2] -
             a.x[3 * r2 + c1] * a.x[3 * r1 + c2];
  }
  R d = a.x[0] * b.x[0] + a.x[1] * b.x[3] + a.x[2] * b.x[6];
  if (!(fabsf(d) > 0) || (spd && !(d > 0 && a.x[0] > 0 && b.x[8] > 0)))
    fail(h, 6);
  for (int i = 0; i < 9; i++)
    b.x[i] /= d;
  return b;
}
KERNEL void invert(Mesh m) {
  FOR(i, m.nv) {
    if (m.fixed[i]) {
      m.raw[i] = {};
      m.Q[i] = {};
      continue;
    }
    Mat P = m.P[i], a = m.a[slot(m.A, i, i)];
    for (int k = 0; k < 9; k += 4)
      a.x[k] += m.sh[i];
    R s = (fabsf(a.x[0]) + fabsf(a.x[4]) + fabsf(a.x[8])) / 3;
    a = product(P, product(a, P));
    for (int k = 0; k < 9; k++)
      a.x[k] += s * ((k % 4 == 0) - P.x[k]);
    Mat sym;
    for (int k = 0; k < 9; k++)
      sym.x[k] = .5f * (a.x[k] + a.x[3 * (k % 3) + k / 3]);
    m.raw[i] = product(P, product(inverse(a, m.h, false), P));
    m.Q[i] = product(P, product(inverse(sym, m.h, true), P));
  }
}
// Multicolour 3x3 forward GS. Rows of a colour have disjoint updates.
KERNEL void predict(Mesh m, int first, int n, bool norm) {
  FOR(k, n) {
    int i = norm ? k : m.order[first + k];
    if (m.fixed[i])
      continue;
#ifdef FP32_INNER
    // Solve A du = -(A u0 + G p) using the already evaluated incoming
    // residual. The FP64 state stays immutable until SIMPLE correction.
    if (!norm) {
      V residual = m.momentum[i];
      for (int j = m.A.start[i]; j < m.A.start[i + 1]; j++) {
        V v = mv(m.a[j], m.du[m.A.col[j]]);
        for (int q = 0; q < 3; q++)
          residual[q] -= v[q];
      }
      V v = mv(m.raw[i], residual);
      for (int q = 0; q < 3; q++)
        m.du[i][q] += m.damp * v[q];
      continue;
    }
#endif
    W r = m.traction ? m.traction[i] : W{};
    for (int j = m.A.start[i]; j < m.A.start[i + 1]; j++) {
      W a = mv(m.a[j], m.u[m.A.col[j]]);
      for (int q = 0; q < 3; q++)
        r[q] -= a[q];
    }
    for (int j = m.B.start[i]; j < m.B.start[i + 1]; j++) {
      W b = m.B0[j];
      D p = m.p[m.B.col[j]];
      for (int q = 0; q < 3; q++)
        r[q] -= (b[q] + (m.supg ? m.gs[j][q] : 0)) * p;
    }
    if (norm) {
#ifdef FP32_INNER
      m.du[i] = {};
      m.momentum[i] = cast(r);
#endif
      W v = mv(m.P[i], r);
      record(m.h, 0, i, v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    } else {
      W v = mv(m.raw[i], r);
      for (int q = 0; q < 3; q++)
        m.u[i][q] += m.damp * v[q];
    }
  }
}
KERNEL void continuity(Mesh m, bool norm) {
  FOR(i, m.n) {
    D x = 0;
    for (int j = m.Bt.start[i]; j < m.Bt.start[i + 1]; j++) {
      int k = m.perm[j];
      W u = m.u[m.Bt.col[j]], v = m.B0[k];
#ifdef FP32_INNER
      if (!norm)
        for (int d = 0; d < 3; d++)
          u[d] += m.du[m.Bt.col[j]][d];
#endif
      for (int q = 0; q < 3; q++)
        x += (v[q] + (m.pspg ? m.ds[k][q] : 0)) * u[q];
    }
    if (m.pspg)
      for (int j = m.C.start[i]; j < m.C.start[i + 1]; j++)
        x -= m.c[j] * m.p[m.C.col[j]];
    if (norm)
      record(m.h, 1, i, x * x);
    else {
      m.dp[i] = 0;
      m.r[i] = m.rhs[i] = x;
    }
  }
}
KERNEL void correct(Mesh m) {
  FOR(i, m.nv) {
    if (i < m.n)
      m.p[i] += D(m.flow) * m.alpha * m.dp[i];
    if (m.fixed[i])
      continue;
    Vec<Inner> r{};
    for (int j = m.B.start[i]; j < m.B.start[i + 1]; j++) {
      W v = m.B0[j];
      R x = m.dp[m.B.col[j]];
      for (int q = 0; q < 3; q++)
        r[q] += x * Inner(v[q]);
    }
    auto a = mv(m.Q[i], r);
    for (int q = 0; q < 3; q++) {
#ifdef FP32_INNER
      m.u[i][q] += m.flow * (m.du[i][q] - m.alpha * a[q]);
#else
      D x = m.u0[i][q];
      m.u[i][q] = x + m.flow * (m.u[i][q] - x - m.alpha * a[q]);
#endif
    }
  }
}
// Positive pressure preconditioner C + B^T Q B, with unstabilized B.
// SUPG/PSPG affect the two equation residuals separately.
KERNEL void schur(Mesh m, Level a) {
  FOR(i, m.n) {
    clearRow(a, i);
    D sum = 0;
    if (m.pspg)
      for (int p = m.C.start[i]; p < m.C.start[i + 1]; p++) {
        int j = m.C.col[p];
        if (j < i)
          a.a[slot(a.row, i, j)] = m.c[p];
      }
    for (int p = m.Bt.start[i]; p < m.Bt.start[i + 1]; p++) {
      int v = m.Bt.col[p];
      if (m.fixed[v])
        continue;
      W w = mv(m.Q[v], m.B0[m.perm[p]]);
      for (int k = m.B.start[v]; k < m.B.start[v + 1]; k++) {
        int j = m.B.col[k];
        W b = m.B0[k];
        D x = w[0] * b[0] + w[1] * b[1] + w[2] * b[2];
        sum += x;
        if (j < i)
          a.a[slot(a.row, i, j)] += R(x);
      }
    }
    mirrorLower(a, i, sum);
  }
}

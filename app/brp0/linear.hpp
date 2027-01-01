// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "common.hpp"
#include "warp.hpp"
#include <chrono>

template <typename T> DEV double bt(Mesh m, const T *p, int j) {
  double s = 0;
  for (int k = m.ind[j]; k < m.ind[j + 1]; k++) {
    int l = m.perm[k];
    s += m.b[l] * p[l / 16];
  }
  return s;
}
DEV float btf(Mesh m, const float *p, int j) {
  float s = 0;
  for (int k = m.ind[j]; k < m.ind[j + 1]; k++) {
    int l = m.perm[k];
    s += m.bf[l] * p[l / 16];
  }
  return s;
}
DEV float bx(Mesh m, int e, const float *x, const float *d = nullptr) {
  float v = 0;
  for (int l = 16 * e; l < 16 * e + 16; l++) {
    int j = m.id[l];
    v += m.bf[l] * x[j] * (d ? d[j] : 1.f);
  }
  return v;
}
DEV float mul(Row A, const float *a, int i, const float *x) {
  float v = 0;
  for (int k = A.start[i]; k < A.start[i + 1]; k++)
    v += a[k] * x[A.col[k]];
  return v;
}
KERNEL void residual(Mesh m, State s) {
  if (s.h->halt)
    return;
  FOR(i, m.n + m.t) {
    if (i < m.n) {
      if (m.fixed[i]) {
        s.a[slot(m.A, i, i)] = 1;
        s.res[i] = 0;
        s.w[i] = 1;
      } else {
        s.res[i] = (m.load ? m.load[i] : 0.) - s.res[i] - bt(m, s.u + m.n, i);
        s.w[i] = 1.f / fmaxf(fabsf(s.a[slot(m.A, i, i)]), 1.e-9f);
      }
    } else {
      int e = i - m.n;
      double val = m.b0[e];
      for (int k = 16 * e; k < 16 * e + 16; k++) {
        int l = m.id[k];
        val += m.b[k] * s.u[l];
      }
      s.res[i] = -val;
    }
  }
}
KERNEL void diagonal(Mesh m, State s) {
  if (s.h->halt)
    return;
  FOR(e, m.t) {
    float v = 0;
    for (int k = 16 * e; k < 16 * e + 16; k++) {
      float h = m.bf[k];
      v += h * h * s.w[m.id[k]];
    }
    s.kappa[e] = .72f / v;
  }
}
// Exact patch pressure for diagonal velocity blocks. Partition-of-unity
// averaging of patch velocity follows by a single B^T gather.
KERNEL void patchp(Mesh m, State s, const float *r, float *z) {
  if (!s.h->active)
    return;
  FOR(e, m.t) z[m.n + e] = s.kappa[e] * (bx(m, e, r, s.w) - r[m.n + e]);
}
KERNEL void patchu(Mesh m, State s, const float *r, float *z) {
  if (!s.h->active)
    return;
  FOR(i, m.n)
  z[i] = s.w[i] *
         (.72f * r[i] - btf(m, z + m.n, i) / float(m.ind[i + 1] - m.ind[i]));
}
KERNEL void op(Mesh m, State s, const float *x, float *y, const float *r) {
  if (!s.h->active)
    return;
  FOR(i, m.n + m.t) {
    float v =
        i < m.n ? mul(m.A, s.a, i, x) + btf(m, x + m.n, i) : bx(m, i - m.n, x);
    y[i] = r ? r[i] - v : v;
  }
}
inline void apply(const Params &q, const float *x, float *y, const float *r,
                  bool velocityOnly = false) {
  int n = q.m.n + (velocityOnly ? 0 : q.m.t);
  if (q.warp) {
    RUN(coupledRows, std::min(n, 4096) * 32, q.m, q.s, x, y, r, n);
    return;
  }
  RUN(op, n, q.m, q.s, x, y, r);
}
KERNEL void schurRhs(Mesh m, State s, const float *r, float *y) {
  if (!s.h->active)
    return;
  FOR(e, m.t) y[e] = bx(m, e, r, s.d) - r[m.n + e];
}
KERNEL void correct(Mesh m, State s, const float *p, const float *r, float *z) {
  if (!s.h->active)
    return;
  FOR(i, m.n + m.t) {
    if (i < m.n)
      z[i] += s.d[i] * (r[i] - btf(m, p, i));
    else
      z[i] += p[i - m.n];
  }
}
KERNEL void smooth(Level a, const float *x, float *y, float omega, bool start) {
  if (!a.h->active)
    return;
  FOR(i, a.n) {
    float v = start ? 0 : mul(a.row, a.a, i, x);
    y[i] = (start ? 0 : x[i]) + omega * a.inv[i] * (a.b[i] - v);
  }
}
KERNEL void restrictR(Level a, float *f) {
  if (!a.h->active)
    return;
  FOR(i, a.nc) {
    float v = 0;
    for (int k = a.off[i]; k < a.off[i + 1]; k++) {
      int j = a.list[k];
      v += a.b[j] - mul(a.row, a.a, j, a.x);
    }
    f[i] = v;
  }
}
KERNEL void prolong(Level a, const float *x) {
  if (!a.h->active)
    return;
  FOR(i, a.n) a.x[i] += x[a.group[i]];
}
KERNEL void coarse(Level a) {
  if (!a.h->active)
    return;
  FOR(i, a.n) {
    float v = 0;
    for (int k = 0; k < a.n; k++)
      v += a.leaf[k * a.n + i] * a.b[k];
    a.x[i] = v;
  }
}
inline void cycle(const Params &q, int l = 0) {
  Level a = q.level[l];
  if (l + 1 == q.nl) {
    RUN(coarse, a.n, a);
    return;
  }
  for (int pass = 0; pass < 2; pass++) {
    for (int k = 0; k < q.sweeps; k++) {
      bool start = pass == 0 && k == 0;
      if (q.warp && !start && a.n >= 4096) {
        RUN(pressureSmooth, std::min(4096, a.n) * 32, a, float(q.omega));
      } else {
        RUN(smooth, a.n, a, a.x, a.r, float(q.omega), start);
      }
      std::swap(a.x, a.r);
    }
    if (pass == 0) {
      if (q.warp && a.n >= 4096) {
        RUN(pressureRestrict, std::min(4096, a.nc) * 32, a, q.level[l + 1].b);
      } else {
        RUN(restrictR, a.nc, a, q.level[l + 1].b);
      }
      cycle(q, l + 1);
      RUN(prolong, a.n, a, q.level[l + 1].x);
    }
  }
}
KERNEL void dampVelocity(Mesh m, State s, float *z, float damping) {
  if (!s.h->active)
    return;
  FOR(i, m.n) z[i] += damping * s.w[i] * s.work[i];
}
// Optional graph markers. Each marker follows the preceding kernels on the
// same stream. No timestamps or data are sent to the host during an update.
// The profiling build uses the device-wide timer, so successive markers may
// execute on different SMs. Inactive Krylov columns are not charged as work.
KERNEL void stamp(State s, int part) {
  FOR(i, 1) {
    unsigned long long now;
#ifdef __CUDACC__
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
#else
    now = std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now().time_since_epoch())
              .count();
#endif
    auto *t = s.timers;
    if (part < 0) {
      t[0] = s.h->active ? now : 0;
      continue;
    }
    if (t[0] && !s.h->halt && now >= t[0]) {
      t[1 + 5 * s.h->step + part] += now - t[0];
      t[0] = now;
    }
  }
}
inline void marker(State s, int code) {
  if (s.timers) {
    RUN(stamp, 1, s, code);
  }
}
inline void pre(const Params &q, const float *r, float *z) {
  const Mesh m = q.m;
  State s = q.s;
  marker(s, -1);
  RUN(patchp, m.t, m, s, r, z);
  RUN(patchu, m.n, m, s, r, z);
  apply(q, z, s.work, r);
  RUN(schurRhs, m.t, m, s, s.work, q.level[0].b);
  marker(s, 0);
  cycle(q);
  marker(s, 1);
  RUN(correct, m.n + m.t, m, s, q.level[0].x, s.work, z);
  if (q.post > 0) {
    apply(q, z, s.work, r, true);
    RUN(dampVelocity, m.n, m, s, z, q.post);
  }
}
// Grid-stride reduction. Partial sums and Krylov decisions remain on device.
#ifdef __CUDACC__
DEV void reduce(double v, double *out) {
  __shared__ double parts[4];
  int t = threadIdx.x;
  for (int j = 16; j; j >>= 1)
    v += __shfl_down_sync(0xffffffff, v, j);
  if (!(t % 32))
    parts[t / 32] = v;
  __syncthreads();
  if (t == 0)
    atomicAdd(out, (parts[0] + parts[1]) + (parts[2] + parts[3]));
  __syncthreads();
}
#define REDUCE(i, n, expr, y)                                                  \
  {                                                                            \
    double zzz = 0.;                                                           \
    FOR(i, n) zzz += double(expr);                                             \
    reduce(zzz, y);                                                            \
  }
#else
#define REDUCE(i, n, expr, y)                                                  \
  {                                                                            \
    double zzz = 0;                                                            \
    for (int i = 0; i < (n); i++)                                              \
      zzz += double(expr);                                                     \
    *(y) += zzz;                                                               \
  }
#endif
// The long vector pass uses FP32 multiply-adds. Only the block partials
// accumulate into FP64. Both orthogonalization passes remain enabled.
KERNEL void moments(int n, const float *V, const float *w, int count,
                    double *out, Control *h) {
  if (!h->active)
    return;
  for (int j = 0; j < count; j++) {
#ifdef __CUDACC__
    float partial = 0;
    FOR(i, n) partial += V[n * j + i] * w[i];
    reduce(double(partial), out + j);
#else
    REDUCE(i, n, V[n * j + i] * w[i], out + j)
#endif
  }
}
KERNEL void projection(int n, const float *V, float *w, int count,
                       const double *h, Control *ctl) {
  if (!ctl->active)
    return;
  FOR(i, n) {
    float x = w[i];
    for (int j = 0; j < count; j++)
      x -= float(h[j]) * V[n * j + i];
    w[i] = x;
  }
}
KERNEL void normR(Mesh m, State s) {
  if (s.h->halt)
    return;
  REDUCE(i, m.n, s.res[i] * s.res[i], s.sum);
  REDUCE(i, m.t, s.res[m.n + i] * s.res[m.n + i], s.sum + 1);
}
// Six alternating multi-color sweeps are used for each scalar.
KERNEL void scalarInit(Mesh m, State s) {
  if (s.h->halt)
    return;
  FOR(i, 2 * m.v) {
    s.st[i] = i < m.v ? R(s.k[i])
                      : (m.mask[i - m.v] == 2 ? R(exp(-double(s.f[i + m.v])))
                                              : R(s.tau[i - m.v]));
  }
}
KERNEL void scalarSweep(Mesh m, State s, const int *nodes, int count) {
  if (s.h->halt)
    return;
  FOR(j, 2 * count) {
    int l = j / count, i = nodes[j % count], k = i + l * m.v;
    if (m.mask[i] != 1 && !(l && m.mask[i] == 2)) {
      R y = s.f[k], diag = 0;
      for (int a = m.C.start[i]; a < m.C.start[i + 1]; a++) {
        int col = m.C.col[a];
        R v = s.c[a + l * m.nsc];
        if (col == i)
          diag = v;
        else
          y -= v * s.st[l * m.v + col];
      }
      s.st[k] = rmax(y / diag, l ? R(m.tauFloor) : R(1e-10));
    }
  }
}
DEV double sq64(double x) { return x * x; }
KERNEL void scalarNorm(Mesh m, State s) {
  if (s.h->halt)
    return;
  for (int mode = 0; mode < 2; mode++) {
    const double *x = mode ? s.tau : s.k;
    REDUCE(i, m.v, sq64(double(s.st[mode * m.v + i]) - x[i]),
           s.sum + 2 + 2 * mode)
    REDUCE(i, m.v, sq64(x[i]), s.sum + 3 + 2 * mode)
  }
}
KERNEL void scalarCommit(Mesh m, State s, double a) {
  if (s.h->halt)
    return;
  FOR(i, m.v) {
    if (m.mask[i] == 1)
      continue;
    s.k[i] += a * (double(s.st[i]) - s.k[i]);
    s.tau[i] += a * (double(s.st[m.v + i]) - s.tau[i]);
  }
}

// Restarted flexible GMRES. A fixed launch schedule allows graph replay.
// The device guards inactive columns and unused restarts, including AMG.
// Only single-thread kernels change active between parallel operations.
KERNEL void startBasis(State s, bool first, double tol) {
  FOR(t, 1) {
    Control *h = s.h;
    h->active = 0;
    if (h->halt || h->error || (!first && !h->again))
      continue;
    h->again = 0;
    h->count = 0;
    h->beta = sqrt(s.sum[0] + s.sum[1]);
    if (first) {
      h->total = 0;
      h->reference = h->beta;
    }
    h->rel = h->beta < 1e-25 ? 0 : h->beta / h->reference;
    if (h->rel <= tol)
      continue;
    h->g[0] = h->beta;
    h->active = 1;
  }
}
KERNEL void normalize(int n, State s) {
  if (!s.h->active)
    return;
  FOR(i, n) s.v[i] = float(s.res[i] / s.h->beta);
}
KERNEL void scaleBasis(int n, float *w, Control *h) {
  if (!h->active)
    return;
  FOR(i, n) w[i] *= float(h->invnorm);
}
KERNEL void rotateBasis(State s, int k, double tol) {
  FOR(tid, 1) {
    Control *h = s.h;
    if (!h->active)
      continue;
    auto &H = h->H;
    for (int j = 0; j <= k; j++)
      H[j][k] = s.sum[j] + s.sum[k + 1 + j];
    double wn = sqrt(s.sum[2 * k + 2]);
    for (int j = 0; j < k; j++) {
      double a = H[j][k], b = H[j + 1][k];
      H[j][k] = h->cs[j] * a + h->sn[j] * b;
      H[j + 1][k] = -h->sn[j] * a + h->cs[j] * b;
    }
    double den = hypot(H[k][k], wn);
    if (!(den > 0 && den < 1.e300)) {
      h->error = 3;
      h->active = 0;
      continue;
    }
    h->cs[k] = H[k][k] / den;
    h->sn[k] = wn / den;
    H[k][k] = den;
    h->g[k + 1] = -h->sn[k] * h->g[k];
    h->g[k] *= h->cs[k];
    h->count = k + 1;
    h->total++;
    h->rel = fabs(h->g[k + 1]) / h->reference;
    h->active = (h->rel > tol && wn >= 1.e-15);
    if (h->active)
      h->invnorm = 1 / wn;
  }
}
KERNEL void triangular(Control *h, bool last, double tol) {
  FOR(t, 1) {
    h->active = 0;
    if (h->halt || h->error || !h->count)
      continue;
    for (int j = h->count - 1; j >= 0; j--) {
      double x = h->g[j];
      for (int i = j + 1; i < h->count; i++)
        x -= h->H[j][i] * h->coeff[i];
      h->coeff[j] = x / h->H[j][j];
    }
    h->again = !last && h->rel > tol;
    h->active = 1;
  }
}
KERNEL void update(int n, State s, double relax) {
  if (!s.h->active)
    return;
  FOR(i, n) {
    float x = 0;
    for (int j = 0; j < s.h->count; j++)
      x += s.z[j * n + i] * float(s.h->coeff[j]);
    s.u[i] += relax * x;
    if (s.delta)
      s.delta[i] += x;
    if (s.h->again)
      s.work[i] = float(x);
  }
}
KERNEL void endBlock(Control *h) {
  FOR(t, 1) {
    h->count = 0;
    h->active = h->again && !h->halt && !h->error;
  }
}
KERNEL void restartNorm(int n, State s) {
  if (!s.h->active)
    return;
  FOR(i, n) s.res[i] -= double(s.v[i]);
  REDUCE(i, n, s.res[i] * s.res[i], s.sum);
}
// Optional independent linear check on the *unrelaxed* accumulated
// correction, including all restarts. This work is included in the timings.
KERNEL void saveRhs(State s, int n) {
  if (s.h->halt)
    return;
  FOR(i, n) {
    s.original[i] = float(s.res[i]);
    s.delta[i] = 0;
  }
}
KERNEL void verifyGate(Control *h) {
  FOR(i, 1) h->active = !h->halt && !h->error;
}
KERNEL void checkNorm(Mesh m, State s) {
  if (!s.h->active)
    return;
  REDUCE(i, m.n, sq64(s.work[i]), s.sum);
  REDUCE(i, m.t, sq64(s.work[m.n + i]), s.sum + 1);
}
inline void fgmres(const Params &q) {
  State s = q.s;
  Mesh m = q.m;
  int n = m.n + m.t;
  if (q.verify) {
    RUN(saveRhs, n, s, n);
  }
  for (int pass = 0; pass <= q.restarts; pass++) {
    bool last = pass == q.restarts;
    RUN(startBasis, 1, s, pass == 0, q.inner);
    RUN(normalize, n, n, s);
    for (int k = 0; k < q.cap; k++) {
      float *v = s.v + k * n, *w = v + n, *z = s.z + k * n;
      pre(q, v, z);
      marker(s, 2);
      apply(q, z, w, nullptr);
      marker(s, 3);
      zero(s.sum, sizeof(double) * (2 * k + 3));
      for (int j = 0; j < 2; j++) {
        double *a = s.sum + j * (k + 1);
        RUN(moments, n, n, s.v, w, k + 1, a, s.h);
        RUN(projection, n, n, s.v, w, k + 1, a, s.h);
      }
      RUN(moments, n, n, w, w, 1, s.sum + 2 * (k + 1), s.h);
      RUN(rotateBasis, 1, s, k, q.inner);
      if (k + 1 < q.cap) {
        RUN(scaleBasis, n, n, w, s.h);
      }
      marker(s, 4);
    }
    RUN(triangular, 1, s.h, last, q.inner);
    RUN(update, n, n, s, q.relax);
    RUN(endBlock, 1, s.h);
    if (!last) {
      apply(q, s.work, s.v, nullptr);
      zero(s.sum, 2 * sizeof(double));
      RUN(restartNorm, n, n, s);
    }
  }
  if (q.verify) {
    RUN(verifyGate, 1, s.h);
    apply(q, s.delta, s.work, s.original);
    zero(s.sum, 2 * sizeof(double));
    RUN(checkNorm, m.n, m, s);
  }
}

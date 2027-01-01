// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define DEV __device__ inline
#define KERNEL __global__
#define SHARED __shared__
#define ONCE(fn, ...) fn<<<1, 1, 0, stream>>>(__VA_ARGS__)
#define SYNC __syncthreads()
#define LANES(i, n) for (int i = threadIdx.x; i < (n); i += blockDim.x)
#define FOR(i, n)                                                              \
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < (n);                 \
       i += gridDim.x * blockDim.x)
// A bounded grid makes device-side early exit cheap, also for large meshes.
inline thread_local cudaStream_t stream = nullptr;
#define RUN(fn, n, ...)                                                        \
  fn<<<std::min(1024, ((n) + 127) / 128), 128, 0, stream>>>(__VA_ARGS__)
#define BLOCK(fn, n, ...)                                                      \
  fn<<<std::min(8192, (n)), 128, 0, stream>>>(__VA_ARGS__)
#define BLOCKS(i, n) for (int i = blockIdx.x; i < (n); i += gridDim.x)
inline void chk(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(e));
}
inline void zero(void *p, size_t len) {
  chk(cudaMemsetAsync(p, 0, len, stream));
}
#else
#include <omp.h>
#define DEV inline
#define KERNEL
#define SHARED
#define ONCE(fn, ...) fn(__VA_ARGS__)
#define SYNC ((void)0)
#define LANES(i, n) for (int i = 0; i < (n); i++)
#define FOR(i, n)                                                              \
  _Pragma("omp parallel for schedule(static)") for (int i = 0; i < (n); i++)
#define RUN(fn, n, ...) fn(__VA_ARGS__)
#define BLOCK(fn, n, ...) fn(__VA_ARGS__)
#define BLOCKS(i, n)                                                           \
  _Pragma("omp parallel for schedule(static)") for (int i = 0; i < (n); i++)
inline void zero(void *p, size_t len) { memset(p, 0, len); }
template <class T> inline void atomicAdd(T *p, T v) {
#pragma omp atomic update
  *p += v;
}
#endif
using R = float;
using D = double;
#ifdef FP32_INNER
using Inner = float;
#else
using Inner = double;
#endif
template <class T> struct Vec {
  T x[3];
#ifdef __CUDACC__
  __host__ __device__
#endif
      T &operator[](int i) {
    return x[i];
  }
};
using V = Vec<R>;
using W = Vec<D>;
struct Mat {
  R x[9];
};
struct Row {
  int *start, *col;
};
struct Control {
  int error, active, count, step;
  double norm, rho, alpha, beta, rel, sums[8];
  double bins[8][128];
};
struct Level {
  int n, nc;
  Row row;
  float *a, *inv;
  int *group, *off, *list;
  float *b, *x, *r;
  double *coarse, *balance, *factor;
#ifdef FP32_INNER
  float *leaf32;
#endif
  Control *h;
};
struct Rule {
  R l[4], w;
};
struct Geo {
  V g[4];
  R vol, metric[9], m2, g2;
};
struct Face {
  int l, mid[3];
  V n;
  R area, y;
};
struct Mesh {
  int ne, nv, n, na, nb, nc, q14;
  R nu, gd, supg, pspg, ci, shift, damp, alpha, flow, relax, rtol;
  int *conn, *off, *wall, *inlet, *fixed, *order, *scalarorder;
  Geo *geo;
  Face *face;
  Rule *rule;
  R *dist, *mass;
  Mat *P;
  Row A, B, C, Bt;
  int *perm;
  W *B0, *u, *traction;
  D tauFloor;
#ifdef FP32_INNER
  V *du, *momentum;
#else
  W *u0;
#endif
  Inner *y;
  D *p, *k, *tau, *nut, *history;
  Mat *a, *raw, *Q;
  V *gs, *ds;
  R *c, *sh;
  R *M, *load, *den, *num, *rhs, *dp, *r, *d, *ad;
  Control *h;
};
DEV int slot(Row a, int i, int j) {
  int l = a.start[i], h = a.start[i + 1];
  while (l < h) {
    int k = (l + h) >> 1;
    if (a.col[k] < j)
      l = k + 1;
    else
      h = k;
  }
  return l;
}
DEV R dot(V a, V b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
DEV V scale(V a, R b) { return {{a[0] * b, a[1] * b, a[2] * b}}; }
DEV V add(V a, V b) { return {{a[0] + b[0], a[1] + b[1], a[2] + b[2]}}; }
DEV V cast(W a) { return {{R(a[0]), R(a[1]), R(a[2])}}; }
DEV void fail(Control *h, int n) {
#ifdef __CUDACC__
  atomicCAS(&h->error, 0, n);
#else
#pragma omp critical
  {
    if (!h->error)
      h->error = n;
  }
#endif
}
DEV int endA(int i) { return i == 4 || i == 7 ? 0 : i == 5 || i == 8 ? 1 : 2; }
DEV int endB(int i) { return i == 4 ? 1 : i == 5 ? 2 : i == 6 ? 0 : 3; }
DEV int corner(int l, int i) { return i + (i >= l); }
DEV R metric(Geo &g, V w) {
  R m = 0;
#pragma unroll
  for (int a = 0; a < 3; a++)
    for (int b = 0; b < 3; b++)
      m += g.metric[3 * a + b] * w[a] * w[b];
  return fmaxf(m, 0.f);
}
DEV V amplitude(Face f, V *u) {
  V sum = add(add(u[f.mid[0]], u[f.mid[1]]), u[f.mid[2]]);
  return scale(f.n, (-20.f / 27) * dot(f.n, sum));
}
DEV bool belongs(Face f, int i) {
  return i == f.mid[0] || i == f.mid[1] || i == f.mid[2];
}
DEV void fetch(Mesh m, int e, Geo &g, V *u, Face *F, R *nut) {
  LANES(a, 1) g = m.geo[e];
  LANES(i, 10) u[i] = cast(m.u[m.conn[10 * e + i]]);
  LANES(i, 4) nut[i] = m.nut[m.conn[10 * e + i]];
  int nf = m.off[e + 1] - m.off[e];
  SYNC;
  LANES(i, nf) {
    F[i] = m.face[m.off[e] + i];
    u[10 + i] = amplitude(F[i], u);
  }
  SYNC;
}
struct Shape {
  R v;
  V g;
};
DEV Shape shape(Geo &g, Face *F, int i, Rule &q) {
  auto l = q.l;
  if (i < 4)
    return {l[i] * (2 * l[i] - 1), scale(g.g[i], 4 * l[i] - 1)};
  if (i < 10) {
    int a = endA(i), b = endB(i);
    return {4 * l[a] * l[b],
            add(scale(g.g[a], 4 * l[b]), scale(g.g[b], 4 * l[a]))};
  }
  int o = F[i - 10].l, a = corner(o, 0), b = corner(o, 1), c = corner(o, 2);
  return {27 * l[a] * l[b] * l[c], add(scale(g.g[a], 27 * l[b] * l[c]),
                                       add(scale(g.g[b], 27 * l[a] * l[c]),
                                           scale(g.g[c], 27 * l[a] * l[b])))};
}

// Stripe diagnostic atomic additions. Only one block per statistic reduces
// the bins, independently of the number of velocity and pressure nodes.
DEV void record(Control *h, int key, int i, D v) {
  atomicAdd(&h->bins[key][i & 127], v);
}
KERNEL void fold(Control *h) {
  BLOCKS(key, 8) {
    SHARED D r[128];
    LANES(i, 128) r[i] = h->bins[key][i];
    SYNC;
    for (int s = 64; s; s >>= 1) {
      LANES(i, s) r[i] += r[i + s];
      SYNC;
    }
    LANES(i, 1) h->sums[key] = r[0];
    SYNC;
  }
}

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
#ifdef AUDIT64
using R = double;
#else
using R = float;
#endif
constexpr int MAXK = 8, MAXL = 16;
constexpr int NRED = 10;
struct Row {
  int *start;
  int *col;
};
struct Control {
  int halt, error, step, projected, active, count, total, again;
  double initial, beta, reference, rel, invnorm;
  double H[MAXK + 1][MAXK], g[MAXK + 1], cs[MAXK], sn[MAXK], coeff[MAXK];
};
struct Level {
  int n, nc;
  Row row;
  float *a, *inv;
  int *group, *off, *list;
  float *b, *x, *r;
  double *coarse, *balance, *factor;
  Control *h;
  float *leaf;
};
struct Mesh {
  int t, v, n, refreshFirst, nnz, nsc, nw;
  double nu, gd, sd, pseudo, tauFloor;
  int *id, *ind, *perm, *wall, *wf, *nodes;
  unsigned char *fixed, *mask;
  R *geometry, *dir, *dist, *quad, *mom, *bcwall;
  double *b, *b0, *load;
  float *bf;
  Row A, C;
};
struct State {
  double *u, *k, *tau, *res, *wall, *sum;
  float *a, *w, *d, *v, *z, *work, *kappa;
  R *c, *f, *st, *tmp;
  Control *h;
  double *history;
  float *original, *delta;
  unsigned long long *timers;
};
struct Params {
  Mesh m;
  State s;
  Level level[MAXL];
  int nl, cap, sweeps, restarts;
  double relax, srelax, inner, omega, tol, area;
  int steps, bench, project, warp, verify;
  float post;
};
DEV int slot(Row r, int i, int j) {
  int lo = r.start[i], hi = r.start[i + 1];
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    if (r.col[mid] < j)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}
DEV int shape(int i) { return i < 12 ? i / 3 : i - 8; }
struct Vec {
  R x, y, z;
  DEV R operator[](int d) const { return d == 0 ? x : (d == 1 ? y : z); }
  DEV Vec operator+(Vec b) const { return {x + b.x, y + b.y, z + b.z}; }
  DEV Vec operator-(Vec b) const { return {x - b.x, y - b.y, z - b.z}; }
  DEV Vec operator*(R k) const { return {x * k, y * k, z * k}; }
};
DEV R dot(Vec a, Vec b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
DEV Vec vec(R *p) { return {p[0], p[1], p[2]}; }
DEV R sq(R a) { return a * a; }
DEV R rmax(R a, R b) { return a > b ? a : b; }
DEV R rmin(R a, R b) { return a < b ? a : b; }
DEV R ab(R a) { return a < 0 ? -a : a; }
DEV R rt(R a) {
#ifdef AUDIT64
  return sqrt(a);
#else
  return sqrtf(a);
#endif
}
DEV R th(R a) {
#ifdef AUDIT64
  return tanh(a);
#else
  return tanhf(a);
#endif
}

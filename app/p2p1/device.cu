// SPDX-License-Identifier: GPL-3.0-or-later
#include "assembly.hpp"
#include "pcg.hpp"
#include "sst.hpp"
#include <chrono>
#include <cstddef>
#include <map>
#include <string>
using std::string;
struct Array {
  const char *name;
  void *data;
  size_t bytes;
};
struct Arena {
  std::map<string, Array> input;
  std::vector<void *> allocated;
  size_t bytes = 0;
  ~Arena() {
    for (auto p : allocated) {
#ifdef __CUDACC__
      cudaFree(p);
#else
      free(p);
#endif
    }
  }
  template <class T> T *alloc(size_t n, const void *data = nullptr) {
    size_t size = n * sizeof(T);
    T *p = nullptr;
    bytes += size;
#ifdef __CUDACC__
    chk(cudaMalloc(&p, size));
    allocated.push_back(p);
    if (data)
      chk(cudaMemcpy(p, data, size, cudaMemcpyHostToDevice));
    else
      zero(p, size);
#else
    p = (T *)calloc(n, sizeof(T));
    if (!p)
      throw std::bad_alloc();
    allocated.push_back(p);
    if (data)
      memcpy(p, data, size);
#endif
    return p;
  }
  template <class T> T *put(string name, size_t n) {
    auto a = input.at(name);
    if (n * sizeof(T) != a.bytes)
      throw std::runtime_error("input size mismatch: " + name);
    return alloc<T>(n, a.data);
  }
  template <class T> void get(string name, T *p) {
    auto a = input.at(name);
#ifdef __CUDACC__
    chk(cudaMemcpy(a.data, p, a.bytes, cudaMemcpyDeviceToHost));
#else
    memcpy(a.data, p, a.bytes);
#endif
  }
  Row row(string name, int n, int nnz) {
    return {put<int>(name + "row", n + 1), put<int>(name + "col", nnz)};
  }
};
void copyField(void *dest, const void *src, size_t len) {
#ifdef __CUDACC__
  chk(cudaMemcpyAsync(dest, src, len, cudaMemcpyDeviceToDevice, stream));
#else
  memcpy(dest, src, len);
#endif
}
KERNEL void finish(Mesh m) {
  auto h = m.h;
  D *out = m.history + 8 * h->step++;
  out[0] = sqrt(h->sums[0]);
  out[1] = sqrt(h->sums[1]);
  for (int k = 0; k < 2; k++)
    out[k + 2] = sqrt(h->sums[2 + 2 * k] / fmax(1.e-60, h->sums[3 + 2 * k]));
  out[4] = h->count;
  out[5] = h->rel;
  out[6] = h->sums[6];
  out[7] = h->sums[7];
  for (int j = 0; j < 8; j++)
    if (!std::isfinite(out[j]))
      fail(h, 9);
}
inline void resetProjection(Mesh m) {
  zero(m.num, m.n * sizeof(R));
  zero(m.den, m.n * sizeof(R));
}
inline void viscosity(Mesh m, R relax) {
  resetProjection(m);
  BLOCK(transport, m.ne, m, 2);
  RUN(project, m.n, m, relax);
}
inline void flowMatrix(Mesh m, bool updateTau = true, Profile prof = {}) {
  zero(m.a, m.na * sizeof(Mat));
  zero(m.sh, m.nv * sizeof(R));
  if (m.supg)
    zero(m.gs, m.nb * sizeof(V));
  if (m.pspg) {
    zero(m.ds, m.nb * sizeof(V));
    zero(m.c, m.nc * sizeof(R));
  }
  resetProjection(m);
  prof.mark(CLEARED);
  if (m.pspg || m.supg) {
    BLOCK(assemble<true>, m.ne, m);
  } else {
    BLOCK(assemble<false>, m.ne, m);
  }
  prof.mark(MATRIX);
  if (updateTau) {
    RUN(wallTau, m.n, m);
  }
}
struct Solver {
  Mesh m{};
  Profile prof;
  std::vector<Level> L;
  int *vc, *sc, nvc, nsc, nsw, ks, ts, cap;
  void step() {
    prof.mark(START);
    zero(m.h->bins, sizeof(m.h->bins));
    flowMatrix(m, true, prof);
    RUN(invert, m.nv, m);
    prof.mark(INVERSED);
#ifndef FP32_INNER
    copyField(m.u0, m.u, m.nv * sizeof(W));
#endif
    RUN(predict, m.nv, m, 0, m.nv, true);
    RUN(continuity, m.n, m, true);
    prof.mark(RESIDUAL);
    for (int it = 0; it < nsw; it++)
      for (int c = 0; c < nvc; c++) {
        int n = vc[c + 1] - vc[c];
        RUN(predict, n, m, vc[c], n, false);
      }
    prof.mark(PREDICTED);
    RUN(continuity, m.n, m, false);
    prof.mark(RHS);
    pressure(m, L, cap, prof);
    prof.mark(PCG);
    RUN(correct, m.nv, m);
    prof.mark(CORRECTED);
    for (int mode = 0; mode < 2; mode++) {
      auto x = mode ? m.tau : m.k;
      zero(m.M, m.nc * sizeof(R));
      zero(m.load, m.n * sizeof(R));
      BLOCK(transport, m.ne, m, mode);
      prof.mark(mode ? TAU_MATRIX : K_MATRIX);
#ifdef FP32_INNER
      RUN(scalarResidual, m.n, m, x);
#else
      copyField(m.y, x, m.n * sizeof(D));
#endif
      for (int it = 0; it < (mode ? ts : ks); it++)
        for (int c = 0; c < nsc; c++) {
          int n = sc[c + 1] - sc[c];
          RUN(scalarSweep, n, m, mode, sc[c], n);
        }
      RUN(relaxScalar, m.n, m, mode, x);
      prof.mark(mode ? TAU_SOLVED : K_SOLVED);
    }
    viscosity(m, m.relax);
    prof.mark(VISCOSITY);
    BLOCK(fold, 8, m.h);
    ONCE(finish, m);
    prof.mark(END_STEP);
  }
};
#ifdef __CUDACC__
struct Graph {
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr;
  Graph() { chk(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
  ~Graph() {
    if (exec)
      cudaGraphExecDestroy(exec);
    if (graph)
      cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    stream = nullptr;
  }
  void capture(Solver &s) {
    chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    s.step();
    chk(cudaStreamEndCapture(stream, &graph));
    chk(cudaGetLastError());
    chk(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  }
};
#endif
extern "C" int solve(Array *args, int nargs, int gpu, int steps, int *dims,
                     double *cfg, double *timing, char *msg, int report,
                     int checkpoint, int vtu, int (*monitor)(int, int)) {
  try {
#ifdef __CUDACC__
    chk(cudaSetDevice(gpu));
    cudaDeviceProp prop;
    chk(cudaGetDeviceProperties(&prop, gpu));
    std::snprintf(msg, 512, "%s sm_%d%d", prop.name, prop.major, prop.minor);
    Graph graph;

#else
    std::snprintf(msg, 512, "OpenMP kernel replay (%d threads)",
                  omp_get_max_threads());
#endif
    Arena a;
    for (int i = 0; i < nargs; i++)
      a.input[args[i].name] = args[i];
    Solver s;
    auto &m = s.m;
    m.ne = dims[0];
    m.nv = dims[1];
    m.n = dims[2];
    m.na = dims[3];
    m.nb = dims[4];
    m.nc = dims[5];
    int nf = dims[6];
    s.nvc = dims[7];
    s.nsc = dims[8];
    s.nsw = dims[9];
    s.ks = dims[10];
    s.ts = dims[11];
    s.cap = dims[12];
    int nl = dims[13];
    m.nu = cfg[0];
    m.gd = cfg[1];
    m.supg = cfg[2];
    m.pspg = cfg[3];
    m.ci = cfg[4];
    m.shift = cfg[5];
    m.damp = cfg[6];
    m.alpha = cfg[7];
    m.flow = cfg[8];
    m.relax = cfg[9];
    m.rtol = cfg[10];
    m.tauFloor = cfg[11];
    if (a.input.count("traction"))
      m.traction = a.put<W>("traction", m.nv);
    m.h = a.alloc<Control>(1);
    m.A = a.row("A", m.nv, m.na);
    m.B = a.row("B", m.nv, m.nb);
    m.C = a.row("C", m.n, m.nc);
    m.Bt = a.row("T", m.n, m.nb);
    s.vc = (int *)a.input.at("vc").data;
    s.sc = (int *)a.input.at("sc").data;
#define IN(name, type, count) m.name = a.put<type>(#name, count)
#define TMP(name, type, count) m.name = a.alloc<type>(count)
    IN(conn, int, 10 * m.ne);
    IN(off, int, m.ne + 1);
    IN(wall, int, m.n);
    IN(inlet, int, m.n);
    IN(fixed, int, m.nv);
    IN(order, int, m.nv);
    IN(scalarorder, int, m.n);
    IN(geo, Geo, m.ne);
    IN(face, Face, nf);
    m.q14 = a.input.at("rule").bytes == 84 * sizeof(Rule);
    if (m.q14 && (m.supg || m.pspg))
      throw std::runtime_error("invalid Q14 mode");
    IN(rule, Rule, m.q14 ? 84 : 70);
    IN(dist, R, 24 * m.ne);
    IN(mass, R, 400);
    IN(P, Mat, m.nv);
    IN(perm, int, m.nb);
    IN(B0, W, m.nb);
    IN(u, W, m.nv);
    IN(p, D, m.n);
    IN(k, D, m.n);
    IN(tau, D, m.n);
#ifdef FP32_INNER
    TMP(du, V, m.nv);
    TMP(momentum, V, m.nv);
#else
    TMP(u0, W, m.nv);
#endif
    TMP(nut, D, m.n);
    TMP(y, Inner, m.n);
    TMP(history, D, 8 * steps);
    TMP(a, Mat, m.na);
    TMP(raw, Mat, m.nv);
    TMP(Q, Mat, m.nv);
    TMP(sh, R, m.nv);
    if (m.supg) {
      TMP(gs, V, m.nb);
    }
    if (m.pspg) {
      TMP(ds, V, m.nb);
      TMP(c, R, m.nc);
    }
    TMP(M, R, m.nc);
    TMP(load, R, m.n);
    TMP(num, R, m.n);
    TMP(den, R, m.n);
    TMP(rhs, R, m.n);
    TMP(dp, R, m.n);
    TMP(r, R, m.n);
    TMP(d, R, m.n);
    TMP(ad, R, m.n);
    for (int i = 0; i < nl; i++) {
      Level l{};
      l.n = dims[14 + 2 * i];
      l.h = m.h;
      string prefix = "L" + std::to_string(i);
      int n = l.n, nnz = dims[15 + 2 * i];
      l.row = a.row(prefix, n, nnz);
      l.a = a.alloc<R>(nnz);
      l.balance = a.alloc<D>(n);
      l.inv = a.alloc<R>(n);
      l.b = i ? a.alloc<R>(n) : m.r;
      l.r = a.alloc<R>(n);
      l.x = a.alloc<R>(n);
      if (i < nl - 1) {
        l.nc = dims[16 + 2 * i];
        l.group = a.put<int>(prefix + "g", n);
        l.off = a.put<int>(prefix + "off", l.nc + 1);
        l.list = a.put<int>(prefix + "list", n);
      } else {
        l.coarse = a.alloc<D>(n * n);
#ifdef FP32_INNER
        l.leaf32 = a.alloc<R>(n * n);
#endif
        l.factor = a.alloc<D>(n * n);
      }
      s.L.push_back(l);
    }
#ifdef __CUDACC__
    // Complete all setup transfers before consuming inputs on our nonblocking
    // stream.
    chk(cudaDeviceSynchronize());
#endif
    viscosity(m, 1);
#ifdef __CUDACC__
    chk(cudaStreamSynchronize(stream));
    graph.capture(s);
#endif
    auto start = std::chrono::steady_clock::now();
    // Keep one graph and one set of field buffers across all updates.
    // Only interval diagnostics and requested output cross the device boundary.
    auto fetch = [&] {
      a.get("u", m.u);
      a.get("p", m.p);
      a.get("k", m.k);
      a.get("tau", m.tau);
      a.get("nut", m.nut);
    };
    int previous = 0;
    double *history = static_cast<double *>(a.input.at("history").data);
    for (int i = 1; i <= steps; ++i) {
#ifdef __CUDACC__
      chk(cudaGraphLaunch(graph.exec, stream));
#else
      s.step();
#endif
      bool output = i % checkpoint == 0 || i % vtu == 0;
      if (i != 1 && i != steps && i % report && !output)
        continue;
      size_t bytes = 8 * size_t(i - previous) * sizeof(double);
      Control control{};
#ifdef __CUDACC__
      chk(cudaStreamSynchronize(stream));
      chk(cudaMemcpy(&control, m.h, offsetof(Control, norm),
                     cudaMemcpyDeviceToHost));
      chk(cudaMemcpy(history + 8 * previous, m.history + 8 * previous, bytes,
                     cudaMemcpyDeviceToHost));
#else
      control = *m.h;
      std::memcpy(history + 8 * previous, m.history + 8 * previous, bytes);
#endif
      if (control.error || control.step != i) {
        const char *why[] = {"update count mismatch",
                             "nonpositive Schur diagonal",
                             "coarse pressure factorization failed",
                             "eddy viscosity projection failed",
                             "nonpositive scalar diagonal",
                             "nonfinite k or tau update",
                             "singular or indefinite momentum predictor",
                             "nonfinite pressure norm",
                             "PCG breakdown",
                             "nonfinite residual"};
        string error = control.error >= 0 && control.error < 10
                           ? why[control.error]
                           : "numerical failure";
        throw std::runtime_error(
            error + " by update " + std::to_string(i) +
            (control.error == 1 || control.error == 6
                 ? ". Increase predictor_shift or reduce flow relaxation."
                 : ""));
      }
      previous = i;
      int status = monitor(i, 0);
      if (status < 0)
        throw std::runtime_error("Progress callback failed");
      if (status || i == steps) {
        steps = i;
        break;
      }
      if (output) {
        fetch();
        if (monitor(i, 1))
          throw std::runtime_error("Checkpoint callback failed");
      }
    }
    timing[4] = steps;
    timing[0] =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
            .count();
    timing[1] = a.bytes;
    // Re-evaluate nonlinear residuals on the returned state. Exclude this
    // independent check from the timed update loop.
    zero(m.h->bins, sizeof(m.h->bins));
    flowMatrix(m, false);
    RUN(predict, m.nv, m, 0, m.nv, true);
    RUN(continuity, m.n, m, true);
    BLOCK(fold, 8, m.h);
#ifdef __CUDACC__
    chk(cudaStreamSynchronize(stream));
#endif
    Control h{};
#ifdef __CUDACC__
    chk(cudaMemcpy(&h, m.h, sizeof(h), cudaMemcpyDeviceToHost));
#else
    h = *m.h;
#endif
    timing[2] = sqrt(h.sums[0]);
    timing[3] = sqrt(h.sums[1]);
    if (h.error || h.step != steps)
      throw std::runtime_error("numerical failure " + std::to_string(h.error) +
                               " at or before update " +
                               std::to_string(h.step));
    fetch();
    return 0;
  } catch (const std::exception &e) {
    std::snprintf(msg, 512, "%s", e.what());
    return 1;
  }
}

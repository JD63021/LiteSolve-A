// SPDX-License-Identifier: GPL-3.0-or-later
#include "assembly.hpp"
#include "linear.hpp"
#include "resident_amg.hpp"
#include <chrono>
#include <cstddef>
#include <vector>
static thread_local char err[1024];
#define API_BEGIN try {
#define API_END                                                                \
  }                                                                            \
  catch (const std::exception &e) {                                            \
    snprintf(err, sizeof(err), "%s", e.what());                                \
    return -1;                                                                 \
  }                                                                            \
  return 0;
extern "C" const char *message() { return err; }
extern "C" int initialize(int gpu, int threads, int size, int prec,
                          char *name) {
  API_BEGIN
  if (size != sizeof(Params) || prec != sizeof(R))
    throw std::runtime_error("ABI or precision mismatch");
#ifdef __CUDACC__
  chk(cudaSetDevice(gpu));
  cudaDeviceProp p;
  chk(cudaGetDeviceProperties(&p, gpu));
  if (p.major < 6)
    throw std::runtime_error("sm_60 or later required");
  snprintf(name, 128, "%.96s sm_%i%i", p.name, p.major, p.minor);
#else
  omp_set_dynamic(0);
  omp_set_num_threads(threads);
  snprintf(name, 128, "OpenMP host replay (%d threads)", threads);
#endif
  API_END
}
extern "C" int buffer(void **p, size_t n, int release) {
  API_BEGIN
#ifdef __CUDACC__
  if (release)
    chk(cudaFree(*p));
  else
    chk(cudaMalloc(p, n));
#else
  if (release)
    free(*p);
  else if (!(*p = malloc(n)))
    throw std::bad_alloc();
#endif
  API_END
}
extern "C" int copydata(void *dst, void *src, size_t n, int down) {
  API_BEGIN
#ifdef __CUDACC__
  chk(cudaMemcpy(dst, src, n,
                 down ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice));
#else
  memcpy(dst, src, n);
#endif
  API_END
}
extern "C" int memory(size_t *freebytes, size_t *total) {
  API_BEGIN
#ifdef __CUDACC__
  chk(cudaMemGetInfo(freebytes, total));
#else
  *freebytes = *total = 0;
#endif
  API_END
}

extern "C" int control_size() { return sizeof(Control); }
KERNEL void clearArrays(Mesh m, State s) {
  if (s.h->halt)
    return;
  FOR(i, m.nnz) s.a[i] = 0;
  FOR(i, m.n) s.res[i] = 0;
  FOR(i, 3 * m.v) s.f[i] = 0;
  FOR(i, 2 * m.nsc) s.c[i] = 0;
  FOR(i, 6) s.sum[i] = 0;
}
inline void prepare(const Params *p, int nc, const int *off) {
  Mesh m = p->m;
  State s = p->s;
  RUN(clearArrays, m.nnz, m, s);
  RUN(walls, m.nw, m, s);
  BLOCK(assemble, m.t, m, s);
  RUN(residual, m.n + m.t, m, s);
  RUN(diagonal, m.t, m, s);
  RUN(scalarInit, 2 * m.v, m, s);
  for (int pass = 0; pass < 6; pass++)
    for (int l = 0; l < nc; l++) {
      int i = pass % 2 ? nc - 1 - l : l;
      int cnt = off[i + 1] - off[i];
      RUN(scalarSweep, 2 * cnt, m, s, m.nodes + off[i], cnt);
    }
  RUN(normR, m.n, m, s);
  RUN(scalarNorm, m.v, m, s);
}
// Optional final iterative projection for the assembly roundoff floor.
// Only the mass RHS is used. Re-evaluate the nonlinear residual afterwards.
KERNEL void imbalance(Mesh m, State s, float *rhs) {
  if (!s.h->active)
    return;
  FOR(e, m.t) {
    double val = m.b0[e];
    for (int k = 16 * e; k < 16 * e + 16; k++) {
      int l = m.id[k];
      val += m.b[k] * s.u[l];
    }
    rhs[e] = float(val);
  }
}
KERNEL void project(Mesh m, State s, const float *p) {
  if (!s.h->active)
    return;
  FOR(i, m.n + m.t) {
    if (i < m.n)
      s.u[i] -= double(s.d[i]) * bt(m, p, i);
    else
      s.u[i] += p[i - m.n];
  }
}

// One record per linearization. Only the device consumes norms in the loop.
KERNEL void assess(State s, double tol, double area, int limit, int bench,
                   int project) {
  FOR(t, 1) {
    Control *h = s.h;
    if (h->halt)
      continue;
    if (h->error) {
      h->halt = 3;
      continue;
    }
    int i = h->step;
    if (!i)
      h->initial = fmax(s.sum[0], 1.e-32);
    double *r = s.history + 8 * i;
    r[0] = sqrt(s.sum[0] / h->initial);
    r[1] = sqrt(s.sum[1]);
    r[2] = sqrt(s.sum[2] / s.sum[3]);
    r[3] = sqrt(s.sum[4] / s.sum[5]);
    if (!(r[0] < 1e4 && r[2] < 1e100 && r[3] < 1e100 && r[1] < 1e100)) {
      h->error = 4;
      h->halt = 3;
    } else if (!bench && i && r[0] < tol && r[2] < tol && r[3] < tol &&
               (project || r[1] < area * 5.e-12)) {
      h->halt = 1;
    } else if (i == limit || h->projected)
      h->halt = 2;
  }
}
inline void evaluate(const Params &p, int nc, const int *off) {
  prepare(&p, nc, off);
  RUN(assess, 1, p.s, p.tol, p.area, p.steps, p.bench, p.project);
}
KERNEL void finishStep(State s) {
  FOR(t, 1) {
    Control *h = s.h;
    if (h->halt)
      continue;
    if (h->error) {
      h->halt = 3;
      continue;
    }
    double *r = s.history + 8 * h->step;
    r[4] = h->total;
    r[5] = h->rel;
    if (s.delta) {
      double norm = fmax(h->reference, 1.e-30);
      r[6] = sqrt(s.sum[0] + s.sum[1]) / norm;
      r[7] = sqrt(s.sum[1]) / norm;
      h->active = 0;
    }
    ++h->step;
  }
}
inline void advance(const Params &p) {
  fgmres(p);
  RUN(scalarCommit, p.m.v, p.m, p.s, p.srelax);
  RUN(finishStep, 1, p.s);
}
KERNEL void enableProjection(Control *h) {
  FOR(i, 1) {
    h->active = h->halt == 1 && !h->error;
    if (h->active) {
      h->projected = 1;
      h->halt = 0;
    }
  }
}
inline void polish(const Params &p, int count) {
  RUN(enableProjection, 1, p.s.h);
  for (int i = 0; i < count; i++) {
    RUN(imbalance, p.m.t, p.m, p.s, p.level[0].b);
    cycle(p);
    RUN(project, p.m.n + p.m.t, p.m, p.s, p.level[0].x);
  }
}
using Clock = std::chrono::steady_clock;
inline double ms(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
#ifdef __CUDACC__
struct Session {
  Session() { chk(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
  ~Session() {
    cudaStreamDestroy(stream);
    stream = nullptr;
  }
};
struct Graph {
  cudaGraphExec_t exec = nullptr;
  template <class F> Graph(F launch) {
    chk(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    launch();
    cudaGraph_t graph = nullptr;
    chk(cudaStreamEndCapture(stream, &graph));
    auto code = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    chk(code);
    chk(cudaGraphUpload(exec, stream));
  }
  void run() { chk(cudaGraphLaunch(exec, stream)); }
  ~Graph() {
    if (exec)
      cudaGraphExecDestroy(exec);
  }
};
struct Mark {
  cudaEvent_t e;
  Mark() { chk(cudaEventCreate(&e)); }
  ~Mark() { cudaEventDestroy(e); }
  void set() { chk(cudaEventRecord(e, stream)); }
  double elapsed(const Mark &b) const {
    float dt = 0;
    chk(cudaEventElapsedTime(&dt, e, b.e));
    return dt;
  }
};
inline void syncStream() {
  chk(cudaGetLastError());
  chk(cudaStreamSynchronize(stream));
}
inline void download(void *dst, const void *src, size_t bytes) {
  chk(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}
#else
struct Mark {
  Clock::time_point e;
  void set() { e = Clock::now(); }
  double elapsed(const Mark &b) const {
    return std::chrono::duration<double, std::milli>(b.e - e).count();
  }
};
inline void syncStream() {}
inline void download(void *dst, const void *src, size_t bytes) {
  memcpy(dst, src, bytes);
}
#endif

// During a capped timing run all updates are enqueued with no host reads.
// Optional monitoring publishes a small residual record or a requested
// field snapshot. Krylov iterations, AMG and relaxation stay on device.
extern "C" int solve(const Params *q, int nc, const int *off, int interval,
                     int monitor, double *rows, double *info, int checkpoint,
                     int vtu, int (*progress)(int)) {
  API_BEGIN
  const Params &p = *q;
  auto start = Clock::now();
#ifdef __CUDACC__
  // Pool uploads use the default stream. Fence them before the nonblocking
  // solve stream reads the static mesh and transfer arrays.
  chk(cudaStreamSynchronize(nullptr));
  Session session;
#endif
  zero(p.s.h, sizeof(Control));
  if (p.s.timers)
    zero(p.s.timers, (1 + 5 * p.steps) * sizeof(unsigned long long));
  zero(p.s.history, (p.steps + 1) * 8 * sizeof(double));
  std::vector<Mark> marks(3 * p.steps + 2);
  syncStream();
#ifdef __CUDACC__
  Graph assembly([&] { evaluate(p, nc, off); });
  Graph rebuild([&] { refresh(p); });
  Graph iteration([&] { advance(p); });
  syncStream();
  size_t avail = 0, cap = 0;
  chk(cudaMemGetInfo(&avail, &cap));
  info[8] = double(avail);
#endif
  info[0] = ms(start);
  auto loop = Clock::now();
  int stop = 0;
  for (int i = 0; i <= p.steps; i++) {
    auto *e = marks.data() + 3 * i;
    e[0].set();
#ifdef __CUDACC__
    assembly.run();
#else
    evaluate(p, nc, off);
#endif
    e[1].set();
    if (i == p.steps)
      break;
    // Only publish fully assembled iterates (wall state matches velocity).
    // The GPU retains the Krylov state, graph executables and AMG hierarchy.
    if (progress && i && (!(i % monitor) || !(i % checkpoint) || !(i % vtu))) {
      syncStream();
      download(&stop, p.s.h, sizeof(int));
      if (stop)
        break;
      download(rows + 8 * i, p.s.history + 8 * i, 8 * sizeof(double));
      if (progress(i))
        throw std::runtime_error("Stopped by runner");
    }
    if (i < p.m.refreshFirst || i % interval == 0) {
#ifdef __CUDACC__
      rebuild.run();
#else
      refresh(p);
#endif
    }
    e[2].set();
#ifdef __CUDACC__
    iteration.run();
#else
    advance(p);
#endif
    if (!progress && !p.bench && monitor > 0 && (i + 1) % monitor == 0) {
      syncStream();
      download(&stop, p.s.h, sizeof(int));
      info[6] += sizeof(int);
      if (stop)
        break;
    }
  }
  syncStream();
  info[1] = ms(loop);
  // Projection eligibility also stays on the device. No status read before it.
  constexpr int polishCount = 24;
  if (p.project) {
    auto t = Clock::now();
    // Final cleanup enforces a much tighter mass target than inexact FGMRES.
    // Keep that smoother independent of cheap inner sweeps.
    Params cleanup = p;
    cleanup.sweeps = std::max(3, p.sweeps);
    polish(cleanup, polishCount);
    evaluate(p, nc, off);
    syncStream();
    info[5] = ms(t);
  }
  info[7] = ms(loop);
  struct Status {
    int halt, error, step, projected;
  } done;
  static_assert(offsetof(Control, active) == sizeof(Status));
  download(&done, p.s.h, sizeof(done));
  if (done.error == 1)
    throw std::runtime_error("Invalid Schur/AMG diagonal");
  if (done.error == 2)
    throw std::runtime_error("AMG leaf factorization failed");
  if (done.error == 3)
    throw std::runtime_error("Krylov breakdown");
  if (done.error)
    throw std::runtime_error("Nonlinear divergence");
  if (!done.halt || done.step < 1 || done.step > p.steps)
    throw std::runtime_error("Invalid final device state");
  info[2] = done.step;
  info[3] = marks[3 * done.step].elapsed(marks[3 * done.step + 1]);
  info[4] = done.projected ? polishCount : 0;
  download(rows, p.s.history, (done.step + 1) * 8 * sizeof(double));
  for (int i = 0; i < done.step; i++) {
    auto *a = marks.data() + 3 * i;
    double *r = rows + 8 * i;
    if (p.verify) {
      info[9 + p.steps + i] = r[6];
      info[9 + 2 * p.steps + i] = r[7];
    }
    r[6] = a[0].elapsed(a[1]);
    r[7] =
        (i < p.m.refreshFirst || i % interval == 0) ? a[1].elapsed(a[2]) : 0.;
    info[9 + i] = a[0].elapsed(a[3]);
  }
  API_END
}

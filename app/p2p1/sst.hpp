// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "common.hpp"
// P1 SST transport with the full P2+BF3 velocity and velocity gradient.
// Modes 0,1 and 2 are k, reciprocal omega and lumped nu_t projection.
struct ScalarPoint {
  R diff, src, react, adv[4], test[4], nt;
};
KERNEL void transport(Mesh m, int mode) {
  BLOCKS(e, m.ne) {
    SHARED Geo g;
    SHARED V u[14];
    SHARED Face F[4];
    SHARED R nut[4];
    SHARED ScalarPoint s[24];
    SHARED Rule rule[24];
    int *t = m.conn + 10 * e, ns = 10 + m.off[e + 1] - m.off[e];
    fetch(m, e, g, u, F, nut);
    LANES(q, 24) {
      Rule &z = rule[q];
      z = m.rule[q];
      V gk{}, gt{}, w{};
      R k = 0, tau = 0, du[9]{};
      for (int i = 0; i < 4; i++) {
        R a = m.k[t[i]], b = m.tau[t[i]];
        k += z.l[i] * a;
        tau += z.l[i] * b;
        gk = add(gk, scale(g.g[i], a));
        gt = add(gt, scale(g.g[i], b));
      }
      for (int i = 0; i < ns; i++) {
        auto b = shape(g, F, i, z);
        w = add(w, scale(u[i], b.v));
#pragma unroll
        for (int j = 0; j < 9; j++)
          du[j] += u[i][j / 3] * b.g[j % 3];
      }
      R S2 = 0, div = du[0] + du[4] + du[8];
#pragma unroll
      for (int j = 0; j < 9; j++) {
        R v = du[j] + du[3 * (j % 3) + j / 3];
        S2 += .5f * v * v;
      }
      k = fmaxf(k, 1.e-12f);
      tau = fmaxf(tau, R(m.tauFloor));
      R om = 1 / tau, nu = m.nu;
      V gw = scale(gt, -om * om);
      R dist = fmaxf(m.dist[24 * e + q], 1.e-8f), d2 = dist * dist,
        dk = dot(gk, gw);
      R CD = fmaxf(2 * .856f * dk / om, 1.e-10f),
        a11 = sqrtf(k) / (.09f * om * dist), a12 = 500 * nu / (d2 * om);
      R a13 = 4 * .856f * k / (CD * d2),
        a1 = fminf(fminf(fmaxf(a11, a12), a13), 10.f),
        a2 = fminf(fmaxf(2 * a11, a12), 10.f);
      R F1 = tanhf(a1 * a1 * a1 * a1), F2 = tanhf(a2 * a2);
      R nt = .31f * k / fmaxf(.31f * om, sqrtf(S2) * F2);
      s[q].nt = nt;
      if (mode != 2) {
        R sk = .85f * F1 + 1 - F1, sw = .5f * F1 + .856f * (1 - F1),
          beta = .075f * F1 + .0828f * (1 - F1),
          gamma = 5.f / 9 * F1 + .44f * (1 - F1);
        R pm = fmaxf(0.f, S2 - 2.f / 3 * div * div),
          pk = fminf(nt * pm, .9f * k * om),
          op = gamma * (nt > 1.e-12f * nu ? pk / fmaxf(nt, 1.e-20f) : pm);
        R cross = 2 * .856f * (1 - F1) * dk / om, diff = nu + sw * nt,
          react = 2 * diff * dot(gw, gw) * tau * tau +
                  (op + fmaxf(cross, 0.f)) * tau,
          src = beta + fmaxf(-cross, 0.f) * tau * tau;
        if (!mode) {
          diff = nu + sk * nt;
          react = .09f * om;
          src = pk;
        }
        R tm =
            1 / sqrtf(36 * diff * diff * g.m2 + metric(g, w) + react * react);
        s[q].diff = diff;
        s[q].src = src;
        s[q].react = react;
        for (int j = 0; j < 4; j++) {
          R adv = dot(w, g.g[j]);
          s[q].adv[j] = adv;
          s[q].test[j] = z.l[j] + tm * adv;
        }
      }
    }
    SYNC;
    if (mode == 2) {
      LANES(j, 4) {
        R a = 0;
        for (int q = 0; q < 24; q++)
          a += rule[q].w * rule[q].l[j] * s[q].nt;
        atomicAdd(m.num + t[j], a * g.vol);
        atomicAdd(m.den + t[j], .25f * g.vol);
      }
    } else {
      LANES(k, 16) {
        int i = k / 4, j = k % 4;
        R a = 0, b = dot(g.g[i], g.g[j]);
        for (int q = 0; q < 24; q++) {
          auto &v = s[q];
          a += rule[q].w *
               (v.diff * b + v.test[i] * (v.adv[j] + v.react * rule[q].l[j]));
        }
        atomicAdd(m.M + slot(m.C, t[i], t[j]), g.vol * a);
      }
      LANES(i, 4) {
        R a = 0;
        for (int q = 0; q < 24; q++)
          a += rule[q].w * s[q].test[i] * s[q].src;
        atomicAdd(m.load + t[i], a * g.vol);
      }
    }
    SYNC;
  }
}
KERNEL void project(Mesh m, R relax) {
  FOR(i, m.n) {
    double nt = m.num[i] / m.den[i];
    if (!(nt >= 0 && nt < 1.e20))
      fail(m.h, 3);
    m.nut[i] += relax * (nt - m.nut[i]);
  }
}
#ifdef FP32_INNER
// The transport correction is zero on essential rows, including inlet
// values and the prescribed SST wall tau.
KERNEL void scalarResidual(Mesh m, D *x) {
  FOR(i, m.n) {
    D r = m.load[i];
    for (int k = m.C.start[i]; k < m.C.start[i + 1]; ++k)
      r -= m.M[k] * x[m.C.col[k]];
    m.load[i] = R(r);
    m.y[i] = 0;
  }
}
#endif
KERNEL void scalarSweep(Mesh m, int mode, int first, int n) {
  FOR(j, n) {
    int i = m.scalarorder[first + j];
    if (m.inlet[i] || (mode && m.wall[i]))
      continue;
    Inner r = m.load[i], diag = 0;
    for (int k = m.C.start[i]; k < m.C.start[i + 1]; k++) {
      int c = m.C.col[k];
      r -= m.M[k] * m.y[c];
      if (c == i)
        diag = m.M[k];
    }
    if (!(diag > 0))
      fail(m.h, 4);
    m.y[i] += r / diag;
  }
}
KERNEL void relaxScalar(Mesh m, int mode, D *x) {
  FOR(i, m.n) {
    if (m.inlet[i] || (mode && m.wall[i]))
      continue;
    D val = m.y[i];
#ifdef FP32_INNER
    val += x[i];
#endif
    if (!std::isfinite(val))
      fail(m.h, 5);
    if (val < (mode ? m.tauFloor : 1.e-12))
      record(m.h, 6 + mode, i, 1.);
    val = mode ? fmin(fmin(1.e4, 2 * x[i]),
                      fmax(fmax(m.tauFloor, .5 * x[i]), val))
               : fmax(1.e-12, val);
    D change = val - x[i];
    record(m.h, 2 + 2 * mode, i, change * change);
    record(m.h, 3 + 2 * mode, i, x[i] * x[i]);
    x[i] += m.relax * change;
  }
}

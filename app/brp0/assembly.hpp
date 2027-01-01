// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "common.hpp"
struct Cell {
  Vec g[4], U[8], D[16], gk, gt;
  R k[4], tau[4], u[16], vol, g2, m2, nu, rate;
  int id[16], mask;
  R beta[4], coef[4][12], prod[32], conv[64], M[256];
  Vec h[24][8];
  R adv[24][8], vis[24], gd[24], sd[24];
  R diff[2][24], reac[2][24], src[2][24], tm[2][24];
};
DEV Vec wind(const Mesh &m, const State &s, int e, int j) {
  int *id = m.id + 16 * e;
  if (j < 4) {
    Vec x{};
    for (int a = 0; a < 3; a++) {
      int r = id[j * 3 + a];
      x = x + vec(m.dir + 3 * r) * R(s.u[r]);
    }
    return x;
  }
  int r = id[8 + j];
  return vec(m.dir + 3 * r) * R(s.u[r]);
}
// An eliminated normal bubble cancels each impermeable face mean flux.
DEV Vec wallmode(const Mesh &m, const State &s, int e, int face) {
  Vec n = vec(m.dir + 3 * m.id[e * 16 + 12 + face]), v{};
  for (int i = 0; i < 4; i++)
    if (i != face)
      v = v + wind(m, s, e, i);
  return n * (R(-20. / 27) * dot(n, v));
}
KERNEL void walls(Mesh m, State s) {
  if (s.h->halt)
    return;
  FOR(w, m.nw) {
    int t = m.wf[w], e = t / 4, j = t % 4;
    Vec n = vec(m.dir + 3 * m.id[e * 16 + 12 + j]), uc{}, ut{};
    double kc = 0;
    for (int i = 0; i < 4; i++) {
      Vec u = wind(m, s, e, i);
      uc = uc + u * R(.25) +
           (m.wall[4 * e + i] != -1 ? wallmode(m, s, e, i)
                                    : wind(m, s, e, 4 + i)) *
               R(27. / 64);
      if (i != j)
        ut = ut + u * R(1. / 3);
      kc += .25 * s.k[m.id[16 * e + i * 3] / 3];
    }
    uc = uc - n * dot(n, uc);
    ut = ut - n * dot(n, ut);
    double speed = sqrt(double(dot(uc, uc))), y = m.bcwall[5 * w + 1],
           nu = m.nu;
    double lo = 0, hi = fmax(speed + sqrt(nu * speed / y), 1.e-9);
    for (int k = 0; k < 40; k++) {
      double mid = (hi + lo) * .5, up = speed / fmax(mid, 1.e-20), p = .4 * up;
      double sp = up + exp(-2.2) * (exp(fmin(p, 700.)) - 1 - p - .5 * p * p -
                                    p * p * p / 6);
      if (sp > y * mid / nu)
        lo = mid;
      else
        hi = mid;
    }
    double fr = .5 * (hi + lo),
           lam = exp(-y * sqrt(fmax(kc, 1.e-12)) / nu / 10);
    double om = lam * 6 * nu / (.075 * y * y) + (1 - lam) * fr / (.12 * y);
    double *o = s.wall + 4 * w;
    o[0] = fr * y / nu;
    o[1] = fr * fr / fmax(fmax(1.e-12, .1 * speed), sqrt(double(dot(ut, ut))));
    o[2] = fr;
    o[3] = om;
    int l = 0;
    for (int i = 0; i < 4; i++)
      if (i != j) {
        int node = m.id[e * 16 + 3 * i] / 3;
        atomicAdd(s.f + 2 * m.v + node, R(log(om)) * m.bcwall[w * 5 + 2 + l]);
        l++;
      }
  }
}
DEV void point(Cell &c, Mesh m, int e, int q) {
  R *N = m.quad + 5 * q;
  R k = 0, t = 0;
  Vec u{}, grad[3] = {};
  for (int i = 0; i < 4; i++) {
    k += c.k[i] * N[i];
    t += c.tau[i] * N[i];
    int a = (i + 1) % 4, b = (i + 2) % 4, d = (i + 3) % 4;
    c.h[q][i] = c.g[i];
    c.h[q][i + 4] = (c.g[a] * (N[b] * N[d]) + c.g[b] * (N[a] * N[d]) +
                     c.g[d] * (N[a] * N[b])) *
                    27;
    u = u + c.U[i] * N[i] + c.U[i + 4] * (27 * N[a] * N[b] * N[d]);
  }
  R rate = 0;
  for (int i = 0; i < 8; i++) {
    Vec h = c.h[q][i];
    c.adv[q][i] = dot(u, h);
    if (i < 4)
      rate += R(.75) * sq(c.adv[q][i]);
    for (int a = 0; a < 3; a++)
      grad[a] = grad[a] + h * c.U[i][a];
  }
  R div = 0, S2 = 0;
  for (int i = 0; i < 3; i++) {
    div += grad[i][i];
    for (int j = 0; j < 3; j++)
      S2 += R(.5) * sq(grad[i][j] + grad[j][i]);
  }
  k = rmax(k, 1e-12f);
  t = rmax(t, R(m.tauFloor));
  R om = 1 / t, d = rmax(m.dist[24 * e + q], 1e-8f), nu = c.nu;
  Vec gw = c.gt * (-om * om);
  R dk = dot(c.gk, gw), cd = rmax(2 * R(.856) * dk / om, 1.e-10f);
  R a = rt(k) / (R(.09) * om * d), b = 500 * nu / (d * d * om);
  R a1 = rmin(rmin(rmax(a, b), 4 * R(.856) * k / (cd * d * d)), 10),
    a2 = rmin(rmax(2 * a, b), 10);
  R f1 = th(sq(sq(a1))), f2 = th(sq(a2)), sk = R(.85) * f1 + 1 - f1,
    sw = R(.5) * f1 + R(.856) * (1 - f1);
  R beta = R(.075) * f1 + R(.0828) * (1 - f1),
    gamma = R(5. / 9) * f1 + R(.44) * (1 - f1);
  R nt = R(.31) * k / rmax(R(.31) * om, rt(S2) * f2),
    pm = rmax(0, S2 - R(2. / 3) * div * div),
    pk = rmin(nt * pm, R(.9) * k * om);
  R op = gamma * (nt > R(1.e-12) * nu ? pk / rmax(nt, R(1.e-20)) : pm),
    cross = 2 * R(.856) * (1 - f1) * dk / om, D = nu + sw * nt;
  c.diff[0][q] = nu + sk * nt;
  c.reac[0][q] = R(.09) * om;
  c.src[0][q] = pk;
  c.diff[1][q] = D;
  c.reac[1][q] = 2 * D * dot(gw, gw) * t * t + (op + rmax(0, cross)) * t;
  c.src[1][q] = beta + rmax(0, -cross) * t * t;
  for (int l = 0; l < 2; l++)
    c.tm[l][q] = 1 / rt(36 * sq(c.diff[l][q]) * c.m2 + rate + sq(c.reac[l][q]));
  R vis = nu + nt, tm = 1 / rt(36 * vis * vis * c.m2 + rate);
  c.vis[q] = N[4] * vis;
  c.gd[q] = N[4] * (R(m.gd) / (c.g2 * tm) - R(2. / 3) * vis);
  c.sd[q] = N[4] * R(m.sd) * tm;
}
// One block per element. Each phase uses the same shared workspace. The
// host implementation executes the lanes in order, separated at barriers.
KERNEL void assemble(Mesh m, State s) {
  if (s.h->halt)
    return;
  BLOCKS(e, m.t) {
    SHARED Cell c;
    LANES(i, 16) {
      int id = m.id[e * 16 + i];
      c.id[i] = id;
      c.D[i] = vec(m.dir + 3 * id);
      c.u[i] = R(s.u[id]);
      if (i < 4) {
        c.g[i] = vec(m.geometry + e * 15 + 3 * i);
        int v = m.id[e * 16 + 3 * i] / 3;
        c.k[i] = s.k[v];
        c.tau[i] = s.tau[v];
      }
      if (!i) {
        c.vol = m.geometry[15 * e + 12];
        c.g2 = m.geometry[15 * e + 13];
        c.m2 = m.geometry[15 * e + 14];
        c.nu = m.nu;
        c.mask = 0;
        for (int j = 0; j < 4; ++j) {
          int w = m.wall[4 * e + j]; // -1 open/interior, -2 slip
          if (w != -1)
            c.mask |= 1 << j;
          c.beta[j] = w < 0 ? 0 : R(s.wall[w * 4 + 1]) * m.bcwall[w * 5] / 12;
        }
      }
    }
    SYNC;
    LANES(i, 8) {
      if (i < 4) {
        int k = i * 3;
        c.U[i] =
            c.D[k] * c.u[k] + c.D[k + 1] * c.u[k + 1] + c.D[k + 2] * c.u[k + 2];
      } else
        c.U[i] = (c.mask & (1 << (i - 4))) ? wallmode(m, s, e, i - 4)
                                           : c.D[i + 8] * c.u[i + 8];
    }
    SYNC;
    LANES(i, 32) {
      c.prod[i] = dot(c.g[i % 4], c.U[i / 4]);
      if (i < 12 && c.mask)
        for (int j = 0; j < 4; ++j)
          if (c.mask & (1 << j))
            c.coef[j][i] =
                i / 3 == j ? 0 : R(-20. / 27) * dot(c.D[j + 12], c.D[i]);
      if (!i) {
        Vec x{}, gk{}, gt{};
        for (int j = 0; j < 4; j++) {
          x = x + c.U[j] * R(.25) + c.U[j + 4] * R(27. / 64);
          gk = gk + c.g[j] * c.k[j];
          gt = gt + c.g[j] * c.tau[j];
        }
        c.gk = gk;
        c.gt = gt;
        R rate = 0;
        for (int j = 0; j < 4; j++)
          rate += R(.5) * ab(dot(x, c.g[j]));
        c.rate = R(m.pseudo) * c.vol * rmax(rate, 1.e-8f);
      }
    }
    SYNC;
    LANES(q, 24) point(c, m, e, q);
    LANES(k, 64) {
      R val = 0;
      for (int i = 0; i < 32; i++)
        val += m.mom[i * 64 + k] * c.prod[i];
      c.conv[k] = val;
    }
    SYNC;
    LANES(k, 32) {
      int mode = k / 16, i = (k % 16) / 4, j = k % 4;
      R v = 0, f = 0, g = dot(c.g[i], c.g[j]);
      for (int q = 0; q < 24; q++) {
        R *N = m.quad + 5 * q;
        R test = N[i] + c.tm[mode][q] * c.adv[q][i];
        v += N[4] * (c.diff[mode][q] * g +
                     test * (c.adv[q][j] + c.reac[mode][q] * N[j]));
        if (!j)
          f += N[4] * test * c.src[mode][q];
      }
      int r = c.id[i * 3] / 3, l = c.id[j * 3] / 3;
      atomicAdd(s.c + mode * m.nsc + slot(m.C, r, l), v * c.vol);
      if (!j)
        atomicAdd(s.f + mode * m.v + r, f * c.vol);
    }
    // Only the convection moment is nonsymmetric. One lane evaluates both
    // orders of each off-diagonal pair, without per-tet global matrix storage.
    LANES(k, 136) {
      if (k == 0) {
        R nut = 0;
        for (int q = 0; q < 24; ++q)
          nut += c.vis[q] - c.nu * m.quad[5 * q + 4];
        s.tmp[e] = rmax(nut, 0);
      }
      int i = int((sqrtf(8.f * k + 1) - 1) * .5f), j = k - i * (i + 1) / 2;
      int a = shape(i), b = shape(j);
      Vec di = c.D[i], dj = c.D[j];
      R r = dot(di, dj), val = 0;
#ifdef __CUDACC__
#pragma unroll 2
#endif
      for (int q = 0; q < 24; q++) {
        Vec x = c.h[q][a], y = c.h[q][b];
        val += c.vis[q] * (r * dot(x, y) + dot(x, dj) * dot(y, di)) +
               c.gd[q] * dot(di, x) * dot(dj, y) +
               c.sd[q] * r * c.adv[q][a] * c.adv[q][b];
      }
      val *= c.vol;
      if (c.mask && i < 12)
        for (int h = 0; h < 4; ++h)
          if ((c.mask & (1 << h)) && a != h && b != h) {
            Vec n = c.D[12 + h];
            val += c.beta[h] * (1 + (a == b)) * (r - dot(di, n) * dot(dj, n));
          }
      c.M[16 * i + j] = val + c.vol * r * c.conv[a * 8 + b];
      if (i != j)
        c.M[16 * j + i] = val + c.vol * r * c.conv[b * 8 + a];
    }
    SYNC;
    // Each congruence affects nodal rows and columns only. Keep cross terms
    // between eliminated bubbles on corner tetrahedra.
    if (c.mask)
      for (int h = 0; h < 4; ++h)
        if (c.mask & (1 << h)) {
          int f = 12 + h;
          LANES(k, 192) {
            int i = k / 12, j = k % 12;
            c.M[16 * i + j] += c.coef[h][j] * c.M[16 * i + f];
          }
          SYNC;
          LANES(k, 192) {
            int i = k / 16, j = k % 16;
            c.M[16 * i + j] += c.coef[h][i] * c.M[16 * f + j];
          }
          SYNC;
        }
    LANES(i, 16) {
      int r = c.id[i];
      if (!m.fixed[r]) {
        double res = 0;
        for (int j = 0; j < 16; j++)
          if (j < 12 || !(c.mask & (1 << (j - 12))))
            res += double(c.M[16 * i + j]) * s.u[c.id[j]];
        atomicAdd(s.res + r, res);
      }
    }
    LANES(k, 256) {
      int i = k / 16, j = k % 16, ri = c.id[i], rj = c.id[j];
      if (!m.fixed[ri] && !m.fixed[rj]) {
        float value = float(c.M[k]);
        if (i == j)
          value += float(c.rate * (i < 12 ? R(.1) : R(729. / 7560)));
        atomicAdd(s.a + slot(m.A, ri, rj), value);
      }
    }
    SYNC; // protect shared element data before the next grid-stride cell
  }
}

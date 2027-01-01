// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "common.hpp"
struct Point {
  R w, nu, tm, gd, speed;
  V wind;
};
struct Trial {
  Shape s;
  R adv;
};
DEV Mat strong(Geo &g, Face *F, int i, Rule &q, Trial &t, Point &p, V gn) {
  Mat h{};
  if (i < 10) {
    int a = i < 4 ? i : endA(i), b = i < 4 ? i : endB(i);
    V x = g.g[a], y = g.g[b];
#pragma unroll
    for (int k = 0; k < 9; k++)
      h.x[k] = 4 * (x[k / 3] * y[k % 3] + (i < 4 ? 0.f : y[k / 3] * x[k % 3]));
  } else {
    int l = F[i - 10].l;
    for (int z = 0; z < 3; z++) {
      R w = 27 * q.l[corner(l, z)];
      V x = g.g[corner(l, (z + 1) % 3)], y = g.g[corner(l, (z + 2) % 3)];
#pragma unroll
      for (int k = 0; k < 9; k++)
        h.x[k] += w * (x[k / 3] * y[k % 3] + y[k / 3] * x[k % 3]);
    }
  }
  V v = t.s.g;
  R diag = t.adv - dot(gn, v) - p.nu * (h.x[0] + h.x[4] + h.x[8]);
#pragma unroll
  for (int k = 0; k < 9; k++) {
    int a = k / 3, b = k % 3;
    h.x[k] = (a == b ? diag : 0.f) - gn[b] * v[a] + (2.f / 3) * gn[a] * v[b] -
             (p.nu / 3) * h.x[k];
  }
  return h;
}
DEV R wallLaw(Mesh m, Face f, int *t, V *u, int ns) {
  V uc{};
  R kc = 0;
  for (int i = 0; i < ns; i++) {
    uc = add(uc, scale(u[i], i < 4 ? -.125f : i < 10 ? .25f : 27.f / 64));
    if (i < 4)
      kc += .25f * m.k[t[i]];
  }
  uc = add(uc, scale(f.n, -dot(uc, f.n)));
  R speed = sqrtf(dot(uc, uc)), y = f.y, lo = 0,
    hi = fmaxf(1.e-9f, speed + sqrtf(m.nu * speed / y));
  for (int i = 0; i < 29; i++) {
    R v = .5f * (lo + hi), up = speed / fmaxf(v, 1.e-20f), s = .4f * up;
    R sp = up + expf(-2.2f) * (expf(fminf(80.f, s)) - 1 - s - .5f * s * s -
                               s * s * s / 6);
    if (sp > y * v / m.nu)
      lo = v;
    else
      hi = v;
  }
  R fr = .5f * (lo + hi),
    lam = expf(-y * sqrtf(fmaxf(kc, 1.e-12f)) / (10 * m.nu));
  R om = lam * 6 * m.nu / (.075f * y * y) + (1 - lam) * fr / (.12f * y);
  for (int i = 0; i < 4; i++)
    if (i != f.l) {
      atomicAdd(m.num + t[i], f.area * logf(fmaxf(1.e-8f, om)));
      atomicAdd(m.den + t[i], f.area);
    }
  return speed > 1.e-10f ? fr * fr / speed : m.nu / y;
}
// One block owns the element. Store temporary bubble rows only in shared
// memory. Condense columns before rows to include cross-face interactions.
template <bool vms> KERNEL void assemble(Mesh m) {
  BLOCKS(e, m.ne) {
    SHARED Geo g;
    SHARED V u[14];
    SHARED Face F[4];
    SHARED R nut[4], beta[4];
    SHARED Mat A[196], H[vms ? 24 * 14 : 1];
    SHARED V ds[vms ? 56 : 1], gs[vms ? 56 : 1];
    SHARED Trial z[24 * 14];
    SHARED Point p[24];
    SHARED Rule rule[24];
    int *t = m.conn + 10 * e;
    int nf = m.off[e + 1] - m.off[e], ns = 10 + nf;
    const bool reduced = !nf && !vms && m.q14;
    const int nq = nf ? 46 : (reduced ? 14 : 24);
    fetch(m, e, g, u, F, nut);
    LANES(f, nf) beta[f] = wallLaw(m, F[f], t, u, ns);
    LANES(k, ns * ns) A[k] = {};
    if (vms) {
      LANES(k, ns * 4) {
        ds[k] = {};
        gs[k] = {};
      }
    }
    SYNC;
    for (int start = 0; start < nq; start += 24) {
      int len = start + 24 <= nq ? 24 : nq - start;
      LANES(q, len)
      rule[q] = m.rule[(nf ? 24 : (reduced ? 70 : 0)) + start + q];
      SYNC;
      LANES(k, len * ns) {
        int q = k / ns, i = k % ns;
        z[k].s = shape(g, F, i, rule[q]);
      }
      SYNC;
      LANES(q, len) {
        Point &b = p[q];
        b.nu = m.nu;
        b.wind = {};
        b.w = rule[q].w * g.vol;
        for (int j = 0; j < 4; j++)
          b.nu += rule[q].l[j] * nut[j];
        for (int i = 0; i < ns; i++)
          b.wind = add(b.wind, scale(u[i], z[q * ns + i].s.v));
        b.speed = sqrtf(dot(b.wind, b.wind) * g.g2);
        R inv = sqrtf(m.ci * b.nu * b.nu * g.m2 + metric(g, b.wind));
        b.tm = vms ? 1.f / inv : 0.f;
        b.gd = m.gd * inv / g.g2;
      }
      SYNC;
      LANES(k, len * ns) {
        int q = k / ns;
        z[k].adv = dot(p[q].wind, z[k].s.g);
        if (vms) {
          V gn = {};
          for (int j = 0; j < 4; j++)
            gn = add(gn, scale(g.g[j], nut[j]));
          H[k] = strong(g, F, k % ns, rule[q], z[k], p[q], gn);
        }
      }
      SYNC;
      LANES(k, ns * ns) {
        int i = k / ns, j = k % ns;
        Mat a = A[k];
#pragma unroll 1
        for (int q = 0; q < len; q++) {
          auto x = z[q * ns + i], y = z[q * ns + j];
          auto &b = p[q];
          R diag = b.nu * dot(x.s.g, y.s.g) + x.s.v * y.adv;
#pragma unroll
          for (int d = 0; d < 9; d++) {
            int r = d / 3, c = d % 3;
            R v = (r == c ? diag : 0.f) + b.nu * x.s.g[c] * y.s.g[r] +
                  (b.gd - 2.f / 3 * b.nu) * x.s.g[r] * y.s.g[c];
            if (vms)
              v += m.supg * b.tm * x.adv * H[q * ns + j].x[d];
            a.x[d] += b.w * v;
          }
        }
        A[k] = a;
      }
      LANES(i, 10) {
        R sh = 0;
        for (int q = 0; q < len; q++) {
          R v = z[q * ns + i].s.v;
          sh += p[q].w * v * v * p[q].speed;
        }
        atomicAdd(m.sh + t[i], sh * m.shift);
      }
      if (vms) {
        LANES(k, ns * 4) {
          int i = k / 4, j = k % 4;
          V a = ds[k], b = gs[k], v = g.g[j];
          for (int q = 0; q < len; q++) {
            R w = p[q].w * p[q].tm;
            b = add(b, scale(v, w * m.supg * z[q * ns + i].adv));
#pragma unroll
            for (int d = 0; d < 9; d++)
              a[d % 3] -= w * m.pspg * v[d / 3] * H[q * ns + i].x[d];
          }
          ds[k] = a;
          gs[k] = b;
        }
        if (m.pspg) {
          LANES(k, 16) {
            int i = k / 4, j = k % 4;
            R a = 0;
            for (int q = 0; q < len; q++)
              a += p[q].w * p[q].tm;
            atomicAdd(m.c + slot(m.C, t[i], t[j]),
                      a * m.pspg * dot(g.g[i], g.g[j]));
          }
        }
      }
      SYNC;
    }
    if (nf) {
      LANES(k, ns * 10) {
        int i = k / 10, j = k % 10;
        Mat &a = A[i * ns + j];
        for (int f = 0; f < nf; f++) {
          auto h = F[f];
          V n = h.n;
          if (i < 10) {
            R v = h.area * beta[f] * m.mass[100 * h.l + 10 * i + j];
            for (int d = 0; d < 9; d++)
              a.x[d] += v * ((d % 4 == 0) - n[d / 3] * n[d % 3]);
          }
          if (!belongs(h, j))
            continue;
          Mat &c = A[i * ns + 10 + f];
          for (int r = 0; r < 3; r++) {
            R v = 0;
            for (int b = 0; b < 3; b++)
              v += c.x[3 * r + b] * n[b];
            for (int b = 0; b < 3; b++)
              a.x[3 * r + b] -= (20.f / 27) * v * n[b];
          }
        }
      }
      SYNC;
      LANES(k, 100) {
        int i = k / 10, j = k % 10;
        for (int f = 0; f < nf; f++)
          if (belongs(F[f], i)) {
            V n = F[f].n;
            Mat &c = A[(10 + f) * ns + j];
            Mat &a = A[i * ns + j];
            for (int b = 0; b < 3; b++) {
              R v = 0;
              for (int r = 0; r < 3; r++)
                v += n[r] * c.x[3 * r + b];
              for (int r = 0; r < 3; r++)
                a.x[3 * r + b] -= (20.f / 27) * v * n[r];
            }
          }
      }
      SYNC;
    }
    LANES(k, 100) {
      int i = k / 10, j = k % 10;
      Mat &a = A[i * ns + j], &b = m.a[slot(m.A, t[i], t[j])];
      for (int d = 0; d < 9; d++)
        atomicAdd(&b.x[d], a.x[d]);
    }
    if (vms) {
      LANES(k, 40) {
        int i = k / 4, j = k % 4, idx = slot(m.B, t[i], t[j]);
        V a = ds[k], b = gs[k];
        for (int f = 0; f < nf; f++)
          if (belongs(F[f], i)) {
            V n = F[f].n;
            int h = (10 + f) * 4 + j;
            a = add(a, scale(n, (-20.f / 27) * dot(n, ds[h])));
            b = add(b, scale(n, (-20.f / 27) * dot(n, gs[h])));
          }
        for (int d = 0; d < 3; d++) {
          if (m.pspg)
            atomicAdd(&m.ds[idx][d], a[d]);
          if (m.supg)
            atomicAdd(&m.gs[idx][d], b[d]);
        }
      }
    }
    SYNC;
  }
}
KERNEL void wallTau(Mesh m) {
  FOR(i, m.n)
  if (m.wall[i] && !m.inlet[i])
    m.tau[i] = fmax(m.tauFloor, exp(-double(m.num[i]) / m.den[i]));
}

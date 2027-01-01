// SPDX-License-Identifier: GPL-3.0-or-later
#include "common.hpp"
#include "degree8.hpp"
#include "pressure.hpp"
#include "tet_element.hpp"
// Static geometry and exact integral of -L_j grad(phi_i), including BF3.
// This is evaluated once, outside the nonlinear solve.
extern "C" int geometry_table(int ne, tet::V *x, int *conn, int *off, int *opp,
                              Geo *geo, Face *faces, Rule *rules, Row *B,
                              W *B0) {
  for (int q = 0; q < 70; q++) {
    double l[4], w;
    if (q < 24)
      tet::rule(q, l, w);
    else {
      for (int a = 0; a < 4; a++)
        l[a] = degree8[q - 24][a];
      w = degree8[q - 24][4];
    }
    for (int a = 0; a < 4; a++)
      rules[q].l[a] = l[a];
    rules[q].w = w;
  }
  int errs = 0;
#pragma omp parallel for reduction(+ : errs)
  for (int e = 0; e < ne; e++) {
    int *t = conn + 10 * e;
    tet::V pt[4];
    for (int i = 0; i < 4; i++)
      pt[i] = x[t[i]];
    tet::Geo g;
    if (!tet::geometry(pt, g)) {
      errs++;
      continue;
    }
    Geo &d = geo[e];
    d.vol = g.vol;
    d.g2 = g.g2;
    d.m2 = g.m2;
    for (int i = 0; i < 4; i++)
      for (int a = 0; a < 3; a++)
        d.g[i][a] = g.g[i][a];
    for (int i = 0; i < 3; i++)
      for (int a = 0; a < 3; a++)
        d.metric[3 * i + a] = g.metric[i][a];
    W b[10][4]{};
    for (int i = 0; i < 10; i++)
      for (int j = 0; j < 4; j++)
        for (int a = 0; a < 3; a++) {
          if (i < 4)
            b[i][j][a] = -g.vol * g.g[i][a] * (.2 * (i == j) - .05);
          else {
            int p = endA(i), r = endB(i);
            b[i][j][a] =
                -g.vol * .2 *
                ((1 + (p == j)) * g.g[r][a] + (1 + (r == j)) * g.g[p][a]);
          }
        }
    for (int f = off[e]; f < off[e + 1]; f++) {
      Face &F = faces[f];
      F.l = opp[f];
      tet::Face z;
      if (!tet::face_geometry(pt, F.l, z)) {
        errs++;
        continue;
      }
      F.area = z.area;
      F.y = z.y;
      for (int a = 0; a < 3; a++)
        F.n[a] = z.n[a];
      int k = 0;
      for (int i = 4; i < 10; i++)
        if (endA(i) != F.l && endB(i) != F.l)
          F.mid[k++] = i;
      for (int j = 0; j < 4; j++) {
        double s = 0;
        for (int p = 0; p < 3; p++) {
          int ia = z.local[p], ib = z.local[(p + 1) % 3],
              ic = z.local[(p + 2) % 3];
          s += g.vol * (20. / 120) * (1 + (ib == j) + (ic == j)) *
               tet::dot(z.n, g.g[ia]);
        }
        for (int i : F.mid)
          for (int a = 0; a < 3; a++)
            b[i][j][a] += z.n[a] * s;
      }
    }
    for (int i = 0; i < 10; i++)
      for (int j = 0; j < 4; j++) {
        auto &v = B0[slot(*B, t[i], t[j])];
        for (int a = 0; a < 3; a++)
          atomicAdd(&v[a], b[i][j][a]);
      }
  }
  return errs;
}
extern "C" int color(int n, int *ptr, int *idx, int *colors) {
  int ncol = 0;
  for (int i = 0; i < n; i++) {
    bool used[256]{};
    for (int p = ptr[i]; p < ptr[i + 1]; p++)
      if (idx[p] < i)
        used[colors[idx[p]]] = true;
    int c = 0;
    while (c < 256 && used[c])
      c++;
    if (c >= 256)
      return -1;
    colors[i] = c;
    ncol = std::max(ncol, c + 1);
  }
  return ncol;
}

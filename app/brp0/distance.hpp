// SPDX-License-Identifier: GPL-3.0-or-later
// Static nearest-wall search for the SST rule. Physical triangles only.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
namespace wallsearch {
using V = std::array<double, 3>;
V sub(V a, V b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
V mul(V a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
double dot(V a, V b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V cross(V a, V b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
struct Tri {
  V x[3], center, normal;
  double dist2(V p) const {
    bool inside = true;
    double best = INFINITY;
    for (int i = 0; i < 3; i++) {
      V a = sub(p, x[i]), e = sub(x[(i + 1) % 3], x[i]);
      if (dot(cross(e, a), normal) < 0)
        inside = false;
      V r = sub(a, mul(e, std::clamp(dot(a, e) / dot(e, e), 0., 1.)));
      best = std::min(best, dot(r, r));
    }
    double h = dot(sub(p, x[0]), normal);
    return inside ? h * h : best;
  }
};
struct Box {
  V lo, hi;
  int first, end, l = -1, r = -1;
  double bound(V p) const {
    double d = 0;
    for (int j = 0; j < 3; j++) {
      double a = std::max({0., lo[j] - p[j], p[j] - hi[j]});
      d += a * a;
    }
    return d;
  }
};
struct Tree {
  std::vector<Tri> f;
  std::vector<Box> nodes;
  int build(int first, int end) {
    int id = nodes.size();
    Box b{f[first].x[0], f[first].x[0], first, end};
    for (int k = first; k < end; k++)
      for (auto x : f[k].x)
        for (int j = 0; j < 3; j++) {
          b.lo[j] = std::min(b.lo[j], x[j]);
          b.hi[j] = std::max(b.hi[j], x[j]);
        }
    nodes.push_back(b);
    if (end - first > 6) {
      V d = sub(b.hi, b.lo);
      int j = std::max_element(d.begin(), d.end()) - d.begin(),
          mid = (first + end) / 2;
      std::nth_element(f.begin() + first, f.begin() + mid, f.begin() + end,
                       [j](const Tri &a, const Tri &b) {
                         return a.center[j] < b.center[j];
                       });
      int l = build(first, mid), r = build(mid, end);
      nodes[id].l = l;
      nodes[id].r = r;
    }
    return id;
  }
  void query(int i, V p, double &best, int &hint) const {
    const auto &b = nodes[i];
    if (b.l < 0) {
      for (int k = b.first; k < b.end; k++)
        if (k != hint) {
          double d = f[k].dist2(p);
          if (d < best) {
            best = d;
            hint = k;
          }
        }
    } else {
      int l = b.l, r = b.r;
      double a = nodes[l].bound(p), c = nodes[r].bound(p);
      if (a > c) {
        std::swap(l, r);
        std::swap(a, c);
      }
      if (a < best)
        query(l, p, best, hint);
      if (c < best)
        query(r, p, best, hint);
    }
  }
};
extern "C" int distance(int t, const double *X, int nw, const double *F,
                        const double *q, void *out, int width, int threads) {
  try {
    if (!nw)
      return 1;
    Tree tree;
    tree.f.resize(nw);
    for (int i = 0; i < nw; i++) {
      auto &tri = tree.f[i];
      for (int j = 0; j < 3; j++)
        for (int k = 0; k < 3; k++) {
          tri.x[j][k] = F[9 * i + 3 * j + k];
          tri.center[k] += tri.x[j][k] / 3;
        }
      V n = cross(sub(tri.x[1], tri.x[0]), sub(tri.x[2], tri.x[0]));
      tri.normal = mul(n, 1 / std::sqrt(dot(n, n)));
    }
    tree.build(0, nw);
#pragma omp parallel for num_threads(threads) schedule(dynamic, 64)
    for (int e = 0; e < t; e++) {
      int hint = 0;
      for (int j = 0; j < 24; j++) {
        V p{};
        for (int k = 0; k < 4; k++)
          for (int l = 0; l < 3; l++)
            p[l] += X[12 * e + 3 * k + l] * q[5 * j + k];
        double d = tree.f[hint].dist2(p);
        tree.query(0, p, d, hint);
        if (width == 4)
          static_cast<float *>(out)[24 * e + j] = std::sqrt(d);
        else
          static_cast<double *>(out)[24 * e + j] = std::sqrt(d);
      }
    }
    return 0;
  } catch (...) {
    return 1;
  }
}
} // namespace wallsearch

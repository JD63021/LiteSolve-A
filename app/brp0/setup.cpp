// SPDX-License-Identifier: GPL-3.0-or-later
#include "distance.hpp"
#include "pressure.hpp"
#include "tet_element.hpp"
extern "C" void rule(double *data) {
  for (int i = 0; i < 24; i++)
    tet::rule(i, data + 5 * i, data[5 * i + 4]);
}
extern "C" int colors(int n, const int *off, const int *col, int *label) {
  int mx = 0;
  for (int i = 0; i < n; i++) {
    bool seen[256] = {};
    for (int k = off[i]; k < off[i + 1]; k++)
      if (col[k] < i)
        seen[label[col[k]]] = true;
    int l = 0;
    while (l < 256 && seen[l])
      ++l;
    if (l == 256)
      return -1;
    label[i] = l;
    mx = std::max(mx, l);
  }
  return mx + 1;
}

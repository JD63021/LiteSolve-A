// SPDX-License-Identifier: GPL-3.0-or-later
// Algebraic aggregation of the pressure graph and symmetric V-cycle kernels.
#pragma once
#include <algorithm>
#include <cmath>

namespace brmg {
// Form small connected aggregates using strong off-diagonal couplings.
// The input graph contains the contribution of the shared face unknowns.
extern "C" int aggregates(int n, const int *row, const int *col,
                          const double *a, double theta, int *label,
                          double *strong) {
  std::fill(label, label + n, -1);
  for (int i = 0; i < n; i++) {
    double peak = 0;
    for (int j = row[i]; j < row[i + 1]; j++)
      if (i != col[j])
        peak = std::max(peak, -a[j]);
    strong[i] = theta * peak;
  }
  int count = 0;
  for (int i = 0; i < n; i++) {
    if (label[i] >= 0)
      continue;
    int size = 1;
    for (int j = row[i]; j < row[i + 1] && size < 5; j++) {
      int k = col[j];
      if (k != i && label[k] < 0 && -a[j] > 0 &&
          -a[j] >= std::max(strong[i], strong[k])) {
        label[k] = count;
        size++;
      }
    }
    if (size > 1)
      label[i] = count++;
  }
  for (int i = 0; i < n; i++)
    if (label[i] < 0) {
      double best = 0;
      int owner = -1;
      for (int j = row[i]; j < row[i + 1]; j++) {
        int k = col[j];
        if (label[k] >= 0 && -a[j] > best && -a[j] >= strong[i]) {
          best = -a[j];
          owner = label[k];
        }
      }
      label[i] = owner >= 0 ? owner : count++;
    }
  return count;
}
} // namespace brmg

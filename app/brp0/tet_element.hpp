// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
namespace tet {
inline void rule(int k, double *N, double &w) {
  if (k < 12) {
    int group = k / 4, special = k % 4;
    const double a[3] = {.3561913862225449, .877978124396166,
                         .0329863295731731};
    const double b[3] = {.2146028712591517, .0406739585346113,
                         .3223378901422757};
    const double weights[3] = {.0399227502581679, .0100772110553207,
                               .0553571815436544};
    for (int j = 0; j < 4; j++)
      N[j] = j == special ? a[group] : b[group];
    w = weights[group];
  } else if (k < 24) {
    int i = (k - 12) / 3, j = (k - 12) % 3;
    if (j >= i)
      ++j;
    for (int l = 0; l < 4; l++)
      N[l] = l == i ? .2696723314583159
                    : (l == j ? .6030056647916491 : .0636610018750175);
    w = .0482142857142857;
  } else {
    for (int j = 0; j < 4; j++)
      N[j] = .25;
    w = 0.;
  }
}
} // namespace tet

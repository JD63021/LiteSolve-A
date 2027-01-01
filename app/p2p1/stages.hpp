// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include "common.hpp"
#include <chrono>
// One stream, including all graph nodes. Marker times are nanoseconds.
// No synchronization between stages or changes to the PCG iteration count.
enum Boundary {
  START,
  CLEARED,
  MATRIX,
  INVERSED,
  RESIDUAL,
  PREDICTED,
  RHS,
  SCHUR,
  HIERARCHY,
  PCG,
  CORRECTED,
  K_MATRIX,
  K_SOLVED,
  TAU_MATRIX,
  TAU_SOLVED,
  VISCOSITY,
  END_STEP,
  NUM_MARKS
};
KERNEL void stamp(unsigned long long *marks, int index) {
#ifdef __CUDACC__
  unsigned long long now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  marks[index] = now;
#else
  marks[index] = std::chrono::duration_cast<std::chrono::nanoseconds>(
                     std::chrono::steady_clock::now().time_since_epoch())
                     .count();
#endif
}
struct Profile {
  unsigned long long *marks = nullptr;
  void mark(Boundary index) const {
    if (marks) {
      ONCE(stamp, marks, int(index));
    }
  }
  void collect(double *row, double elapsed) const {
    if (!marks)
      return;
    unsigned long long ticks[NUM_MARKS];
#ifdef __CUDACC__
    chk(cudaMemcpy(ticks, marks, sizeof(ticks), cudaMemcpyDeviceToHost));
#else
    memcpy(ticks, marks, sizeof(ticks));
#endif
    for (int i = 1; i < NUM_MARKS; i++) {
      if (ticks[i] < ticks[i - 1])
        throw std::runtime_error("stage timestamps out of order");
      row[i - 1] = double(ticks[i] - ticks[i - 1]) * 1.e-6;
    }
    if ((ticks[END_STEP] - ticks[START]) * 1.e-6 > elapsed * 1.03 + 0.02)
      throw std::runtime_error("stage times exceed the update timer");
  }
};

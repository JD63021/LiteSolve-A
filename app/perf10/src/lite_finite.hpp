// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
#include <cmath>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define LITE_MATH_HD __host__ __device__
#else
#define LITE_MATH_HD
#endif

namespace lite_math {
// MSVC's std::isfinite may resolve to a host-only template under NVCC.
// A float or double is nonfinite exactly when every exponent bit is set.
LITE_MATH_HD inline bool finite_value(float value) {
#ifdef __CUDA_ARCH__
    return (__float_as_uint(value) & 0x7f800000u) != 0x7f800000u;
#else
    return std::isfinite(value);
#endif
}

LITE_MATH_HD inline bool finite_value(double value) {
#ifdef __CUDA_ARCH__
    return (__double_as_longlong(value) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
#else
    return std::isfinite(value);
#endif
}
} // namespace lite_math

#undef LITE_MATH_HD

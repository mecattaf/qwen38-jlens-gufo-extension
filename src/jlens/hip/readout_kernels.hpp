// SPDX-License-Identifier: Apache-2.0
// Row kernels of the device readout (plan 1.5/1.6): the hi/lo binary16 split
// of FP32 rows, the row RMSNorm with scale, the logit softcap and the row
// logsumexp. The RMSNorm follows the shape of the donor's RmsNorm in
// gemmascope-gufo-extension src/hip/kernels.hip.cpp at c4443ed (MIT).
#ifndef JLENS_HIP_READOUT_KERNELS_HPP_
#define JLENS_HIP_READOUT_KERNELS_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace jlens::rocm {

/// hi = binary16(x), lo = binary16(x - float(hi)), so hi + lo carries about
/// 22 bits of x. Every element whose hi or lo is not finite (input beyond the
/// binary16 range, inf or NaN) adds one to *overflow.
void SplitHalf(const float* x, __half* hi, __half* lo, std::size_t count,
               std::uint32_t* overflow, hipStream_t stream);

/// y[r] = y[r] * rsqrt(mean(y[r]^2) + eps) * weight * scale, in place.
void RmsNormScale(float* y, const float* weight, std::uint32_t rows,
                  std::uint32_t dim, float eps, float scale,
                  hipStream_t stream);

/// z = cap * tanh(z / cap) over `count` values, in place.
void Softcap(float* z, std::size_t count, float cap, hipStream_t stream);

/// lse[r] = log(sum_j exp(z[r][j])) for z [rows][n]. Every non-finite z adds
/// one to *nonfinite.
void LogSumExp(const float* z, float* lse, std::uint32_t rows, std::uint32_t n,
               std::uint32_t* nonfinite, hipStream_t stream);

}  // namespace jlens::rocm

#endif  // JLENS_HIP_READOUT_KERNELS_HPP_

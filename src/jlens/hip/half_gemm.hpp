// SPDX-License-Identifier: MIT
// The binary16 dense GEMM of the jacobian-lens readout. Adapted from
// gemmascope-gufo-extension src/hip/half_gemm.hpp at c4443ed (MIT, mecattaf)
// and, through it, franzmoca/gemma4-gufo-extension (MIT, Francesco Moca) and
// the Gufo fork's feat/gemma kernels (MIT, gufo contributors); see
// half_gemm.hip.cpp and UPSTREAM.md.
#ifndef JLENS_HIP_HALF_GEMM_HPP_
#define JLENS_HIP_HALF_GEMM_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace jlens::rocm {

/// F16 activation rows x[batch][k] against binary16 weights w[m][k] (row
/// major, k * 2 bytes per row, 16-byte aligned), F32 accumulation in two K16
/// chains. out is [batch][m]. With `accumulate` the product is added to out
/// instead of replacing it. Batches from `wide_from` rows take 128 x 128
/// tiles, with identical results. Unsupported shapes (k % 32 != 0) launch
/// nothing and return false.
bool HalfGemm(const void* w, const __half* x, float* out, std::size_t batch,
              std::size_t m, std::size_t k, bool accumulate,
              hipStream_t stream, std::size_t wide_from = 1024);

}  // namespace jlens::rocm

#endif  // JLENS_HIP_HALF_GEMM_HPP_

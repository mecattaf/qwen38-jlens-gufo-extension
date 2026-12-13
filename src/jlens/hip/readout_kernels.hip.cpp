// SPDX-License-Identifier: Apache-2.0
// Row kernels of the device readout; see readout_kernels.hpp. Built with
// strict floating point (no fast math, no contraction) so the hi/lo split
// and the reductions are not rearranged.
#include "src/jlens/hip/readout_kernels.hpp"

#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>

namespace jlens::rocm {
namespace {

constexpr unsigned kThreads = 256;

__global__ void SplitKernel(const float* x, __half* hi, __half* lo,
                            std::size_t count, std::uint32_t* overflow) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i >= count) {
    return;
  }
  const float v = x[i];
  const __half h = __float2half(v);
  const float residual = v - __half2float(h);
  const __half l = __float2half(residual);
  hi[i] = h;
  lo[i] = l;
  const bool bad = !isfinite(__half2float(h)) || !isfinite(__half2float(l));
  if (bad && overflow != nullptr) {
    atomicAdd(overflow, 1U);
  }
}

__device__ float BlockSum(float v, float* scratch) {
  scratch[threadIdx.x] = v;
  __syncthreads();
  for (unsigned s = kThreads / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      scratch[threadIdx.x] += scratch[threadIdx.x + s];
    }
    __syncthreads();
  }
  const float total = scratch[0];
  __syncthreads();
  return total;
}

__device__ float BlockMax(float v, float* scratch) {
  scratch[threadIdx.x] = v;
  __syncthreads();
  for (unsigned s = kThreads / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      scratch[threadIdx.x] = fmaxf(scratch[threadIdx.x],
                                   scratch[threadIdx.x + s]);
    }
    __syncthreads();
  }
  const float top = scratch[0];
  __syncthreads();
  return top;
}

__global__ void RmsNormScaleKernel(float* y, const float* weight,
                                   std::uint32_t dim, float eps, float scale) {
  __shared__ float scratch[kThreads];
  float* row = y + static_cast<std::size_t>(blockIdx.x) * dim;
  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < dim; i += kThreads) {
    sum += row[i] * row[i];
  }
  const float total = BlockSum(sum, scratch);
  const float inv = rsqrtf(total / static_cast<float>(dim) + eps);
  for (std::uint32_t i = threadIdx.x; i < dim; i += kThreads) {
    row[i] = (row[i] * inv * weight[i]) * scale;
  }
}

__global__ void SoftcapKernel(float* z, std::size_t count, float cap) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    z[i] = cap * tanhf(z[i] / cap);
  }
}

__global__ void LogSumExpKernel(const float* z, float* lse, std::uint32_t n,
                                std::uint32_t* nonfinite) {
  __shared__ float scratch[kThreads];
  const float* row = z + static_cast<std::size_t>(blockIdx.x) * n;
  float top = -INFINITY;
  std::uint32_t bad = 0;
  for (std::uint32_t i = threadIdx.x; i < n; i += kThreads) {
    const float v = row[i];
    if (isfinite(v)) {
      top = fmaxf(top, v);
    } else {
      ++bad;
    }
  }
  if (bad != 0 && nonfinite != nullptr) {
    atomicAdd(nonfinite, bad);
  }
  top = BlockMax(top, scratch);
  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < n; i += kThreads) {
    const float v = row[i];
    if (isfinite(v)) {
      sum += expf(v - top);
    }
  }
  const float total = BlockSum(sum, scratch);
  if (threadIdx.x == 0) {
    lse[blockIdx.x] = top + logf(total);
  }
}

unsigned Blocks(std::size_t count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

}  // namespace

void SplitHalf(const float* x, __half* hi, __half* lo, std::size_t count,
               std::uint32_t* overflow, hipStream_t stream) {
  if (count == 0) {
    return;
  }
  hipLaunchKernelGGL(SplitKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, hi, lo, count, overflow);
}

void RmsNormScale(float* y, const float* weight, std::uint32_t rows,
                  std::uint32_t dim, float eps, float scale,
                  hipStream_t stream) {
  if (rows == 0 || dim == 0) {
    return;
  }
  hipLaunchKernelGGL(RmsNormScaleKernel, dim3(rows), dim3(kThreads), 0, stream,
                     y, weight, dim, eps, scale);
}

void Softcap(float* z, std::size_t count, float cap, hipStream_t stream) {
  if (count == 0) {
    return;
  }
  hipLaunchKernelGGL(SoftcapKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, z, count, cap);
}

void LogSumExp(const float* z, float* lse, std::uint32_t rows, std::uint32_t n,
               std::uint32_t* nonfinite, hipStream_t stream) {
  if (rows == 0 || n == 0) {
    return;
  }
  hipLaunchKernelGGL(LogSumExpKernel, dim3(rows), dim3(kThreads), 0, stream, z,
                     lse, n, nonfinite);
}

}  // namespace jlens::rocm

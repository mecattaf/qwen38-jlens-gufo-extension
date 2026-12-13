// SPDX-License-Identifier: Apache-2.0
// Device (HIP, gfx1151) readout of the jacobian lens (plan 1.5, 1.6, 1.7).
// There is no CPU serving path: failures throw std::runtime_error carrying
// the HIP status.
#ifndef JLENS_READOUT_HIP_HPP_
#define JLENS_READOUT_HIP_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "src/jlens/api.hpp"

namespace jlens {

struct HipOptions {
  /// J matrices kept on the device (least recently used leaves first).
  /// 0 keeps every layer the lens has.
  std::size_t max_resident_layers{0};
  /// Rows per device chunk, 1..256.
  std::size_t chunk_rows{256};
  /// HIP device ordinal; -1 uses the current device.
  int device{-1};
  /// Host threads for the top-k selection; 0 picks min(16, cores).
  unsigned top_k_threads{0};
  /// true: each FP32 row is split into two binary16 halves (hi + lo) and both
  /// go through the GEMM, about 22 bits of the row against the binary16
  /// weights, twice the weight traffic. false: one binary16 narrowing (the
  /// activations lose about 11 bits), for speed measurements only.
  bool split_activations{true};
};

/// J(layer) as d_model * d_model fp16 bits, row-major; the span must stay
/// valid for the life of the readout (an mmap).
using LensLayerSource = std::function<std::span<const std::uint16_t>(std::uint32_t)>;

/// The device readout over an in-memory layer source. `source_layers` names
/// the layers `layer_source` can serve; the anchor layer needs no matrix.
/// Uploads the unembedding and the norm weight now, J layers on first use.
std::unique_ptr<Readout> CreateHip(std::size_t d_model,
                                   std::vector<std::uint32_t> source_layers,
                                   LensLayerSource layer_source,
                                   const HeadSpec& head,
                                   const HipOptions& options = {});

/// The device readout over a lens file. `lens` must outlive the result.
inline std::unique_ptr<Readout> CreateHip(const LensFile& lens,
                                          const HeadSpec& head,
                                          const HipOptions& options = {}) {
  return CreateHip(
      lens.d_model, lens.source_layers,
      [&lens](std::uint32_t layer) { return lens.J(layer); }, head, options);
}

}  // namespace jlens

#endif  // JLENS_READOUT_HIP_HPP_

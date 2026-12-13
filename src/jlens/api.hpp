// SPDX-License-Identifier: Apache-2.0
// Interfaces shared by the jacobian-lens engine pieces (plan section 1.6).
// Base-agnostic: the Muse-Glimmer family reuses this directory unchanged.
#ifndef JLENS_API_HPP_
#define JLENS_API_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace jlens {
struct LensImpl;             // the mapped archive and layer table (lens.hpp)
struct LensFile {            // owns the mmap
  std::size_t d_model; std::size_t n_prompts;
  std::vector<std::uint32_t> source_layers;
  std::span<const std::uint16_t> J(std::uint32_t layer) const;   // d_model*d_model fp16 bits, row-major
  static LensFile Open(const std::string& path);                 // throws std::runtime_error with a precise message
  std::shared_ptr<const LensImpl> impl;                          // owns the mmap (added by jlens-core; no signature changed)
};
struct HeadSpec {            // device or host pointers are owned by the implementer
  std::size_t d_model; std::size_t vocab;
  std::vector<float> norm_weight; float norm_eps;
  float output_scale{1.0F};  // Glimmer: multiplier before the unembedding
  float logit_softcap{0.0F}; // Glimmer: cap * tanh(logit / cap); 0 = off
  std::span<const std::uint16_t> unembed_f16;                    // vocab*d_model, row-major
  std::uint32_t anchor_layer;                                    // readout with J = I
};
struct Activations { std::size_t rows, width; std::vector<std::uint32_t> layers; std::vector<float> values; }; // [token][layer][width]
class ActivationSource { public: virtual ~ActivationSource() = default;
  virtual std::size_t LayerCount() const = 0; virtual std::size_t Width() const = 0;
  virtual bool LayerSelect() const = 0;                          // false on a stock host
  virtual Activations Encode(std::span<const std::uint32_t> tokens, std::span<const std::uint32_t> layers) = 0; };
struct ReadoutRow { std::uint32_t layer, position; std::vector<std::uint32_t> ids; std::vector<float> logits, logprobs; };
class Readout { public: virtual ~Readout() = default;           // CreateReference(...) and CreateHip(...)
  virtual std::vector<ReadoutRow> Run(const Activations&, std::span<const std::uint32_t> positions, std::size_t top_k) = 0; };
}  // namespace jlens

#endif  // JLENS_API_HPP_

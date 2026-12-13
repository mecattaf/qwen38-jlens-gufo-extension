// SPDX-License-Identifier: Apache-2.0
// The readout head of Qwen3.8-27B from its GGUF: the final RMSNorm weight and
// epsilon and the untied unembedding (lm_head), dequantized to binary16 with
// Gufo's public GGML dequantizers whatever the tensor's storage type.
//
// Tensor names and the epsilon follow core's Qwen binding (v0.41.0
// src/models/qwen/weights.cpp: output_norm.weight, output.weight, falling
// back to token_embd.weight when the head is tied; the RMSNorm epsilon is
// core's 1e-6 unless the file records one). The GGUF norm weight is the
// multiplier itself: llama.cpp's converter folds Qwen3.5's (1 + weight) into
// the stored tensor, and core multiplies by it as stored.
#ifndef QWEN38_JLENS_HEAD_GGUF_HPP_
#define QWEN38_JLENS_HEAD_GGUF_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <string>
#include <string_view>
#include <vector>

#include "src/jlens/api.hpp"

namespace gufo::models::qwen38_jlens {

/// core's RMSNorm epsilon for Qwen (prefill_chunk.cpp, decode_step.cpp).
inline constexpr float kQwenDefaultRmsEps = 1e-6F;

class QwenHead;

/// Reads the head from an open Qwen GGUF. `anchor_layer` is the last decoder
/// layer (block_count minus embedded MTP layers, minus one); output_scale is
/// 1 and logit_softcap 0 (Qwen3.8 has neither). Throws std::runtime_error
/// with the tensor and reason for a missing tensor, a wrong shape or a
/// storage type the dequantizers do not handle.
[[nodiscard]] QwenHead LoadQwenHead(const gufo::core::GgufReader& reader);

/// A loaded head. Owns the binary16 unembedding that Spec().unembed_f16
/// views; moving keeps that view valid, copying is not allowed.
class QwenHead {
public:
  QwenHead() = default;
  QwenHead(const QwenHead&) = delete;
  QwenHead& operator=(const QwenHead&) = delete;
  QwenHead(QwenHead&&) noexcept = default;
  QwenHead& operator=(QwenHead&&) noexcept = default;

  [[nodiscard]] const jlens::HeadSpec& Spec() const { return spec_; }
  /// GGUF tensor names and storage types the head came from.
  [[nodiscard]] const std::string& UnembedTensor() const {
    return unembed_tensor_;
  }
  [[nodiscard]] std::string_view UnembedType() const { return unembed_type_; }
  [[nodiscard]] std::string_view NormType() const { return norm_type_; }
  /// Whether the epsilon came from the file (else core's default).
  [[nodiscard]] bool EpsFromFile() const { return eps_from_file_; }
  [[nodiscard]] std::size_t DecoderLayers() const { return decoder_layers_; }

private:
  friend QwenHead LoadQwenHead(const gufo::core::GgufReader& reader);
  std::vector<std::uint16_t> unembed_;
  jlens::HeadSpec spec_{};
  std::string unembed_tensor_;
  std::string_view unembed_type_;
  std::string_view norm_type_;
  bool eps_from_file_{false};
  std::size_t decoder_layers_{0};
};

/// The same, opening `gguf_path`.
[[nodiscard]] QwenHead LoadQwenHead(const std::string& gguf_path);

/// IEEE binary32 to binary16 bits, round to nearest even; overflow to
/// infinity, NaN kept quiet.
[[nodiscard]] std::uint16_t FloatToHalfBits(float value) noexcept;

}  // namespace gufo::models::qwen38_jlens

/// For tools (tools/jlens_readout_probe): the head of `gguf_path` as a plain
/// HeadSpec, the signature plan section 3 fixed. The binary16 unembedding it
/// views is kept until the process exits. The provider uses the owning
/// gufo::models::qwen38_jlens::QwenHead instead.
[[nodiscard]] jlens::HeadSpec LoadQwenHead(const std::string& gguf_path);

#endif  // QWEN38_JLENS_HEAD_GGUF_HPP_

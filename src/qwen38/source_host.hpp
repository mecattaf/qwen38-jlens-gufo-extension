// SPDX-License-Identifier: Apache-2.0
// Residual activations of Qwen3.8-27B from Gufo's own in-tree Qwen runner,
// read through the public text API (<gufo/ext/text.hpp>):
// FindTextProvider / ProbeTextProvider create the runner, and
// TextModelRunner::EncodeHiddenStates returns the residual stream.
//
// One source tree serves two hosts. A host whose TextHiddenStateRequest has
// `layers` (hidden-state layer selection) returns any set of decoder layers;
// a stock host returns the last layer only. The switch is the C++ concept
// HasLayerSelect, evaluated at compile time, plus the runner's reported
// layer_count at run time.
#ifndef QWEN38_JLENS_SOURCE_HOST_HPP_
#define QWEN38_JLENS_SOURCE_HOST_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "src/jlens/api.hpp"

namespace gufo::models::qwen38_jlens {

/// The core text provider that runs Qwen3.8-27B (v0.41.0: "qwen27-q4" serves
/// both the Q4 and the Q8 GGUF).
inline constexpr std::string_view kCoreProviderId = "qwen27-q4";

/// The host change that adds hidden-state layer selection. Named in the
/// stock-host error; replace with the pull-request number once it is open.
inline constexpr std::string_view kLayerSelectHostChange =
    "gufo-org/gufo PR \"feat(ext): select decoder layers for text "
    "hidden-state encoding\"";

/// True for a host type with hidden-state layer selection.
template<class R>
concept HasLayerSelect = requires(R r) { r.layers; };

/// Whether the <gufo/ext/text.hpp> this file was compiled against has layer
/// selection.
inline constexpr bool kHostHeaderHasLayerSelect =
    HasLayerSelect<gufo::ext::TextHiddenStateRequest>;

/// The error a stock host gives for any layer other than its last.
[[nodiscard]] std::string StockHostLayerError(std::uint32_t anchor_layer);

/// Decoder layers of a Qwen GGUF as core counts them: `<arch>.block_count`
/// minus the embedded MTP layers (`<arch>.nextn_predict_layers`). Zero when
/// the file names no block count.
[[nodiscard]] std::size_t QwenDecoderLayerCount(
    const gufo::core::GgufReader& reader);

struct HostSourceOptions {
  std::string model_path;
  /// Opened from model_path when null.
  std::shared_ptr<const gufo::core::GgufReader> reader;
  /// Context of the runner (the longest prompt the lens reads).
  std::uint32_t max_context{512};
  std::size_t session_count{1};
  std::string provider_id{kCoreProviderId};
};

class HostActivationSource final : public jlens::ActivationSource {
public:
  /// Resolves the provider (ProbeTextProvider on the file, then
  /// FindTextProvider(options.provider_id)) and creates its runner. Throws
  /// std::runtime_error naming the reason when the provider is missing, does
  /// not accept the file, cannot create a runner in this build, or the runner
  /// offers no hidden-state encoding.
  [[nodiscard]] static std::unique_ptr<HostActivationSource> Create(
      const HostSourceOptions& options);

  /// Wraps a runner that offers hidden-state encoding. `model_layers` is the
  /// decoder layer count from the model file; a runner that reports its own
  /// layer_count overrides it. Throws std::invalid_argument without an
  /// encoding or layers.
  HostActivationSource(std::shared_ptr<const gufo::ext::TextModelRunner> runner,
                       std::size_t model_layers, std::string provider_id = {});

  [[nodiscard]] std::size_t LayerCount() const override { return layers_; }
  [[nodiscard]] std::size_t Width() const override { return width_; }
  [[nodiscard]] bool LayerSelect() const override { return layer_select_; }
  /// `[token][layer][width]` for `layers` (strictly ascending, each below
  /// LayerCount()). Throws std::invalid_argument for an invalid request,
  /// including any layer but the last on a stock host, and
  /// std::runtime_error when the runner fails.
  [[nodiscard]] jlens::Activations Encode(
      std::span<const std::uint32_t> tokens,
      std::span<const std::uint32_t> layers) override;

  [[nodiscard]] std::size_t MaxTokens() const { return max_tokens_; }
  [[nodiscard]] std::uint32_t AnchorLayer() const {
    return static_cast<std::uint32_t>(layers_ - 1);
  }
  [[nodiscard]] const std::string& ProviderId() const { return provider_id_; }

private:
  std::shared_ptr<const gufo::ext::TextModelRunner> runner_;
  std::string provider_id_;
  std::size_t layers_{0};
  std::size_t width_{0};
  std::size_t max_tokens_{0};
  bool layer_select_{false};
};

}  // namespace gufo::models::qwen38_jlens

#endif  // QWEN38_JLENS_SOURCE_HOST_HPP_

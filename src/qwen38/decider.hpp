// SPDX-License-Identifier: Apache-2.0
// The /v1/systemone decision runner of qwen38_jlens: parses a request,
// tokenizes it, reads the residual stream from the activation source and
// hands it to the readout. Host code only; the source and the readout are
// interfaces (src/jlens/api.hpp), so tests run it with fakes on the CPU.
//
// Contract (docs/CONTRACT.md):
//   {"op":"info"}
//   {"op":"lens", one of "text" | "messages" | "tokens",
//    "layers": [..] | "all", "positions": "last" | "all" | [..], "top_k": 10,
//    "add_generation_prompt": true, "enable_thinking": true}   (last two with
//    messages only)
// Layer `anchor_layer` reads out the residual itself (J = identity).
#ifndef QWEN38_JLENS_DECIDER_HPP_
#define QWEN38_JLENS_DECIDER_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/decision.hpp>
#include <gufo/ext/json.hpp>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/jlens/api.hpp"
#include "src/qwen38/prompt.hpp"

namespace gufo::models::qwen38_jlens {

inline constexpr std::string_view kModelId = "qwen3.8-27b-jlens";

struct Limits {
  std::size_t max_tokens{512};
  /// layers x positions per request.
  std::size_t max_rows{16384};
  std::size_t max_top_k{64};
  std::size_t default_top_k{10};
};

struct LensInfo {
  std::string file;  ///< file name, no directory
  std::size_t d_model{0};
  std::size_t n_prompts{0};
  std::vector<std::uint32_t> source_layers;
};

struct BaseInfo {
  std::string file;          ///< GGUF file name, no directory
  std::string quantization;  ///< GgufReader::GetQuantizationLabel()
  std::string unembed_type;  ///< storage type of the GGUF unembedding
  std::string provider;      ///< core text provider id
};

struct DeciderParts {
  /// Whatever the readout reads from (the lens mapping, the head buffers):
  /// released after the readout and the source.
  std::shared_ptr<const void> resources;
  std::unique_ptr<jlens::ActivationSource> source;
  std::unique_ptr<jlens::Readout> readout;
  std::unique_ptr<QwenPrompt> prompt;
  std::size_t d_model{0};
  std::size_t vocab{0};
  std::uint32_t anchor_layer{0};
  LensInfo lens;
  BaseInfo base;
  Limits limits;
};

class LensDecider final : public gufo::ext::DecisionRunner {
public:
  /// Throws std::invalid_argument when the parts disagree (width, layers,
  /// vocabulary) or one is missing.
  explicit LensDecider(DeciderParts parts);

  [[nodiscard]] gufo::json::Value Decide(
      const gufo::json::Value& request) override;
  [[nodiscard]] std::string ModelId() const override {
    return std::string(kModelId);
  }

  /// Layers a request without "layers" reads: every source layer and the
  /// anchor on a host with layer selection, the anchor alone otherwise.
  [[nodiscard]] std::vector<std::uint32_t> DefaultLayers() const;

private:
  [[nodiscard]] gufo::json::Value Info() const;
  [[nodiscard]] gufo::json::Value Lens(const gufo::json::Value& request);
  [[nodiscard]] std::vector<std::uint32_t> RequestTokens(
      const gufo::json::Value& request) const;
  [[nodiscard]] std::vector<std::uint32_t> RequestLayers(
      const gufo::json::Value& request) const;
  [[nodiscard]] std::vector<std::uint32_t> AllLayers() const;

  DeciderParts parts_;
};

}  // namespace gufo::models::qwen38_jlens

#endif  // QWEN38_JLENS_DECIDER_HPP_

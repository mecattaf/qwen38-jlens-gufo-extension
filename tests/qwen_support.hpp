// SPDX-License-Identifier: Apache-2.0
// Test helpers for the Qwen side of qwen38_jlens: checks, an in-memory GGUF
// writer, a tiny byte-level tokenizer, a fake core text runner, a fake
// activation source and a scalar readout used as the oracle.
//
// PlainRunner is Gufo v0.41.0's tests/extensions/
// ext_text_hidden_states_contract_test.cpp PlainRunner (MIT,
// LICENSES/gufo.txt): the smallest complete text runner.
#ifndef QWEN38_JLENS_TESTS_QWEN_SUPPORT_HPP_
#define QWEN38_JLENS_TESTS_QWEN_SUPPORT_HPP_

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/families/qwen/text/tokenizer.hpp>
#include <gufo/ext/text.hpp>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/jlens/api.hpp"
#include "src/qwen38/source_host.hpp"

namespace qwen38_test {

inline int failures = 0;

inline void Expect(bool condition, const std::string& what) {
  if (!condition) {
    ++failures;
    std::fprintf(stderr, "FAILED: %s\n", what.c_str());
  }
}

inline int Finish(const char* name) {
  if (failures == 0) {
    std::printf("%s: all checks passed\n", name);
    return 0;
  }
  std::fprintf(stderr, "%s: %d check(s) failed\n", name, failures);
  return 1;
}

// Runs `body` and returns the message of the exception of type E it throws,
// or nullopt when it throws nothing or something else.
template<class E, class F>
std::optional<std::string> Throws(F&& body) {
  try {
    body();
  } catch (const E& e) {
    return std::string(e.what());
  } catch (...) {
    return std::nullopt;
  }
  return std::nullopt;
}

// ---------------------------------------------------------------- GGUF ----

class GgufBuilder {
public:
  GgufBuilder& Str(std::string key, std::string value) {
    Kv(key, 8);
    String(kv_, value);
    ++kvs_;
    return *this;
  }
  GgufBuilder& U32(std::string key, std::uint32_t value) {
    Kv(key, 4);
    Pod(kv_, value);
    ++kvs_;
    return *this;
  }
  GgufBuilder& F32(std::string key, float value) {
    Kv(key, 6);
    Pod(kv_, value);
    ++kvs_;
    return *this;
  }
  // `dims` in GGUF order (row length first); `type` a GgmlType value.
  GgufBuilder& Tensor(std::string name, std::vector<std::uint64_t> dims,
                      std::uint32_t type, std::vector<std::uint8_t> bytes) {
    tensors_.push_back({std::move(name), std::move(dims), type, std::move(bytes)});
    return *this;
  }

  [[nodiscard]] std::vector<std::uint8_t> Build() const {
    std::vector<std::uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    Pod(out, std::uint32_t{3});
    Pod(out, static_cast<std::uint64_t>(tensors_.size()));
    Pod(out, static_cast<std::uint64_t>(kvs_));
    out.insert(out.end(), kv_.begin(), kv_.end());
    std::uint64_t offset = 0;
    for (const auto& t : tensors_) {
      String(out, t.name);
      Pod(out, static_cast<std::uint32_t>(t.dims.size()));
      for (const auto d : t.dims)
        Pod(out, d);
      Pod(out, t.type);
      Pod(out, offset);
      offset += Aligned(t.bytes.size());
    }
    out.resize(Aligned(out.size()), 0);
    for (const auto& t : tensors_) {
      out.insert(out.end(), t.bytes.begin(), t.bytes.end());
      out.resize(Aligned(out.size()), 0);
    }
    return out;
  }

private:
  struct TensorData {
    std::string name;
    std::vector<std::uint64_t> dims;
    std::uint32_t type;
    std::vector<std::uint8_t> bytes;
  };
  static std::size_t Aligned(std::size_t n) { return (n + 31) / 32 * 32; }
  template<class T>
  static void Pod(std::vector<std::uint8_t>& out, T value) {
    const auto* p = reinterpret_cast<const std::uint8_t*>(&value);
    out.insert(out.end(), p, p + sizeof(T));
  }
  static void String(std::vector<std::uint8_t>& out, const std::string& s) {
    Pod(out, static_cast<std::uint64_t>(s.size()));
    out.insert(out.end(), s.begin(), s.end());
  }
  void Kv(const std::string& key, std::uint32_t type) {
    String(kv_, key);
    Pod(kv_, type);
  }
  std::vector<std::uint8_t> kv_;
  std::size_t kvs_{0};
  std::vector<TensorData> tensors_;
};

// A reader over `bytes`, which must outlive it.
inline std::shared_ptr<const gufo::core::GgufReader> OpenGguf(
    const std::vector<std::uint8_t>& bytes) {
  std::string error;
  auto reader =
      gufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size(), &error);
  if (!reader)
    throw std::runtime_error("test GGUF does not parse: " + error);
  return reader;
}

template<class T>
std::vector<std::uint8_t> Bytes(const std::vector<T>& values) {
  std::vector<std::uint8_t> out(values.size() * sizeof(T));
  std::memcpy(out.data(), values.data(), out.size());
  return out;
}

// ----------------------------------------------------------- tokenizer ----

// GPT-2 byte-to-unicode table, as Qwen's byte-level BPE vocabulary spells
// its 256 byte tokens.
inline std::string ByteToken(std::uint8_t byte) {
  std::uint32_t code = byte;
  const bool printable = (byte >= 33 && byte <= 126) ||
                         (byte >= 161 && byte <= 172) || (byte >= 174);
  if (!printable) {
    std::uint32_t n = 0;
    for (std::uint32_t b = 0; b < byte; ++b) {
      const bool p = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
      if (!p)
        ++n;
    }
    code = 256 + n;
  }
  std::string out;
  if (code < 0x80) {
    out.push_back(static_cast<char>(code));
  } else {
    out.push_back(static_cast<char>(0xC0 | (code >> 6)));
    out.push_back(static_cast<char>(0x80 | (code & 0x3F)));
  }
  return out;
}

inline constexpr std::uint32_t kTinyEndOfText = 256;
inline constexpr std::uint32_t kTinyImStart = 257;
inline constexpr std::uint32_t kTinyImEnd = 258;
inline constexpr std::size_t kTinyVocab = 259;

// 256 byte tokens (id = byte value), no merges, and the three ChatML
// control tokens.
inline std::unique_ptr<gufo::tokenization::QwenTokenizer> TinyTokenizer() {
  std::vector<std::string> tokens;
  for (int b = 0; b < 256; ++b)
    tokens.push_back(ByteToken(static_cast<std::uint8_t>(b)));
  tokens.emplace_back("<|endoftext|>");
  tokens.emplace_back("<|im_start|>");
  tokens.emplace_back("<|im_end|>");
  const std::unordered_map<std::string, std::uint32_t> special{
      {"<|endoftext|>", kTinyEndOfText},
      {"<|im_start|>", kTinyImStart},
      {"<|im_end|>", kTinyImEnd}};
  std::string error;
  auto tokenizer = gufo::tokenization::QwenTokenizer::CreateFromVocabulary(
      tokens, {}, special, &error);
  if (!tokenizer)
    throw std::runtime_error("tiny tokenizer: " + error);
  return tokenizer;
}

// -------------------------------------------------------- activations ----

// Exact in binary32: multiples of 1/64 below 2^17.
inline float FakeValue(std::uint32_t token, std::uint32_t layer,
                       std::size_t column) {
  return static_cast<float>(token % 97U) * 0.25F +
         static_cast<float>(layer) * 8.0F + static_cast<float>(column) / 64.0F -
         static_cast<float>(column % 3U);
}

// ------------------------------------------------------ fake text runner ----

class PlainRunner : public gufo::ext::TextModelRunner {
public:
  [[nodiscard]] gufo::ext::TextRunnerDescriptor Descriptor() const override {
    gufo::ext::TextRunnerDescriptor descriptor;
    descriptor.model_id = "plain";
    descriptor.state_abi = "plain";
    descriptor.max_context = 8;
    return descriptor;
  }
  [[nodiscard]] gufo::ext::TextRunnerResourceClaim ResourceClaim()
      const override {
    return {};
  }
  [[nodiscard]] std::vector<gufo::ext::TextExecutionPlan> SupportedPlans()
      const override {
    return {{}};
  }
  [[nodiscard]] std::vector<gufo::ext::TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return std::vector<gufo::ext::TextRunnerToken>(text.size(), 1);
  }
  [[nodiscard]] std::optional<std::vector<gufo::ext::TextRunnerToken>>
  RenderAndTokenize(const gufo::ext::ChatRequest&) const override {
    return std::nullopt;
  }
  [[nodiscard]] std::string Decode(
      std::span<const gufo::ext::TextRunnerToken>) const override {
    return {};
  }
  [[nodiscard]] std::unique_ptr<gufo::ext::ComponentCacheResources>
  CreateComponentCacheResources(gufo::cache::ResourceLedger&,
                                std::size_t) const override {
    throw std::logic_error("not used");
  }
  [[nodiscard]] std::unique_ptr<gufo::ext::TextRunnerState> BindComponentState(
      gufo::cache::Adapter&, gufo::cache::Slot&) const override {
    throw std::logic_error("not used");
  }
  void ReconcileComponentState(gufo::ext::TextRunnerState&,
                               std::size_t) const override {
    throw std::logic_error("not used");
  }
  [[nodiscard]] gufo::ext::TextPrefillStep Prefill(
      gufo::ext::TextRunnerState&, std::span<const gufo::ext::TextRunnerToken>,
      std::size_t, std::size_t) const override {
    throw std::logic_error("not used");
  }
  [[nodiscard]] gufo::ext::TextDecodeSelection SelectNext(
      gufo::ext::TextRunnerState&,
      gufo::sampling::SamplerState&) const override {
    throw std::logic_error("not used");
  }
  void Advance(gufo::ext::TextRunnerState&,
               gufo::ext::TextRunnerToken) const override {
    throw std::logic_error("not used");
  }
  [[nodiscard]] std::size_t CheckpointPosition(
      const gufo::ext::TextRunnerState&) const override {
    return 0;
  }
};

// Host-type accessors that compile on a stock and a layer-selecting host.
template<class E>
void SetLayerCount(E& encoding, std::size_t count) {
  if constexpr (requires(E& e) { e.layer_count; })
    encoding.layer_count = count;
  else
    (void)count;
}
template<class R>
std::vector<std::uint32_t> RequestedLayers(const R& request) {
  if constexpr (requires(const R& r) { r.layers; })
    return {request.layers.begin(), request.layers.end()};
  else
    return {};
}
template<class S>
void SetStateLayers(S& states, std::span<const std::uint32_t> layers) {
  if constexpr (requires(S& s) { s.layers; })
    states.layers.assign(layers.begin(), layers.end());
  else
    (void)layers;
}

struct FakeRunnerConfig {
  std::size_t width{16};
  std::size_t layers{4};
  std::size_t max_tokens{32};
  std::size_t vocabulary{300};
  /// False: report no layer_count, like a runner on a stock host.
  bool report_layers{true};
  /// Overrides the reported layer count when nonzero.
  std::size_t reported_layers{0};
  std::optional<gufo::ext::TextHiddenStateStatus> forced;
  std::string forced_message{"forced"};
};

struct FakeRunnerLog {
  std::size_t calls{0};
  std::vector<std::uint32_t> last_layers;
  std::vector<std::uint32_t> last_tokens;
};

// Encodes FakeValue(token, layer, column). Honours `layers` when the host
// type has it and the runner reports a layer count.
class FakeRunner final : public PlainRunner {
public:
  FakeRunner(FakeRunnerConfig config, std::shared_ptr<FakeRunnerLog> log)
      : config_(std::move(config)), log_(std::move(log)) {}

  [[nodiscard]] std::optional<gufo::ext::TextHiddenStateEncoding>
  HiddenStateEncoding() const override {
    gufo::ext::TextHiddenStateEncoding encoding{};
    encoding.width = config_.width;
    encoding.max_tokens = config_.max_tokens;
    if (config_.report_layers)
      SetLayerCount(encoding, config_.reported_layers ? config_.reported_layers
                                                      : config_.layers);
    return encoding;
  }

  [[nodiscard]] gufo::ext::TextHiddenStateStatus EncodeHiddenStates(
      const gufo::ext::TextHiddenStateRequest& request,
      gufo::ext::TextHiddenStates* states, std::string* error) const override {
    using gufo::ext::TextHiddenStateStatus;
    *states = {};
    const auto reject = [&](TextHiddenStateStatus status, std::string why) {
      if (error != nullptr)
        *error = std::move(why);
      return status;
    };
    ++log_->calls;
    log_->last_tokens.assign(request.tokens.begin(), request.tokens.end());
    log_->last_layers = RequestedLayers(request);
    if (config_.forced)
      return reject(*config_.forced, config_.forced_message);
    if (request.tokens.empty() || request.tokens.size() > config_.max_tokens)
      return reject(TextHiddenStateStatus::kInvalidInput, "token count");
    for (const auto token : request.tokens)
      if (token >= config_.vocabulary)
        return reject(TextHiddenStateStatus::kInvalidInput, "vocabulary");
    std::vector<std::uint32_t> layers = log_->last_layers;
    const bool selected = !layers.empty();
    if (selected && !config_.report_layers)
      return reject(TextHiddenStateStatus::kInvalidInput, "no selection");
    for (std::size_t i = 0; i < layers.size(); ++i)
      if (layers[i] >= config_.layers || (i > 0 && layers[i] <= layers[i - 1]))
        return reject(TextHiddenStateStatus::kInvalidInput, "layers");
    if (!selected)
      layers = {static_cast<std::uint32_t>(config_.layers - 1)};
    states->rows = request.tokens.size();
    states->width = config_.width;
    for (const auto token : request.tokens)
      for (const auto layer : layers)
        for (std::size_t c = 0; c < config_.width; ++c)
          states->values.push_back(FakeValue(token, layer, c));
    if (selected)
      SetStateLayers(*states, layers);
    if (error != nullptr)
      error->clear();
    return TextHiddenStateStatus::kOk;
  }

private:
  FakeRunnerConfig config_;
  std::shared_ptr<FakeRunnerLog> log_;
};

// ---------------------------------------------------- fake activation ----

class FakeSource final : public jlens::ActivationSource {
public:
  FakeSource(std::size_t layers, std::size_t width, bool select)
      : layers_(layers), width_(width), select_(select) {}
  [[nodiscard]] std::size_t LayerCount() const override { return layers_; }
  [[nodiscard]] std::size_t Width() const override { return width_; }
  [[nodiscard]] bool LayerSelect() const override { return select_; }
  [[nodiscard]] jlens::Activations Encode(
      std::span<const std::uint32_t> tokens,
      std::span<const std::uint32_t> layers) override {
    ++calls;
    last_layers.assign(layers.begin(), layers.end());
    const auto anchor = static_cast<std::uint32_t>(layers_ - 1);
    if (!select_ && (layers.size() != 1 || layers[0] != anchor))
      throw std::invalid_argument(
          gufo::models::qwen38_jlens::StockHostLayerError(anchor));
    jlens::Activations out;
    out.rows = tokens.size();
    out.width = width_;
    out.layers.assign(layers.begin(), layers.end());
    for (const auto token : tokens)
      for (const auto layer : layers)
        for (std::size_t c = 0; c < width_; ++c)
          out.values.push_back(FakeValue(token, layer, c));
    return out;
  }
  std::size_t calls{0};
  std::vector<std::uint32_t> last_layers;

private:
  std::size_t layers_, width_;
  bool select_;
};

// ------------------------------------------------------ scalar readout ----

inline float HalfToFloat(std::uint16_t bits) {
  return gufo::quant::Fp16ToFloat(bits);
}

// One readout row in fp32, plan section 1.6 order: y = J h (anchor: y = h);
// RMSNorm with the head's weight; output_scale; z = W_U y; softcap;
// logprob = z - logsumexp(z); top-k by logit, ties to the lower id.
inline jlens::ReadoutRow ScalarRow(
    const std::map<std::uint32_t, std::vector<float>>& J,
    const jlens::HeadSpec& head, std::uint32_t layer, std::uint32_t position,
    std::span<const float> h, std::size_t top_k) {
  const std::size_t d = head.d_model;
  std::vector<double> y(d);
  if (layer == head.anchor_layer) {
    for (std::size_t i = 0; i < d; ++i)
      y[i] = h[i];
  } else {
    const auto& m = J.at(layer);
    for (std::size_t i = 0; i < d; ++i) {
      double s = 0;
      for (std::size_t j = 0; j < d; ++j)
        s += static_cast<double>(m[i * d + j]) * h[j];
      y[i] = s;
    }
  }
  double ms = 0;
  for (const auto v : y)
    ms += v * v;
  ms /= static_cast<double>(d);
  const double r = 1.0 / std::sqrt(ms + head.norm_eps);
  for (std::size_t i = 0; i < d; ++i)
    y[i] = y[i] * r * head.norm_weight[i] * head.output_scale;
  std::vector<double> z(head.vocab);
  for (std::size_t v = 0; v < head.vocab; ++v) {
    double s = 0;
    for (std::size_t i = 0; i < d; ++i)
      s += static_cast<double>(HalfToFloat(head.unembed_f16[v * d + i])) * y[i];
    if (head.logit_softcap > 0)
      s = head.logit_softcap * std::tanh(s / head.logit_softcap);
    z[v] = s;
  }
  const double top = *std::ranges::max_element(z);
  double sum = 0;
  for (const auto v : z)
    sum += std::exp(v - top);
  const double lse = top + std::log(sum);
  std::vector<std::uint32_t> order(head.vocab);
  std::iota(order.begin(), order.end(), 0U);
  std::ranges::stable_sort(order, [&](std::uint32_t a, std::uint32_t b) {
    return z[a] > z[b];
  });
  jlens::ReadoutRow row{layer, position, {}, {}, {}};
  for (std::size_t k = 0; k < top_k; ++k) {
    row.ids.push_back(order[k]);
    row.logits.push_back(static_cast<float>(z[order[k]]));
    row.logprobs.push_back(static_cast<float>(z[order[k]] - lse));
  }
  return row;
}

class ScalarReadout final : public jlens::Readout {
public:
  ScalarReadout(std::map<std::uint32_t, std::vector<float>> J,
                jlens::HeadSpec head)
      : J_(std::move(J)), head_(std::move(head)) {}
  [[nodiscard]] std::vector<jlens::ReadoutRow> Run(
      const jlens::Activations& a, std::span<const std::uint32_t> positions,
      std::size_t top_k) override {
    ++calls;
    last_rows = a.rows;
    last_positions.assign(positions.begin(), positions.end());
    std::vector<jlens::ReadoutRow> rows;
    const std::size_t count = a.layers.size();
    // Position-major on purpose: the caller must not depend on the order.
    for (const auto p : positions)
      for (std::size_t j = 0; j < count; ++j)
        rows.push_back(ScalarRow(
            J_, head_, a.layers[j], p,
            std::span<const float>(a.values).subspan((p * count + j) * a.width,
                                                     a.width),
            top_k));
    return rows;
  }
  std::size_t calls{0};
  std::size_t last_rows{0};
  std::vector<std::uint32_t> last_positions;

private:
  std::map<std::uint32_t, std::vector<float>> J_;
  jlens::HeadSpec head_;
};

}  // namespace qwen38_test

#endif  // QWEN38_JLENS_TESTS_QWEN_SUPPORT_HPP_

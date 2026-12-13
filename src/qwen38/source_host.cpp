// SPDX-License-Identifier: Apache-2.0
// How a caller creates a core text runner and reads its hidden states follows
// Gufo v0.41.0's tests/extensions/ext_text_hidden_states_contract_test.cpp and
// tests/models/qwen/hip/text_hidden_states_test.cpp (MIT, LICENSES/gufo.txt);
// no code is copied.
#include "src/qwen38/source_host.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gufo::models::qwen38_jlens {

namespace {

using gufo::ext::TextHiddenStateStatus;

// The runner's own layer count; zero on a stock host, whose encoding has no
// such field.
template<class Encoding>
std::size_t ReportedLayerCount(const Encoding& encoding) {
  if constexpr (requires(const Encoding& e) { e.layer_count; }) {
    return encoding.layer_count;
  } else {
    (void)encoding;
    return 0;
  }
}

void ThrowOnStatus(TextHiddenStateStatus status, const std::string& error) {
  switch (status) {
    case TextHiddenStateStatus::kOk:
      return;
    case TextHiddenStateStatus::kInvalidInput:
      throw std::invalid_argument("hidden-state encoding rejected the input: " +
                                  error);
    case TextHiddenStateStatus::kCancelled:
      throw std::runtime_error("hidden-state encoding was cancelled: " + error);
    case TextHiddenStateStatus::kFailed:
      throw std::runtime_error("hidden-state encoding failed: " + error);
  }
  throw std::runtime_error("hidden-state encoding returned an unknown status");
}

// A layer-selecting request. Only instantiated with the host's own types; on
// a stock host the `if constexpr` discards the body that names `layers`.
template<class Request, class States>
jlens::Activations EncodeSelected(const gufo::ext::TextModelRunner& runner,
                                  std::span<const std::uint32_t> tokens,
                                  std::span<const std::uint32_t> layers,
                                  std::size_t width) {
  if constexpr (HasLayerSelect<Request> && HasLayerSelect<States>) {
    Request request{};
    request.tokens = tokens;
    request.layers = layers;
    States states;
    std::string error;
    ThrowOnStatus(runner.EncodeHiddenStates(request, &states, &error), error);
    const std::size_t expected = tokens.size() * layers.size() * width;
    if (states.rows != tokens.size() || states.width != width ||
        !std::ranges::equal(states.layers, layers) ||
        states.values.size() != expected)
      throw std::runtime_error(
          "hidden-state encoding returned " + std::to_string(states.rows) +
          " rows x " + std::to_string(states.layers.size()) + " layers x " +
          std::to_string(states.width) + " for " +
          std::to_string(tokens.size()) + " tokens x " +
          std::to_string(layers.size()) + " layers x " + std::to_string(width));
    jlens::Activations out;
    out.rows = states.rows;
    out.width = states.width;
    out.layers.assign(layers.begin(), layers.end());
    out.values = std::move(states.values);
    return out;
  } else {
    (void)runner;
    (void)tokens;
    (void)layers;
    (void)width;
    throw std::logic_error("this Gufo host has no hidden-state layer selection");
  }
}

}  // namespace

std::string StockHostLayerError(std::uint32_t anchor_layer) {
  return "per-layer readout needs a Gufo host with hidden-state layer "
         "selection (" +
         std::string(kLayerSelectHostChange) + "); this host serves layer " +
         std::to_string(anchor_layer) + " only";
}

std::size_t QwenDecoderLayerCount(const gufo::core::GgufReader& reader) {
  const std::string arch(
      reader.GetMetadataString("general.architecture").value_or("qwen"));
  const auto blocks = reader.GetMetadataUint32(arch + ".block_count");
  if (!blocks)
    return 0;
  // As core's ExtractQwenConfig: embedded MTP layers are counted in
  // block_count but are not part of the decoder stack.
  const auto mtp = reader.GetMetadataUint32(arch + ".nextn_predict_layers");
  const std::uint32_t embedded = mtp.value_or(0U);
  return embedded > *blocks ? 0 : *blocks - embedded;
}

std::unique_ptr<HostActivationSource> HostActivationSource::Create(
    const HostSourceOptions& options) {
  std::shared_ptr<const gufo::core::GgufReader> reader = options.reader;
  if (!reader) {
    std::string error;
    auto owned = gufo::core::GgufReader::OpenFile(options.model_path, &error);
    if (!owned)
      throw std::runtime_error("cannot open " + options.model_path + ": " +
                               error);
    reader = std::move(owned);
  }
  const std::string& id = options.provider_id;
  const gufo::ext::TextProvider* provider = nullptr;
  const gufo::ext::TextProvider* probed = gufo::ext::ProbeTextProvider(*reader);
  if (probed != nullptr && probed->id == id) {
    provider = probed;
  } else {
    provider = gufo::ext::FindTextProvider(id);
    if (provider == nullptr)
      throw std::runtime_error("this Gufo host has no text provider \"" + id +
                               "\" (the in-tree Qwen module)");
    if (provider->probe_gguf == nullptr || !provider->probe_gguf(*reader))
      throw std::runtime_error(
          "text provider \"" + id + "\" does not accept " + options.model_path +
          (probed != nullptr ? " (the file probes as \"" + probed->id + "\")"
                             : std::string()));
  }
  if (provider->create == nullptr)
    throw std::runtime_error("text provider \"" + id +
                             "\" cannot create a runner in this Gufo build "
                             "(the Qwen3.8-27B runner needs the GPU build)");
  const std::size_t model_layers = QwenDecoderLayerCount(*reader);
  gufo::ext::TextRunnerOptions runner_options{
      .model_path = options.model_path,
      .reader = reader,
      .max_context = options.max_context,
      .session_count = options.session_count,
  };
  std::string error;
  std::shared_ptr<gufo::ext::TextModelRunner> runner =
      provider->create(runner_options, &error);
  if (!runner)
    throw std::runtime_error("text provider \"" + id +
                             "\" could not create a runner: " + error);
  return std::make_unique<HostActivationSource>(std::move(runner),
                                                model_layers, provider->id);
}

HostActivationSource::HostActivationSource(
    std::shared_ptr<const gufo::ext::TextModelRunner> runner,
    std::size_t model_layers, std::string provider_id)
    : runner_(std::move(runner)), provider_id_(std::move(provider_id)) {
  if (!runner_)
    throw std::invalid_argument("no text runner");
  const auto encoding = runner_->HiddenStateEncoding();
  if (!encoding)
    throw std::invalid_argument("the text runner offers no hidden-state "
                                "encoding");
  width_ = encoding->width;
  max_tokens_ = encoding->max_tokens;
  const std::size_t reported = ReportedLayerCount(*encoding);
  if (reported > 0 && model_layers > 0 && reported != model_layers)
    throw std::invalid_argument(
        "the text runner reports " + std::to_string(reported) +
        " decoder layers, the model file " + std::to_string(model_layers));
  layer_select_ = kHostHeaderHasLayerSelect && reported > 0;
  layers_ = reported > 0 ? reported : model_layers;
  if (layers_ == 0 || width_ == 0 || max_tokens_ == 0)
    throw std::invalid_argument("the text runner's hidden-state encoding has "
                                "no layers, width or token limit");
}

jlens::Activations HostActivationSource::Encode(
    std::span<const std::uint32_t> tokens,
    std::span<const std::uint32_t> layers) {
  if (tokens.empty())
    throw std::invalid_argument("no tokens to encode");
  if (tokens.size() > max_tokens_)
    throw std::invalid_argument(std::to_string(tokens.size()) +
                                " tokens exceed the encoder limit of " +
                                std::to_string(max_tokens_));
  if (layers.empty())
    throw std::invalid_argument("no layers selected");
  for (std::size_t i = 0; i < layers.size(); ++i) {
    if (layers[i] >= layers_)
      throw std::invalid_argument("layer " + std::to_string(layers[i]) +
                                  " is outside 0.." +
                                  std::to_string(layers_ - 1));
    if (i > 0 && layers[i] <= layers[i - 1])
      throw std::invalid_argument("layers must be strictly ascending");
  }
  const std::uint32_t anchor = AnchorLayer();
  if (layer_select_)
    return EncodeSelected<gufo::ext::TextHiddenStateRequest,
                          gufo::ext::TextHiddenStates>(*runner_, tokens, layers,
                                                       width_);
  if (layers.size() != 1 || layers[0] != anchor)
    throw std::invalid_argument(StockHostLayerError(anchor));
  // An empty selection: the last decoder layer, on every host.
  gufo::ext::TextHiddenStateRequest request{};
  request.tokens = tokens;
  gufo::ext::TextHiddenStates states;
  std::string error;
  ThrowOnStatus(runner_->EncodeHiddenStates(request, &states, &error), error);
  if (states.rows != tokens.size() || states.width != width_ ||
      states.values.size() != states.rows * width_)
    throw std::runtime_error("hidden-state encoding returned " +
                             std::to_string(states.rows) + " x " +
                             std::to_string(states.width) + " for " +
                             std::to_string(tokens.size()) + " tokens x " +
                             std::to_string(width_));
  jlens::Activations out;
  out.rows = states.rows;
  out.width = states.width;
  out.layers = {anchor};
  out.values = std::move(states.values);
  return out;
}

}  // namespace gufo::models::qwen38_jlens

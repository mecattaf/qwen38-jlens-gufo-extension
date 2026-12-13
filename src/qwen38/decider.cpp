// SPDX-License-Identifier: Apache-2.0
#include "src/qwen38/decider.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/qwen38/source_host.hpp"

namespace gufo::models::qwen38_jlens {

namespace {

using gufo::json::Value;

[[noreturn]] void Reject(const std::string& why) {
  throw std::invalid_argument(why);
}

Value Numbers(const std::vector<std::uint32_t>& values) {
  Value out = Value::array();
  for (const auto v : values)
    out.push_back(Value(static_cast<double>(v)));
  return out;
}

// A non-negative integer below `bound`.
std::uint32_t Index(const Value& value, std::size_t bound, const char* what) {
  const double number = value.as_double(-1.0);
  if (!value.is_number() || !std::isfinite(number) || number < 0.0 ||
      std::floor(number) != number || number >= static_cast<double>(bound))
    Reject(std::string(what) + " must be an integer in 0.." +
           std::to_string(bound - 1));
  return static_cast<std::uint32_t>(number);
}

bool Flag(const Value& request, const char* key, bool fallback) {
  const Value* value = request.find(key);
  if (value == nullptr)
    return fallback;
  if (!value->is_bool())
    Reject(std::string("\"") + key + "\" must be true or false");
  return value->as_bool();
}

void CheckKeys(const Value& request, std::initializer_list<const char*> allowed) {
  for (const auto& [key, value] : request.members()) {
    (void)value;
    const bool known = std::ranges::any_of(
        allowed, [&](const char* name) { return key == name; });
    if (!known)
      Reject("unknown request field \"" + key + "\"");
  }
}

double Finite(float value) {
  if (!std::isfinite(value))
    throw std::runtime_error("the readout produced a non-finite value");
  return static_cast<double>(value);
}

}  // namespace

LensDecider::LensDecider(DeciderParts parts) : parts_(std::move(parts)) {
  if (!parts_.source || !parts_.readout || !parts_.prompt)
    Reject("the lens runner needs an activation source, a readout and a "
           "tokenizer");
  const auto& source = *parts_.source;
  if (source.Width() != parts_.d_model || parts_.lens.d_model != parts_.d_model)
    Reject("width mismatch: activations " + std::to_string(source.Width()) +
           ", head " + std::to_string(parts_.d_model) + ", lens " +
           std::to_string(parts_.lens.d_model));
  if (source.LayerCount() == 0 ||
      parts_.anchor_layer != source.LayerCount() - 1)
    Reject("anchor layer " + std::to_string(parts_.anchor_layer) +
           " is not the last of the model's " +
           std::to_string(source.LayerCount()) + " decoder layers");
  if (parts_.lens.source_layers.empty() ||
      !std::ranges::is_sorted(parts_.lens.source_layers) ||
      std::ranges::adjacent_find(parts_.lens.source_layers) !=
          parts_.lens.source_layers.end() ||
      parts_.lens.source_layers.back() >= parts_.anchor_layer)
    Reject("the lens source layers must be ascending and below the anchor "
           "layer " +
           std::to_string(parts_.anchor_layer));
  if (parts_.vocab == 0 || parts_.prompt->VocabSize() > parts_.vocab)
    Reject("the tokenizer has " + std::to_string(parts_.prompt->VocabSize()) +
           " ids, the unembedding " + std::to_string(parts_.vocab));
  if (parts_.limits.max_tokens == 0 || parts_.limits.max_rows == 0 ||
      parts_.limits.max_top_k == 0 || parts_.limits.default_top_k == 0 ||
      parts_.limits.default_top_k > parts_.limits.max_top_k)
    Reject("invalid limits");
}

std::vector<std::uint32_t> LensDecider::AllLayers() const {
  std::vector<std::uint32_t> layers = parts_.lens.source_layers;
  layers.push_back(parts_.anchor_layer);
  return layers;
}

std::vector<std::uint32_t> LensDecider::DefaultLayers() const {
  if (parts_.source->LayerSelect())
    return AllLayers();
  return {parts_.anchor_layer};
}

Value LensDecider::Decide(const Value& request) {
  if (!request.is_object())
    Reject("the request must be a JSON object");
  const Value* op = request.find("op");
  if (op == nullptr || !op->is_string())
    Reject("the request needs \"op\": \"info\" or \"lens\"");
  if (op->str() == "info") {
    CheckKeys(request, {"op"});
    return Info();
  }
  if (op->str() == "lens")
    return Lens(request);
  Reject("unknown op \"" + op->str() + "\" (info, lens)");
}

Value LensDecider::Info() const {
  Value out = Value::object();
  out["op"] = "info";
  out["extension"] = "qwen38_jlens";
  out["model_id"] = std::string(kModelId);
  Value base = Value::object();
  base["file"] = parts_.base.file;
  base["quantization"] = parts_.base.quantization;
  base["unembed_type"] = parts_.base.unembed_type;
  base["provider"] = parts_.base.provider;
  base["layers"] = static_cast<double>(parts_.source->LayerCount());
  base["width"] = static_cast<double>(parts_.d_model);
  base["vocab"] = static_cast<double>(parts_.vocab);
  out["base"] = std::move(base);
  Value lens = Value::object();
  lens["file"] = parts_.lens.file;
  lens["d_model"] = static_cast<double>(parts_.lens.d_model);
  lens["n_prompts"] = static_cast<double>(parts_.lens.n_prompts);
  lens["source_layers"] = Numbers(parts_.lens.source_layers);
  out["lens"] = std::move(lens);
  out["anchor_layer"] = static_cast<double>(parts_.anchor_layer);
  const bool select = parts_.source->LayerSelect();
  out["layer_select"] = select;
  if (!select)
    out["host_change"] = std::string(kLayerSelectHostChange);
  Value limits = Value::object();
  limits["max_tokens"] = static_cast<double>(parts_.limits.max_tokens);
  limits["max_rows"] = static_cast<double>(parts_.limits.max_rows);
  limits["max_top_k"] = static_cast<double>(parts_.limits.max_top_k);
  out["limits"] = std::move(limits);
  Value defaults = Value::object();
  defaults["layers"] = Numbers(DefaultLayers());
  defaults["positions"] = "last";
  defaults["top_k"] = static_cast<double>(parts_.limits.default_top_k);
  out["defaults"] = std::move(defaults);
  return out;
}

std::vector<std::uint32_t> LensDecider::RequestTokens(
    const Value& request) const {
  const Value* text = request.find("text");
  const Value* messages = request.find("messages");
  const Value* tokens = request.find("tokens");
  const int given = (text != nullptr) + (messages != nullptr) + (tokens != nullptr);
  if (given != 1)
    Reject("give exactly one of \"text\", \"messages\" or \"tokens\"");
  if (messages == nullptr &&
      (request.contains("add_generation_prompt") ||
       request.contains("enable_thinking")))
    Reject("\"add_generation_prompt\" and \"enable_thinking\" apply to "
           "\"messages\" only");
  std::vector<std::uint32_t> ids;
  if (text != nullptr) {
    if (!text->is_string() || text->str().empty())
      Reject("\"text\" must be a non-empty string");
    ids = parts_.prompt->EncodeText(text->str());
  } else if (messages != nullptr) {
    const MessageOptions options{
        .add_generation_prompt = Flag(request, "add_generation_prompt", true),
        .enable_thinking = Flag(request, "enable_thinking", true),
    };
    const auto parsed = ParseMessages(*messages);
    ids = parts_.prompt->EncodeMessages(parsed, options);
  } else {
    if (!tokens->is_array())
      Reject("\"tokens\" must be an array of token ids");
    ids.reserve(tokens->size());
    for (const auto& item : tokens->items())
      ids.push_back(Index(item, parts_.vocab, "each token id"));
  }
  if (ids.empty())
    Reject("the prompt has no tokens");
  if (ids.size() > parts_.limits.max_tokens)
    Reject("the prompt has " + std::to_string(ids.size()) +
           " tokens; the limit is " + std::to_string(parts_.limits.max_tokens));
  return ids;
}

std::vector<std::uint32_t> LensDecider::RequestLayers(
    const Value& request) const {
  const Value* value = request.find("layers");
  std::vector<std::uint32_t> layers;
  if (value == nullptr) {
    layers = DefaultLayers();
  } else if (value->is_string()) {
    if (value->str() != "all")
      Reject("\"layers\" must be \"all\" or an array of layer numbers");
    layers = AllLayers();
  } else if (value->is_array() && !value->empty()) {
    const std::set<std::uint32_t> known(parts_.lens.source_layers.begin(),
                                        parts_.lens.source_layers.end());
    for (const auto& item : value->items()) {
      const auto layer = Index(item, std::size_t{parts_.anchor_layer} + 1,
                               "each layer");
      if (layer != parts_.anchor_layer && !known.contains(layer))
        Reject("the lens has no matrix for layer " + std::to_string(layer));
      layers.push_back(layer);
    }
    std::ranges::sort(layers);
    if (std::ranges::adjacent_find(layers) != layers.end())
      Reject("a layer is listed twice");
  } else {
    Reject("\"layers\" must be \"all\" or a non-empty array of layer numbers");
  }
  if (!parts_.source->LayerSelect() &&
      std::ranges::any_of(layers, [&](std::uint32_t layer) {
        return layer != parts_.anchor_layer;
      }))
    Reject(StockHostLayerError(parts_.anchor_layer));
  return layers;
}

Value LensDecider::Lens(const Value& request) {
  CheckKeys(request, {"op", "text", "messages", "tokens", "layers", "positions",
                      "top_k", "add_generation_prompt", "enable_thinking"});
  const std::vector<std::uint32_t> tokens = RequestTokens(request);
  const std::vector<std::uint32_t> layers = RequestLayers(request);

  std::vector<std::uint32_t> positions;
  const Value* where = request.find("positions");
  if (where == nullptr || (where->is_string() && where->str() == "last")) {
    positions = {static_cast<std::uint32_t>(tokens.size() - 1)};
  } else if (where->is_string() && where->str() == "all") {
    for (std::uint32_t p = 0; p < tokens.size(); ++p)
      positions.push_back(p);
  } else if (where->is_array() && !where->empty()) {
    for (const auto& item : where->items())
      positions.push_back(Index(item, tokens.size(), "each position"));
    std::ranges::sort(positions);
    if (std::ranges::adjacent_find(positions) != positions.end())
      Reject("a position is listed twice");
  } else {
    Reject("\"positions\" must be \"last\", \"all\" or a non-empty array of "
           "token positions");
  }

  std::size_t top_k = parts_.limits.default_top_k;
  if (const Value* k = request.find("top_k")) {
    const std::size_t bound = std::min(parts_.limits.max_top_k, parts_.vocab);
    top_k = std::size_t{Index(*k, bound + 1, "\"top_k\"")};
    if (top_k == 0)
      Reject("\"top_k\" must be at least 1");
  }
  if (layers.size() * positions.size() > parts_.limits.max_rows)
    Reject(std::to_string(layers.size()) + " layers x " +
           std::to_string(positions.size()) + " positions exceed the limit of " +
           std::to_string(parts_.limits.max_rows) + " readout rows");

  const jlens::Activations all = parts_.source->Encode(tokens, layers);
  const std::size_t width = parts_.d_model;
  const std::size_t count = layers.size();
  if (all.rows != tokens.size() || all.width != width || all.layers != layers ||
      all.values.size() != all.rows * count * width)
    throw std::runtime_error("the activation source returned a different "
                             "shape than requested");

  // Only the requested positions go to the readout, as rows 0..P-1.
  jlens::Activations picked;
  picked.rows = positions.size();
  picked.width = width;
  picked.layers = layers;
  picked.values.resize(picked.rows * count * width);
  for (std::size_t i = 0; i < positions.size(); ++i) {
    const auto from = all.values.begin() +
                      static_cast<std::ptrdiff_t>(positions[i] * count * width);
    std::copy(from, from + static_cast<std::ptrdiff_t>(count * width),
              picked.values.begin() +
                  static_cast<std::ptrdiff_t>(i * count * width));
  }
  std::vector<std::uint32_t> rows(positions.size());
  for (std::uint32_t i = 0; i < rows.size(); ++i)
    rows[i] = i;
  std::vector<jlens::ReadoutRow> result =
      parts_.readout->Run(picked, rows, top_k);

  // One row per (layer, position), layer-major.
  if (result.size() != count * positions.size())
    throw std::runtime_error("the readout returned " +
                             std::to_string(result.size()) + " rows, " +
                             std::to_string(count * positions.size()) +
                             " expected");
  std::vector<const jlens::ReadoutRow*> ordered(result.size(), nullptr);
  for (const auto& row : result) {
    const auto layer = std::ranges::find(layers, row.layer);
    if (layer == layers.end() || row.position >= positions.size())
      throw std::runtime_error("the readout returned an unrequested row");
    const std::size_t slot =
        static_cast<std::size_t>(layer - layers.begin()) * positions.size() +
        row.position;
    if (ordered[slot] != nullptr)
      throw std::runtime_error("the readout returned a row twice");
    if (row.ids.size() != top_k || row.logits.size() != top_k ||
        row.logprobs.size() != top_k)
      throw std::runtime_error("the readout returned a row without " +
                               std::to_string(top_k) + " entries");
    ordered[slot] = &row;
  }

  Value out = Value::object();
  out["op"] = "lens";
  Value token_list = Value::array();
  for (const auto id : tokens) {
    Value token = Value::object();
    token["id"] = static_cast<double>(id);
    token["text"] = parts_.prompt->TokenText(id);
    token_list.push_back(std::move(token));
  }
  out["tokens"] = std::move(token_list);
  out["anchor_layer"] = static_cast<double>(parts_.anchor_layer);
  out["layers"] = Numbers(layers);
  out["positions"] = Numbers(positions);
  out["top_k"] = static_cast<double>(top_k);
  Value readout = Value::array();
  for (const auto* row : ordered) {
    Value entry = Value::object();
    entry["layer"] = static_cast<double>(row->layer);
    entry["position"] = static_cast<double>(positions[row->position]);
    Value top = Value::array();
    for (std::size_t k = 0; k < top_k; ++k) {
      if (row->ids[k] >= parts_.vocab)
        throw std::runtime_error("the readout returned token id " +
                                 std::to_string(row->ids[k]));
      Value item = Value::object();
      item["id"] = static_cast<double>(row->ids[k]);
      item["token"] = parts_.prompt->TokenText(row->ids[k]);
      item["logit"] = Finite(row->logits[k]);
      item["logprob"] = Finite(row->logprobs[k]);
      top.push_back(std::move(item));
    }
    entry["top"] = std::move(top);
    readout.push_back(std::move(entry));
  }
  out["readout"] = std::move(readout);
  return out;
}

}  // namespace gufo::models::qwen38_jlens

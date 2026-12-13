// SPDX-License-Identifier: Apache-2.0
#include "src/jlens/contract.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <initializer_list>
#include <limits>

namespace jlens {
namespace {

using gufo::json::Value;

[[noreturn]] void Refuse(const std::string& reason) { throw std::invalid_argument(reason); }

void OnlyMembers(const Value& object, std::initializer_list<const char*> keys) {
  for (const auto& [key, value] : object.members()) {
    (void)value;
    const bool known = std::any_of(keys.begin(), keys.end(), [&](const char* k) { return key == k; });
    if (!known) Refuse("unknown member '" + key + "'");
  }
}

/// A JSON number that is an integer in [0, max].
std::uint64_t Index(const Value& v, std::uint64_t max, const std::string& what) {
  if (!v.is_number()) Refuse(what + " must be an integer");
  const double d = v.as_double();
  if (!std::isfinite(d) || d < 0.0 || std::floor(d) != d || d > static_cast<double>(max))
    Refuse(what + " must be an integer from 0 to " + std::to_string(max));
  return static_cast<std::uint64_t>(d);
}

std::vector<std::uint32_t> IndexList(const Value& v, std::uint32_t max, const std::string& what,
                                     std::size_t max_len) {
  if (!v.is_array()) Refuse(what + " must be a list of integers");
  if (v.items().empty()) Refuse(what + " must not be empty");
  if (v.items().size() > max_len)
    Refuse(what + " has " + std::to_string(v.items().size()) + " entries; the limit is " +
           std::to_string(max_len));
  std::vector<std::uint32_t> out;
  for (const Value& e : v.items())
    out.push_back(static_cast<std::uint32_t>(Index(e, max, what + " entry")));
  return out;
}

void RejectDuplicates(const std::vector<std::uint32_t>& v, const std::string& what) {
  std::vector<std::uint32_t> s = v;
  std::sort(s.begin(), s.end());
  const auto it = std::adjacent_find(s.begin(), s.end());
  if (it != s.end()) Refuse(what + " lists " + std::to_string(*it) + " twice");
}

Value FloatValue(float f) {
  if (!std::isfinite(f)) return Value();
  char buf[64];
  const auto r = std::to_chars(buf, buf + sizeof(buf), f);
  double d = static_cast<double>(f);
  std::from_chars(buf, r.ptr, d);  // shortest decimal that round-trips the float
  return Value(d);
}

Value UintList(const std::vector<std::uint32_t>& v) {
  Value a = Value::array();
  for (std::uint32_t x : v) a.push_back(Value(static_cast<unsigned long long>(x)));
  return a;
}

}  // namespace

Request ParseRequest(const Value& body) {
  if (!body.is_object()) Refuse("the request body must be a JSON object");
  const Value* op = body.find("op");
  if (!op || !op->is_string()) Refuse("op must be \"info\" or \"lens\"");
  Request req;
  if (op->str() == "info") {
    OnlyMembers(body, {"op"});
    req.op = Op::kInfo;
    return req;
  }
  if (op->str() != "lens") Refuse("op must be \"info\" or \"lens\", not \"" + op->str() + "\"");
  OnlyMembers(body, {"op", "text", "messages", "tokens", "layers", "positions", "top_k"});
  req.op = Op::kLens;
  LensRequest& r = req.lens;

  const Value* text = body.find("text");
  const Value* messages = body.find("messages");
  const Value* tokens = body.find("tokens");
  const int given = (text != nullptr) + (messages != nullptr) + (tokens != nullptr);
  if (given != 1) Refuse("exactly one of text, messages and tokens is required");
  if (text) {
    if (!text->is_string() || text->str().empty()) Refuse("text must be a non-empty string");
    r.input = InputKind::kText;
    r.text = text->str();
  } else if (messages) {
    if (!messages->is_array() || messages->items().empty())
      Refuse("messages must be a non-empty list");
    if (messages->items().size() > kMaxMessages)
      Refuse("messages has more than " + std::to_string(kMaxMessages) + " entries");
    r.input = InputKind::kMessages;
    std::size_t i = 0;
    for (const Value& m : messages->items()) {
      const std::string where = "messages[" + std::to_string(i++) + "]";
      if (!m.is_object()) Refuse(where + " must be an object");
      OnlyMembers(m, {"role", "content"});
      const Value* role = m.find("role");
      const Value* content = m.find("content");
      if (!role || !role->is_string() ||
          (role->str() != "system" && role->str() != "user" && role->str() != "assistant"))
        Refuse(where + ".role must be \"system\", \"user\" or \"assistant\"");
      if (!content || !content->is_string()) Refuse(where + ".content must be a string");
      r.messages.push_back({role->str(), content->str()});
    }
  } else {
    r.input = InputKind::kTokens;
    r.tokens = IndexList(*tokens, std::numeric_limits<std::uint32_t>::max(), "tokens", kMaxTokens);
  }

  if (const Value* layers = body.find("layers")) {
    if (layers->is_string()) {
      if (layers->str() != "all") Refuse("layers must be \"all\" or a list of layer indices");
      r.all_layers = true;
    } else {
      r.all_layers = false;
      r.layers = IndexList(*layers, 1U << 20, "layers", kMaxCells);
      RejectDuplicates(r.layers, "layers");
    }
  }
  if (const Value* pos = body.find("positions")) {
    if (pos->is_string()) {
      if (pos->str() == "last") r.positions = PositionMode::kLast;
      else if (pos->str() == "all") r.positions = PositionMode::kAll;
      else Refuse("positions must be \"last\", \"all\" or a list of token positions");
    } else {
      r.positions = PositionMode::kList;
      r.position_list = IndexList(*pos, kMaxTokens, "positions", kMaxTokens);
      RejectDuplicates(r.position_list, "positions");
    }
  }
  if (const Value* k = body.find("top_k")) {
    const std::uint64_t v = Index(*k, kMaxTopK, "top_k");
    if (v == 0) Refuse("top_k must be an integer from 1 to " + std::to_string(kMaxTopK));
    r.top_k = static_cast<std::size_t>(v);
  }
  return req;
}

Resolved Resolve(const LensRequest& request, const LensShape& shape, std::size_t n_tokens) {
  if (n_tokens == 0) Refuse("the prompt has no tokens");
  if (n_tokens > kMaxTokens)
    Refuse("the prompt has " + std::to_string(n_tokens) + " tokens; the limit is " +
           std::to_string(kMaxTokens));
  Resolved out;
  out.top_k = request.top_k;
  if (request.all_layers) {
    out.layers = shape.source_layers;
    if (std::find(out.layers.begin(), out.layers.end(), shape.anchor_layer) == out.layers.end())
      out.layers.push_back(shape.anchor_layer);
  } else {
    for (std::uint32_t l : request.layers) {
      const bool known = l == shape.anchor_layer ||
                         std::find(shape.source_layers.begin(), shape.source_layers.end(), l) !=
                             shape.source_layers.end();
      if (!known)
        Refuse("layer " + std::to_string(l) + " is neither a source layer nor the anchor layer " +
               std::to_string(shape.anchor_layer));
      out.layers.push_back(l);
    }
  }
  switch (request.positions) {
    case PositionMode::kLast: out.positions.push_back(static_cast<std::uint32_t>(n_tokens - 1)); break;
    case PositionMode::kAll:
      for (std::size_t p = 0; p < n_tokens; ++p) out.positions.push_back(static_cast<std::uint32_t>(p));
      break;
    case PositionMode::kList:
      for (std::uint32_t p : request.position_list) {
        if (p >= n_tokens)
          Refuse("position " + std::to_string(p) + " is outside the " + std::to_string(n_tokens) +
                 " tokens");
        out.positions.push_back(p);
      }
      break;
  }
  const std::size_t cells = out.layers.size() * out.positions.size();
  if (cells > kMaxCells)
    Refuse(std::to_string(out.layers.size()) + " layers x " + std::to_string(out.positions.size()) +
           " positions = " + std::to_string(cells) + " readouts; the limit is " +
           std::to_string(kMaxCells));
  return out;
}

Value BuildInfoResponse(const InfoData& info) {
  Value out = Value::object();
  out["op"] = Value("info");
  out["contract"] = Value(std::string(kContractVersion));
  Value lens = Value::object();
  lens["d_model"] = Value(info.d_model);
  lens["n_prompts"] = Value(info.n_prompts);
  lens["source_layers"] = UintList(info.source_layers);
  lens["anchor_layer"] = Value(static_cast<unsigned long long>(info.anchor_layer));
  out["lens"] = std::move(lens);
  Value base = Value::object();
  base["file"] = Value(info.base_file);
  base["quantization"] = Value(info.quantization);
  out["base"] = std::move(base);
  out["layer_select"] = Value(info.layer_select);
  Value limits = Value::object();
  limits["max_tokens"] = Value(kMaxTokens);
  limits["max_cells"] = Value(kMaxCells);
  limits["max_top_k"] = Value(kMaxTopK);
  limits["default_top_k"] = Value(kDefaultTopK);
  out["limits"] = std::move(limits);
  return out;
}

Value BuildLensResponse(std::span<const TokenText> tokens, std::uint32_t anchor_layer,
                        std::span<const ReadoutRow> rows,
                        const std::function<std::string(std::uint32_t)>& decode) {
  Value out = Value::object();
  Value toks = Value::array();
  for (const TokenText& t : tokens) {
    Value e = Value::object();
    e["id"] = Value(static_cast<unsigned long long>(t.id));
    e["text"] = Value(t.text);
    toks.push_back(std::move(e));
  }
  out["tokens"] = std::move(toks);
  out["anchor_layer"] = Value(static_cast<unsigned long long>(anchor_layer));
  Value readout = Value::array();
  for (const ReadoutRow& row : rows) {
    if (row.logits.size() != row.ids.size() || row.logprobs.size() != row.ids.size())
      throw std::logic_error("jlens: readout row has mismatched lengths");
    Value r = Value::object();
    r["layer"] = Value(static_cast<unsigned long long>(row.layer));
    r["position"] = Value(static_cast<unsigned long long>(row.position));
    Value top = Value::array();
    for (std::size_t k = 0; k < row.ids.size(); ++k) {
      Value e = Value::object();
      e["id"] = Value(static_cast<unsigned long long>(row.ids[k]));
      e["token"] = Value(decode ? decode(row.ids[k]) : std::string());
      e["logit"] = FloatValue(row.logits[k]);
      e["logprob"] = FloatValue(row.logprobs[k]);
      top.push_back(std::move(e));
    }
    r["top"] = std::move(top);
    readout.push_back(std::move(r));
  }
  out["readout"] = std::move(readout);
  return out;
}

}  // namespace jlens

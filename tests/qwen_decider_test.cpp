// SPDX-License-Identifier: Apache-2.0
// The decision runner end to end on the CPU: fake activation source, scalar
// readout, a tiny byte-level tokenizer and a synthetic d=8 lens and head.
// Checks the contract JSON, the routing of layers and positions to the
// readout, the defaults on a host with and without layer selection, and the
// request errors.
#include <cmath>
#include <cstdio>
#include <gufo/ext/families/qwen/text/chat_template.hpp>
#include <gufo/ext/json.hpp>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "src/qwen38/decider.hpp"
#include "src/qwen38/head_gguf.hpp"
#include "src/qwen38/prompt.hpp"
#include "src/qwen38/source_host.hpp"
#include "tests/qwen_support.hpp"

namespace {

using namespace qwen38_test;
namespace jl = gufo::models::qwen38_jlens;
using gufo::json::Value;

constexpr std::size_t kWidth = 8;
constexpr std::size_t kLayers = 4;  // anchor 3; lens layers 0, 1, 2
constexpr std::size_t kVocab = kTinyVocab + 1;  // one padding id

struct World {
  std::vector<std::uint16_t> unembed;
  jlens::HeadSpec head{};
  std::map<std::uint32_t, std::vector<float>> J;
  FakeSource* source{nullptr};
  ScalarReadout* readout{nullptr};
  std::unique_ptr<jl::LensDecider> decider;
};

std::unique_ptr<World> MakeWorld(bool layer_select, jl::Limits limits = {}) {
  auto w = std::make_unique<World>();
  w->unembed.resize(kVocab * kWidth);
  for (std::size_t v = 0; v < kVocab; ++v)
    for (std::size_t c = 0; c < kWidth; ++c)
      w->unembed[v * kWidth + c] = jl::FloatToHalfBits(
          static_cast<float>(std::sin(0.7 * static_cast<double>(v) +
                                      1.3 * static_cast<double>(c))));
  w->head.d_model = kWidth;
  w->head.vocab = kVocab;
  for (std::size_t c = 0; c < kWidth; ++c)
    w->head.norm_weight.push_back(1.0F + static_cast<float>(c) / 16.0F);
  w->head.norm_eps = 1e-6F;
  w->head.unembed_f16 = w->unembed;
  w->head.anchor_layer = kLayers - 1;
  for (std::uint32_t l = 0; l + 1 < kLayers; ++l) {
    auto& m = w->J[l];
    for (std::size_t i = 0; i < kWidth; ++i)
      for (std::size_t j = 0; j < kWidth; ++j)
        m.push_back(static_cast<float>(static_cast<int>((i * 7 + j * 3 + l) % 11) - 5) /
                    8.0F);
  }
  auto source = std::make_unique<FakeSource>(kLayers, kWidth, layer_select);
  auto readout = std::make_unique<ScalarReadout>(w->J, w->head);
  w->source = source.get();
  w->readout = readout.get();
  jl::DeciderParts parts;
  parts.source = std::move(source);
  parts.readout = std::move(readout);
  parts.prompt = jl::QwenPrompt::FromTokenizer(TinyTokenizer());
  parts.d_model = kWidth;
  parts.vocab = kVocab;
  parts.anchor_layer = kLayers - 1;
  parts.lens = {.file = "tiny_lens.pt", .d_model = kWidth, .n_prompts = 5,
                .source_layers = {0, 1, 2}};
  parts.base = {.file = "tiny.gguf", .quantization = "Q4_K_M",
                .unembed_type = "Q6_K", .provider = "qwen27-q4"};
  parts.limits = limits;
  w->decider = std::make_unique<jl::LensDecider>(std::move(parts));
  return w;
}

Value Ask(jl::LensDecider& decider, const std::string& json) {
  const Value out = decider.Decide(gufo::json::parse(json));
  // The answer must survive a JSON round trip.
  const Value again = gufo::json::parse(out.dump());
  Expect(again.dump() == out.dump(), "the answer is valid JSON: " + json);
  return out;
}

std::vector<std::uint32_t> Ids(const Value& array) {
  std::vector<std::uint32_t> out;
  for (const auto& item : array.items())
    out.push_back(static_cast<std::uint32_t>(item.as_size()));
  return out;
}

bool Close(double a, double b) { return std::fabs(a - b) <= 1e-5 * (1 + std::fabs(b)); }

// Every readout entry against the scalar oracle on the activations of the
// position and layer it claims.
bool MatchesOracle(const World& w, const Value& answer,
                   const std::vector<std::uint32_t>& tokens) {
  const std::size_t top_k = answer.find("top_k")->as_size();
  for (const auto& entry : answer.find("readout")->items()) {
    const auto layer = static_cast<std::uint32_t>(entry.find("layer")->as_size());
    const auto position = static_cast<std::uint32_t>(entry.find("position")->as_size());
    std::vector<float> h;
    for (std::size_t c = 0; c < kWidth; ++c)
      h.push_back(FakeValue(tokens.at(position), layer, c));
    const auto expected = ScalarRow(w.J, w.head, layer, position, h, top_k);
    const auto& top = entry.find("top")->items();
    if (top.size() != top_k)
      return false;
    for (std::size_t k = 0; k < top_k; ++k) {
      if (top[k].find("id")->as_size() != expected.ids[k] ||
          !Close(top[k].find("logit")->as_double(), expected.logits[k]) ||
          !Close(top[k].find("logprob")->as_double(), expected.logprobs[k]))
        return false;
    }
  }
  return true;
}

void CheckInfo() {
  auto w = MakeWorld(true);
  const Value info = Ask(*w->decider, R"({"op":"info"})");
  Expect(info.member_str("op") == "info" &&
             info.member_str("model_id") == "qwen3.8-27b-jlens",
         "info names the model");
  const Value* base = info.find("base");
  Expect(base && base->member_str("file") == "tiny.gguf" &&
             base->member_str("quantization") == "Q4_K_M" &&
             base->member_str("unembed_type") == "Q6_K" &&
             base->member_size("layers") == kLayers &&
             base->member_size("width") == kWidth &&
             base->member_size("vocab") == kVocab,
         "info reports the base file, its quantization and shape");
  const Value* lens = info.find("lens");
  Expect(lens && lens->member_str("file") == "tiny_lens.pt" &&
             Ids(*lens->find("source_layers")) ==
                 std::vector<std::uint32_t>{0, 1, 2} &&
             lens->member_size("n_prompts") == 5,
         "info reports the lens");
  Expect(info.find("layer_select")->as_bool(false) &&
             !info.contains("host_change") &&
             info.member_size("anchor_layer") == 3,
         "a layer-selecting host reports layer_select true");
  Expect(Ids(*info.find("defaults")->find("layers")) ==
             std::vector<std::uint32_t>{0, 1, 2, 3},
         "the default layers are every lens layer and the anchor");
  Expect(w->source->calls == 0 && w->readout->calls == 0,
         "info runs nothing");
}

void CheckLensTokens() {
  auto w = MakeWorld(true);
  const std::vector<std::uint32_t> tokens{72, 105, 33};  // "Hi!"
  const Value out = Ask(*w->decider,
                        R"({"op":"lens","tokens":[72,105,33],"positions":"all","top_k":3})");
  Expect(Ids(*out.find("layers")) == std::vector<std::uint32_t>{0, 1, 2, 3} &&
             Ids(*out.find("positions")) == std::vector<std::uint32_t>{0, 1, 2},
         "defaults: all layers; positions all as asked");
  const auto& list = out.find("tokens")->items();
  Expect(list.size() == 3 && list[0].member_str("text") == "H" &&
             list[1].member_str("text") == "i" &&
             list[2].member_str("text") == "!" && list[2].member_size("id") == 33,
         "tokens carry their ids and text");
  const auto& rows = out.find("readout")->items();
  Expect(rows.size() == 12, "one readout row per layer and position");
  bool ordered = rows.size() == 12;
  for (std::size_t i = 0; ordered && i < rows.size(); ++i)
    ordered = rows[i].member_size("layer") == i / 3 &&
              rows[i].member_size("position") == i % 3;
  Expect(ordered, "rows are layer-major");
  Expect(MatchesOracle(*w, out, tokens), "every row is the oracle's readout of "
                                         "its own layer and position");
  Expect(w->source->last_layers == std::vector<std::uint32_t>{0, 1, 2, 3},
         "the source is asked for the layers once, ascending");
  const auto& first = rows[0].find("top")->items()[0];
  Expect(first.contains("token") && first.find("logprob")->as_double() <= 0.0,
         "entries carry token text and a log-probability");
}

void CheckPositionsAreCompacted() {
  auto w = MakeWorld(true);
  const std::vector<std::uint32_t> tokens{10, 20, 30, 40, 50};
  const Value out = Ask(*w->decider,
                        R"({"op":"lens","tokens":[10,20,30,40,50],"layers":[3,1],"positions":[4,1],"top_k":2})");
  Expect(Ids(*out.find("layers")) == std::vector<std::uint32_t>{1, 3} &&
             Ids(*out.find("positions")) == std::vector<std::uint32_t>{1, 4},
         "layers and positions are sorted");
  Expect(w->readout->last_rows == 2 &&
             w->readout->last_positions == std::vector<std::uint32_t>{0, 1},
         "only the requested positions reach the readout");
  Expect(MatchesOracle(*w, out, tokens),
         "compacted rows map back to their positions");
  const Value last = Ask(*w->decider, R"({"op":"lens","tokens":[10,20,30],"layers":[2]})");
  const auto& rows = last.find("readout")->items();
  Expect(rows.size() == 1 && rows[0].member_size("position") == 2 &&
             last.find("top_k")->as_size() == 10,
         "positions default to the last token, top_k to 10");
}

void CheckTextAndMessages() {
  auto w = MakeWorld(true);
  const Value text = Ask(*w->decider, R"({"op":"lens","text":"ab<|im_end|>","layers":[3]})");
  std::vector<std::uint32_t> ids;
  for (const auto& t : text.find("tokens")->items())
    ids.push_back(static_cast<std::uint32_t>(t.member_size("id")));
  Expect(ids == std::vector<std::uint32_t>{'a', 'b', kTinyImEnd},
         "raw text: no template, no added tokens, control spellings parsed");

  auto prompt = jl::QwenPrompt::FromTokenizer(TinyTokenizer());
  const std::vector<gufo::ext::ChatMessage> messages{
      {gufo::ext::ChatRole::kUser, "Hi"}};
  gufo::tokenization::ChatTemplateOptions options;
  const auto rendered =
      gufo::tokenization::QwenChatTemplate::Render(messages, options);
  Expect(rendered.has_value(), "the template renders");
  const Value chat = Ask(*w->decider,
                         R"({"op":"lens","messages":[{"role":"user","content":"Hi"}],"layers":[3]})");
  ids.clear();
  for (const auto& t : chat.find("tokens")->items())
    ids.push_back(static_cast<std::uint32_t>(t.member_size("id")));
  Expect(rendered && ids == prompt->EncodeText(*rendered) && !ids.empty() &&
             ids.front() == kTinyImStart,
         "messages are the ChatML rendering, tokenized");
  const Value closed = Ask(*w->decider,
                           R"({"op":"lens","messages":[{"role":"user","content":"Hi"}],"layers":[3],"enable_thinking":false})");
  Expect(closed.find("tokens")->size() != chat.find("tokens")->size(),
         "enable_thinking changes the generation prompt");
}

void CheckStockHost() {
  auto w = MakeWorld(false);
  const Value info = Ask(*w->decider, R"({"op":"info"})");
  Expect(!info.find("layer_select")->as_bool(true) &&
             info.member_str("host_change") == jl::kLayerSelectHostChange &&
             Ids(*info.find("defaults")->find("layers")) ==
                 std::vector<std::uint32_t>{3},
         "a stock host reports layer_select false, the host change and the "
         "anchor-only default");
  const Value out = Ask(*w->decider, R"({"op":"lens","tokens":[1,2,3],"top_k":4})");
  const auto& rows = out.find("readout")->items();
  Expect(rows.size() == 1 && rows[0].member_size("layer") == 3,
         "a stock host serves the anchor readout by default");
  Expect(MatchesOracle(*w, out, {1, 2, 3}), "the anchor readout is the model's "
                                            "own head on the last layer");
  for (const char* request :
       {R"({"op":"lens","tokens":[1,2],"layers":[0]})",
        R"({"op":"lens","tokens":[1,2],"layers":"all"})",
        R"({"op":"lens","tokens":[1,2],"layers":[2,3]})"}) {
    const auto message = Throws<std::invalid_argument>(
        [&] { (void)w->decider->Decide(gufo::json::parse(request)); });
    Expect(message && *message == jl::StockHostLayerError(3),
           std::string("stock host error text for ") + request);
  }
}

void CheckErrors() {
  jl::Limits small;
  small.max_tokens = 4;
  small.max_rows = 5;
  auto w = MakeWorld(true, small);
  const char* bad[] = {
      R"([])",
      R"({"layers":[1]})",
      R"({"op":"generate"})",
      R"({"op":"info","text":"x"})",
      R"({"op":"lens"})",
      R"({"op":"lens","text":"a","tokens":[1]})",
      R"({"op":"lens","text":""})",
      R"({"op":"lens","tokens":[]})",
      R"({"op":"lens","tokens":[260]})",
      R"({"op":"lens","tokens":[1.5]})",
      R"({"op":"lens","tokens":[-1]})",
      R"({"op":"lens","tokens":[1,2,3,4,5]})",
      R"({"op":"lens","tokens":[1],"layers":[4]})",
      R"({"op":"lens","tokens":[1],"layers":[1,1]})",
      R"({"op":"lens","tokens":[1],"layers":[]})",
      R"({"op":"lens","tokens":[1],"layers":"some"})",
      R"({"op":"lens","tokens":[1,2],"positions":[2]})",
      R"({"op":"lens","tokens":[1,2],"positions":[0,0]})",
      R"({"op":"lens","tokens":[1,2],"positions":"first"})",
      R"({"op":"lens","tokens":[1],"top_k":0})",
      R"({"op":"lens","tokens":[1],"top_k":65})",
      R"({"op":"lens","tokens":[1],"topk":3})",
      R"({"op":"lens","text":"a","enable_thinking":false})",
      R"({"op":"lens","messages":[{"role":"tool","content":"x"}]})",
      R"({"op":"lens","messages":[{"role":"user"}]})",
      R"({"op":"lens","messages":[]})",
      R"({"op":"lens","messages":[{"role":"user","content":"x"}],"enable_thinking":1})",
      R"({"op":"lens","tokens":[1,2],"positions":"all"})",  // 4 layers x 2 > 5 rows
  };
  for (const char* request : bad) {
    const bool rejected = Throws<std::invalid_argument>([&] {
                            (void)w->decider->Decide(gufo::json::parse(request));
                          }).has_value();
    Expect(rejected, std::string("rejected: ") + request);
  }
  Expect(w->readout->calls == 0, "rejected requests never reach the readout");

  // Parts that disagree are refused up front.
  const auto refuse = [](auto&& change) {
    jl::DeciderParts parts;
    parts.source = std::make_unique<FakeSource>(kLayers, kWidth, true);
    parts.readout = std::make_unique<ScalarReadout>(
        std::map<std::uint32_t, std::vector<float>>{}, jlens::HeadSpec{});
    parts.prompt = jl::QwenPrompt::FromTokenizer(TinyTokenizer());
    parts.d_model = kWidth;
    parts.vocab = kVocab;
    parts.anchor_layer = kLayers - 1;
    parts.lens = {.file = "x", .d_model = kWidth, .n_prompts = 1,
                  .source_layers = {0, 1, 2}};
    change(parts);
    return Throws<std::invalid_argument>(
               [&] { jl::LensDecider decider(std::move(parts)); })
        .has_value();
  };
  Expect(!refuse([](jl::DeciderParts&) {}), "consistent parts are accepted");
  Expect(refuse([](jl::DeciderParts& p) { p.lens.d_model = 16; }),
         "a lens of another width is refused");
  Expect(refuse([](jl::DeciderParts& p) { p.anchor_layer = 2; }),
         "an anchor that is not the last layer is refused");
  Expect(refuse([](jl::DeciderParts& p) { p.lens.source_layers = {0, 3}; }),
         "a lens layer at or past the anchor is refused");
  Expect(refuse([](jl::DeciderParts& p) { p.vocab = 100; }),
         "an unembedding smaller than the tokenizer is refused");
  Expect(refuse([](jl::DeciderParts& p) { p.readout.reset(); }),
         "a missing readout is refused");
}

}  // namespace

int main() {
  try {
    CheckInfo();
    CheckLensTokens();
    CheckPositionsAreCompacted();
    CheckTextAndMessages();
    CheckStockHost();
    CheckErrors();
  } catch (const std::exception& e) {
    Expect(false, std::string("unexpected exception: ") + e.what());
  }
  return Finish("qwen38_jlens.qwen_decider");
}

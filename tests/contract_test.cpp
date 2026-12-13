// SPDX-License-Identifier: Apache-2.0
// Request parsing, resolution limits and the golden response bodies.
// `contract_test --write-golden` rewrites tests/golden/*.json.
#include <cstring>
#include <limits>
#include <fstream>
#include <string>

#include "src/jlens/contract.hpp"
#include "tests/support/check.hpp"

using namespace jlens;
using gufo::json::Value;
using jlens_test::Expect;
using jlens_test::Throws;

namespace {

Value J(const std::string& text) { return jlens_test::ParseJson(text); }

bool Refused(const std::string& body, const std::string& needle) {
  return Throws<std::invalid_argument>([&] { ParseRequest(J(body)); }, needle);
}

std::string Trim(std::string s) {
  while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
  return s;
}

void Golden(const char* name, const Value& v, bool write) {
  const auto path = jlens_test::Golden() / name;
  if (write) {
    std::ofstream(path, std::ios::binary) << v.dump() << "\n";
    return;
  }
  Expect(Trim(jlens_test::ReadText(path)) == v.dump(), std::string("golden ") + name + " matches");
}

}  // namespace

int main(int argc, char** argv) {
  const bool write = argc > 1 && std::strcmp(argv[1], "--write-golden") == 0;

  // ---- parsing -----------------------------------------------------------
  {
    Request r = ParseRequest(J(R"({"op":"info"})"));
    Expect(r.op == Op::kInfo, "info parses");
    r = ParseRequest(J(R"({"op":"lens","text":"The capital of France is"})"));
    Expect(r.op == Op::kLens && r.lens.input == InputKind::kText && r.lens.text == "The capital of France is",
           "text request");
    Expect(r.lens.all_layers && r.lens.positions == PositionMode::kLast && r.lens.top_k == 10,
           "defaults: all layers, last position, top_k 10");
    r = ParseRequest(J(R"({"op":"lens","messages":[{"role":"system","content":"s"},{"role":"user","content":"u"}],
                           "layers":[0,5,63],"positions":[0,2],"top_k":64})"));
    Expect(r.lens.input == InputKind::kMessages && r.lens.messages.size() == 2 &&
               r.lens.messages[1].role == "user" && !r.lens.all_layers &&
               r.lens.layers == std::vector<std::uint32_t>{0, 5, 63} &&
               r.lens.positions == PositionMode::kList && r.lens.position_list.size() == 2 && r.lens.top_k == 64,
           "messages request with explicit layers, positions and top_k");
    r = ParseRequest(J(R"({"op":"lens","tokens":[1,2,3],"layers":"all","positions":"all","top_k":1})"));
    Expect(r.lens.input == InputKind::kTokens && r.lens.tokens.size() == 3 && r.lens.all_layers &&
               r.lens.positions == PositionMode::kAll && r.lens.top_k == 1,
           "tokens request with all/all/1");
  }
  Expect(Refused("[]", "JSON object"), "a non-object is refused");
  Expect(Refused("{}", "op must be"), "a missing op is refused");
  Expect(Refused(R"({"op":"gen"})", "not \"gen\""), "an unknown op is refused");
  Expect(Refused(R"({"op":"info","x":1})", "unknown member 'x'"), "info with extra members is refused");
  Expect(Refused(R"({"op":"lens"})", "exactly one of"), "lens without input is refused");
  Expect(Refused(R"({"op":"lens","text":"a","tokens":[1]})", "exactly one of"), "two inputs are refused");
  Expect(Refused(R"({"op":"lens","text":""})", "non-empty string"), "empty text is refused");
  Expect(Refused(R"({"op":"lens","text":"a","bogus":1})", "unknown member 'bogus'"), "unknown member is refused");
  Expect(Refused(R"({"op":"lens","messages":[]})", "non-empty list"), "empty messages are refused");
  Expect(Refused(R"({"op":"lens","messages":[{"role":"tool","content":"x"}]})", "messages[0].role"),
         "an unknown role is refused");
  Expect(Refused(R"({"op":"lens","messages":[{"role":"user","content":5}]})", "messages[0].content"),
         "non-string content is refused");
  Expect(Refused(R"({"op":"lens","messages":[{"role":"user","content":"x","name":"n"}]})", "unknown member 'name'"),
         "an unknown message member is refused");
  Expect(Refused(R"({"op":"lens","tokens":[]})", "must not be empty"), "empty tokens are refused");
  Expect(Refused(R"({"op":"lens","tokens":[1,-2]})", "tokens entry must be an integer"), "negative token is refused");
  Expect(Refused(R"({"op":"lens","tokens":[1.5]})", "tokens entry"), "fractional token is refused");
  {
    std::string body = R"({"op":"lens","tokens":[)";
    for (int i = 0; i < 513; ++i) body += (i ? ",1" : "1");
    body += "]}";
    Expect(Refused(body, "limit is 512"), "513 tokens are refused");
  }
  Expect(Refused(R"({"op":"lens","text":"a","layers":"some"})", "\"all\" or a list"), "layers string is refused");
  Expect(Refused(R"({"op":"lens","text":"a","layers":[]})", "layers must not be empty"), "empty layers are refused");
  Expect(Refused(R"({"op":"lens","text":"a","layers":[1,1]})", "lists 1 twice"), "duplicate layers are refused");
  Expect(Refused(R"({"op":"lens","text":"a","layers":[-1]})", "layers entry"), "negative layer is refused");
  Expect(Refused(R"({"op":"lens","text":"a","positions":"first"})", "\"last\", \"all\""), "bad positions word is refused");
  Expect(Refused(R"({"op":"lens","text":"a","positions":[]})", "positions must not be empty"), "empty positions are refused");
  Expect(Refused(R"({"op":"lens","text":"a","positions":[2,2]})", "lists 2 twice"), "duplicate positions are refused");
  Expect(Refused(R"({"op":"lens","text":"a","top_k":0})", "from 1 to 64"), "top_k 0 is refused");
  Expect(Refused(R"({"op":"lens","text":"a","top_k":65})", "top_k must be an integer from 0 to 64"), "top_k 65 is refused");
  Expect(Refused(R"({"op":"lens","text":"a","top_k":"3"})", "top_k must be an integer"), "string top_k is refused");

  // ---- resolution against the lens and the limits ---------------------------
  LensShape shape;
  for (std::uint32_t l = 0; l < 63; ++l) shape.source_layers.push_back(l);
  shape.anchor_layer = 63;
  {
    LensRequest r = ParseRequest(J(R"({"op":"lens","text":"a"})")).lens;
    Resolved z = Resolve(r, shape, 5);
    Expect(z.layers.size() == 64 && z.layers.front() == 0 && z.layers.back() == 63 &&
               z.positions == std::vector<std::uint32_t>{4} && z.top_k == 10,
           "default resolution: 63 source layers plus the anchor, last position");
    r = ParseRequest(J(R"({"op":"lens","text":"a","layers":[63,7],"positions":[0,3]})")).lens;
    z = Resolve(r, shape, 4);
    Expect((z.layers == std::vector<std::uint32_t>{63, 7}) && (z.positions == std::vector<std::uint32_t>{0, 3}),
           "explicit layers keep their order and may include the anchor");
    r = ParseRequest(J(R"({"op":"lens","text":"a","positions":"all"})")).lens;
    z = Resolve(r, shape, 200);
    Expect(z.positions.size() == 200 && z.layers.size() * z.positions.size() == 12800, "all positions x all layers");
    Expect(Throws<std::invalid_argument>([&] { Resolve(r, shape, 300); }, "19200 readouts; the limit is 16384"),
           "layers x positions above 16384 is refused");
    Expect(Throws<std::invalid_argument>([&] { Resolve(r, shape, 0); }, "no tokens"), "zero tokens are refused");
    Expect(Throws<std::invalid_argument>([&] { Resolve(r, shape, 513); }, "513 tokens; the limit is 512"),
           "513 tokens are refused");
    r = ParseRequest(J(R"({"op":"lens","text":"a","layers":[64]})")).lens;
    Expect(Throws<std::invalid_argument>([&] { Resolve(r, shape, 3); }, "layer 64 is neither"), "an unknown layer is refused");
    r = ParseRequest(J(R"({"op":"lens","text":"a","positions":[3]})")).lens;
    Expect(Throws<std::invalid_argument>([&] { Resolve(r, shape, 3); }, "position 3 is outside the 3 tokens"),
           "a position beyond the prompt is refused");
    r = ParseRequest(J(R"({"op":"lens","text":"a","layers":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63],"positions":"all"})")).lens;
    z = Resolve(r, shape, 256);
    Expect(z.layers.size() * z.positions.size() == 16384, "exactly 16384 readouts are accepted");
  }

  // ---- golden response bodies -----------------------------------------------
  {
    InfoData info;
    info.d_model = 5120;
    info.n_prompts = 4096;
    for (std::uint32_t l = 0; l < 4; ++l) info.source_layers.push_back(l);
    info.anchor_layer = 4;
    info.base_file = "base-Q8.gguf";
    info.quantization = "Q8_K_XL";
    info.layer_select = true;
    Golden("info_response.json", BuildInfoResponse(info), write);
  }
  {
    const TokenText tokens[] = {{15, "Hello"}, {16, ", \"world\"\n"}};
    ReadoutRow a;
    a.layer = 1;
    a.position = 1;
    a.ids = {7, 3};
    a.logits = {2.5F, 0.1F};
    a.logprobs = {-0.1F, -2.4999998F};
    ReadoutRow b;
    b.layer = 4;
    b.position = 1;
    b.ids = {9};
    b.logits = {-1.0e-7F};
    b.logprobs = {0.0F};
    const ReadoutRow rows[] = {a, b};
    auto decode = [](std::uint32_t id) { return "tok" + std::to_string(id); };
    Golden("lens_response.json", BuildLensResponse(tokens, 4, rows, decode), write);
    ReadoutRow bad = a;
    bad.logprobs.pop_back();
    const ReadoutRow brows[] = {bad};
    Expect(Throws<std::logic_error>([&] { BuildLensResponse(tokens, 4, brows, decode); }, "mismatched"),
           "a row with mismatched lengths is a logic error");
    ReadoutRow nan = b;
    nan.logits = {std::numeric_limits<float>::quiet_NaN()};
    const ReadoutRow nrows[] = {nan};
    Expect(BuildLensResponse(tokens, 4, nrows, decode).dump().find("\"logit\":null") != std::string::npos,
           "a non-finite logit is written as null");
  }
  return jlens_test::Finish("contract_test");
}

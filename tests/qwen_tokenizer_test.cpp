// SPDX-License-Identifier: Apache-2.0
// The lens prompt tokenization against Hugging Face token ids.
//
//   qwen38_jlens_qwen_tokenizer_test gguf FILE.gguf PROMPTS.json
//   qwen38_jlens_qwen_tokenizer_test json tokenizer.json PROMPTS.json
//
// PROMPTS.json is tests/fixtures/prompts.json (the reference package) or
// tests/fixtures/qwen_prompts_interim.json (tests/tools/qwen_make_prompts.py):
// {"prompts":[{"id", "text" | "messages" (+ "add_generation_prompt",
// "enable_thinking"), "token_ids"}]}. The gguf mode is the shipped path
// (QwenPrompt::FromGguf). Exit 77 when a file is missing.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "src/qwen38/prompt.hpp"
#include "tests/qwen_support.hpp"

namespace {

using namespace qwen38_test;
namespace jl = gufo::models::qwen38_jlens;

// Qwen3.8's id table (tokenizer.json is padded to it, as the GGUF is).
constexpr std::size_t kQwen38Vocab = 248320;

std::string Read(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  std::stringstream text;
  text << in.rdbuf();
  return text.str();
}

std::string Join(const std::vector<std::uint32_t>& ids) {
  std::string out;
  for (std::size_t i = 0; i < ids.size(); ++i)
    out += (i ? "," : "") + std::to_string(ids[i]);
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::fprintf(stderr, "usage: %s gguf|json PATH PROMPTS.json\n", argv[0]);
    return 2;
  }
  const std::string mode = argv[1];
  std::error_code ec;
  if (!std::filesystem::is_regular_file(argv[2], ec) ||
      !std::filesystem::is_regular_file(argv[3], ec)) {
    std::printf("skipped: %s or %s not found\n", argv[2], argv[3]);
    return 77;
  }
  try {
    std::unique_ptr<jl::QwenPrompt> prompt;
    std::shared_ptr<const gufo::core::GgufReader> reader;
    if (mode == "gguf") {
      std::string error;
      reader = gufo::core::GgufReader::OpenFile(argv[2], &error);
      if (!reader)
        throw std::runtime_error("cannot open " + std::string(argv[2]) + ": " + error);
      prompt = jl::QwenPrompt::FromGguf(*reader);
    } else if (mode == "json") {
      prompt = jl::QwenPrompt::FromTokenizerJson(Read(argv[2]), kQwen38Vocab);
    } else {
      std::fprintf(stderr, "unknown mode %s\n", mode.c_str());
      return 2;
    }
    std::printf("tokenizer (%s): %zu ids; prompts %s\n", mode.c_str(),
                prompt->VocabSize(),
                std::filesystem::path(argv[3]).filename().c_str());
    const auto doc = gufo::json::parse(Read(argv[3]));
    const auto* prompts = doc.find("prompts");
    Expect(prompts != nullptr && prompts->is_array() && !prompts->empty(),
           "the fixture lists prompts");
    std::size_t matched = 0;
    for (const auto& item : prompts->items()) {
      const std::string id = item.member_str("id");
      std::vector<std::uint32_t> expected;
      for (const auto& t : item.find("token_ids")->items())
        expected.push_back(static_cast<std::uint32_t>(t.as_size()));
      std::vector<std::uint32_t> got;
      if (const auto* text = item.find("text")) {
        got = prompt->EncodeText(text->str());
        // ASCII text round-trips through the token texts (a token that
        // holds part of a UTF-8 character has no text of its own).
        const bool ascii = std::ranges::all_of(
            text->str(), [](char c) { return static_cast<unsigned char>(c) < 0x80; });
        if (ascii) {
          std::string joined;
          for (const auto t : got)
            joined += prompt->TokenText(t);
          Expect(joined == text->str(), id + ": token texts rebuild the text");
        }
      } else {
        const auto messages = jl::ParseMessages(*item.find("messages"));
        const jl::MessageOptions options{
            .add_generation_prompt =
                item.find("add_generation_prompt")
                    ? item.find("add_generation_prompt")->as_bool(true)
                    : true,
            .enable_thinking = item.find("enable_thinking")
                                   ? item.find("enable_thinking")->as_bool(true)
                                   : true,
        };
        got = prompt->EncodeMessages(messages, options);
      }
      const bool same = got == expected;
      matched += same;
      Expect(same, id + ": ids equal the Hugging Face ids\n  got      " +
                       Join(got) + "\n  expected " + Join(expected));
    }
    std::printf("%zu/%zu prompts match\n", matched, prompts->size());
  } catch (const std::exception& e) {
    Expect(false, std::string("unexpected exception: ") + e.what());
  }
  return Finish("qwen38_jlens.qwen_tokenizer");
}

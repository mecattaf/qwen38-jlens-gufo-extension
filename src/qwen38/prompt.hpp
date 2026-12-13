// SPDX-License-Identifier: Apache-2.0
// Prompts for the lens, with Gufo's public Qwen tokenizer and chat template
// (<gufo/ext/families/qwen/text/...>).
//
// Raw text is tokenized as the lens was fitted: no template, no added BOS or
// EOS. Control-token spellings in the text (<|im_start|> ...) are read as
// those tokens, as the Hugging Face tokenizer does with
// add_special_tokens=False. Messages are rendered with the model's ChatML
// template (Qwen3.8 dialect) and tokenized as core's chat path does.
#ifndef QWEN38_JLENS_PROMPT_HPP_
#define QWEN38_JLENS_PROMPT_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/families/qwen/text/chat_template.hpp>
#include <gufo/ext/families/qwen/text/tokenizer.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::qwen38_jlens {

struct MessageOptions {
  /// Open an assistant turn after the messages.
  bool add_generation_prompt{true};
  /// Qwen3.8's thinking mode (the template default); false closes an empty
  /// think block in the generation prompt.
  bool enable_thinking{true};
};

class QwenPrompt {
public:
  /// The tokenizer and template dialect of a Qwen GGUF. Throws
  /// std::runtime_error when the file has no usable tokenizer.
  [[nodiscard]] static std::unique_ptr<QwenPrompt> FromGguf(
      const gufo::core::GgufReader& reader);
  /// A Hugging Face tokenizer.json padded to `vocab_size` ids (tests and
  /// tools).
  [[nodiscard]] static std::unique_ptr<QwenPrompt> FromTokenizerJson(
      std::string_view text, std::size_t vocab_size);
  /// An existing tokenizer (tests).
  [[nodiscard]] static std::unique_ptr<QwenPrompt> FromTokenizer(
      std::unique_ptr<gufo::tokenization::QwenTokenizer> tokenizer,
      gufo::tokenization::QwenChatDialect dialect =
          gufo::tokenization::QwenChatDialect::kQwen38);

  [[nodiscard]] std::vector<std::uint32_t> EncodeText(
      std::string_view text) const;
  /// Throws std::invalid_argument when the messages cannot be rendered.
  [[nodiscard]] std::vector<std::uint32_t> EncodeMessages(
      std::span<const gufo::ext::ChatMessage> messages,
      const MessageOptions& options = {}) const;
  /// The token's text as UTF-8; bytes that do not form complete UTF-8 (a
  /// token that holds part of a character) become U+FFFD. Empty for an id
  /// past the tokenizer's table.
  [[nodiscard]] std::string TokenText(std::uint32_t id) const;
  [[nodiscard]] std::size_t VocabSize() const;

private:
  QwenPrompt() = default;
  std::unique_ptr<gufo::tokenization::QwenTokenizer> tokenizer_;
  gufo::tokenization::QwenChatDialect dialect_{
      gufo::tokenization::QwenChatDialect::kQwen38};
};

/// `[{"role": "system"|"user"|"assistant", "content": "..."}]` to chat
/// messages. Throws std::invalid_argument for any other shape.
[[nodiscard]] std::vector<gufo::ext::ChatMessage> ParseMessages(
    const gufo::json::Value& messages);

}  // namespace gufo::models::qwen38_jlens

#endif  // QWEN38_JLENS_PROMPT_HPP_

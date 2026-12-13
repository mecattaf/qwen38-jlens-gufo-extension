// SPDX-License-Identifier: Apache-2.0
#include "src/qwen38/prompt.hpp"

#include <gufo/ext/utf8.hpp>
#include <stdexcept>
#include <utility>

namespace gufo::models::qwen38_jlens {

namespace {

using gufo::tokenization::QwenChatTemplate;
using gufo::tokenization::QwenTokenizer;

}  // namespace

std::unique_ptr<QwenPrompt> QwenPrompt::FromGguf(
    const gufo::core::GgufReader& reader) {
  std::string error;
  auto tokenizer = QwenTokenizer::CreateFromGguf(reader, &error);
  if (!tokenizer)
    throw std::runtime_error("cannot read the Qwen tokenizer from the GGUF: " +
                             error);
  return FromTokenizer(std::move(tokenizer), QwenChatTemplate::DialectOf(reader));
}

std::unique_ptr<QwenPrompt> QwenPrompt::FromTokenizerJson(
    std::string_view text, std::size_t vocab_size) {
  std::string error;
  auto tokenizer = QwenTokenizer::CreateFromTokenizerJson(text, vocab_size, &error);
  if (!tokenizer)
    throw std::runtime_error("cannot read the Qwen tokenizer.json: " + error);
  return FromTokenizer(std::move(tokenizer));
}

std::unique_ptr<QwenPrompt> QwenPrompt::FromTokenizer(
    std::unique_ptr<QwenTokenizer> tokenizer,
    gufo::tokenization::QwenChatDialect dialect) {
  if (!tokenizer)
    throw std::invalid_argument("no tokenizer");
  std::unique_ptr<QwenPrompt> prompt(new QwenPrompt());
  prompt->tokenizer_ = std::move(tokenizer);
  prompt->dialect_ = dialect;
  return prompt;
}

std::vector<std::uint32_t> QwenPrompt::EncodeText(std::string_view text) const {
  gufo::tokenization::TokenizerOptions options;
  options.add_bos = false;
  options.add_eos = false;
  options.parse_special_tokens = true;
  return tokenizer_->Encode(text, options);
}

std::vector<std::uint32_t> QwenPrompt::EncodeMessages(
    std::span<const gufo::ext::ChatMessage> messages,
    const MessageOptions& options) const {
  if (messages.empty())
    throw std::invalid_argument("messages is empty");
  gufo::tokenization::ChatTemplateOptions chat;
  chat.dialect = dialect_;
  chat.add_generation_prompt = options.add_generation_prompt;
  chat.enable_thinking = options.enable_thinking;
  std::string error;
  auto tokens =
      QwenChatTemplate::RenderAndTokenize(*tokenizer_, messages, chat, &error);
  if (!tokens)
    throw std::invalid_argument("cannot render the messages: " + error);
  return std::move(*tokens);
}

std::string QwenPrompt::TokenText(std::uint32_t id) const {
  // Ids past the tokenizer's table (unembedding padding) have no text.
  if (id >= tokenizer_->GetVocabSize())
    return {};
  gufo::core::Utf8Decoder decoder;
  return decoder.Push(tokenizer_->DecodeTokenCopy(id), true);
}

std::size_t QwenPrompt::VocabSize() const { return tokenizer_->GetVocabSize(); }

std::vector<gufo::ext::ChatMessage> ParseMessages(
    const gufo::json::Value& messages) {
  if (!messages.is_array() || messages.empty())
    throw std::invalid_argument("\"messages\" must be a non-empty array");
  std::vector<gufo::ext::ChatMessage> out;
  out.reserve(messages.size());
  for (const auto& item : messages.items()) {
    if (!item.is_object())
      throw std::invalid_argument("each message must be an object");
    for (const auto& [key, value] : item.members()) {
      (void)value;
      if (key != "role" && key != "content")
        throw std::invalid_argument("unknown message field \"" + key + "\"");
    }
    const auto* role = item.find("role");
    const auto* content = item.find("content");
    if (role == nullptr || !role->is_string())
      throw std::invalid_argument("each message needs a string \"role\"");
    if (content == nullptr || !content->is_string())
      throw std::invalid_argument("each message needs a string \"content\"");
    gufo::ext::ChatRole parsed{};
    if (role->str() == "system")
      parsed = gufo::ext::ChatRole::kSystem;
    else if (role->str() == "user")
      parsed = gufo::ext::ChatRole::kUser;
    else if (role->str() == "assistant")
      parsed = gufo::ext::ChatRole::kAssistant;
    else
      throw std::invalid_argument("message role must be system, user or "
                                  "assistant, not \"" +
                                  role->str() + "\"");
    out.emplace_back(parsed, content->str());
  }
  return out;
}

}  // namespace gufo::models::qwen38_jlens

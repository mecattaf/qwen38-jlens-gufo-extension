// SPDX-License-Identifier: Apache-2.0
// The /v1/systemone request and response bodies of a jacobian-lens decision
// provider (`op:"info"` and `op:"lens"`). Base-agnostic.
#ifndef JLENS_CONTRACT_HPP_
#define JLENS_CONTRACT_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/json.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/jlens/api.hpp"

namespace jlens {

inline constexpr std::string_view kContractVersion = "jlens/1";

inline constexpr std::size_t kMaxTokens = 512;      // prompt length
inline constexpr std::size_t kMaxCells = 16384;     // layers x positions per request
inline constexpr std::size_t kMaxTopK = 64;
inline constexpr std::size_t kDefaultTopK = 10;
inline constexpr std::size_t kMaxMessages = 256;

struct ChatMessage {
  std::string role;     // "system" | "user" | "assistant"
  std::string content;
};

enum class Op { kInfo, kLens };
enum class InputKind { kText, kMessages, kTokens };
enum class PositionMode { kLast, kAll, kList };

/// A parsed `op:"lens"` request. Layers and positions are resolved later
/// (Resolve), once the token count and the lens layers are known.
struct LensRequest {
  InputKind input{InputKind::kText};
  std::string text;                    // kText: tokenized raw, no template
  std::vector<ChatMessage> messages;   // kMessages: the base's chat template
  std::vector<std::uint32_t> tokens;   // kTokens
  bool all_layers{true};               // "all" or absent: every source layer plus the anchor
  std::vector<std::uint32_t> layers;   // explicit list when !all_layers
  PositionMode positions{PositionMode::kLast};
  std::vector<std::uint32_t> position_list;
  std::size_t top_k{kDefaultTopK};
};

struct Request {
  Op op{Op::kInfo};
  LensRequest lens;  // meaningful when op == kLens
};

/// Parse and validate a request body. Throws std::invalid_argument with a
/// message naming the field. Unknown members are refused.
Request ParseRequest(const gufo::json::Value& body);

/// What Resolve needs to know about the loaded lens.
struct LensShape {
  std::vector<std::uint32_t> source_layers;
  std::uint32_t anchor_layer{0};
};

struct Resolved {
  std::vector<std::uint32_t> layers;     // anchor last when defaulted
  std::vector<std::uint32_t> positions;
  std::size_t top_k{kDefaultTopK};
};

/// Check the request against the token count and the lens: 1..512 tokens,
/// layers within source_layers + anchor, positions below n_tokens, no
/// duplicates, layers x positions <= 16384. Throws std::invalid_argument.
Resolved Resolve(const LensRequest& request, const LensShape& shape, std::size_t n_tokens);

struct InfoData {
  std::size_t d_model{0};
  std::size_t n_prompts{0};
  std::vector<std::uint32_t> source_layers;
  std::uint32_t anchor_layer{0};
  std::string base_file;          // base model file name
  std::string quantization;       // e.g. "Q8_K_XL"
  bool layer_select{false};       // host can tap arbitrary layers
};

gufo::json::Value BuildInfoResponse(const InfoData& info);

struct TokenText {
  std::uint32_t id{0};
  std::string text;
};

/// `{"tokens":[...],"anchor_layer":N,"readout":[{"layer","position","top":[...]}]}`.
/// `decode` renders the text of a top-k token id.
gufo::json::Value BuildLensResponse(std::span<const TokenText> tokens, std::uint32_t anchor_layer,
                                    std::span<const ReadoutRow> rows,
                                    const std::function<std::string(std::uint32_t)>& decode);

}  // namespace jlens

#endif  // JLENS_CONTRACT_HPP_

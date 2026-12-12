// SPDX-License-Identifier: Apache-2.0
#ifndef QWEN38_JLENS_PROBE_HPP_
#define QWEN38_JLENS_PROBE_HPP_

#include <string>
#include <string_view>

namespace gufo::models::qwen38_jlens {

// A Qwen3.8-27B GGUF the core Qwen text provider accepts and that is not a
// decision checkpoint of another extension (pplx-decider carries
// qwen35.decision.type).
[[nodiscard]] bool Probe(std::string_view model_root);
[[nodiscard]] bool Resolve(std::string_view model_root, std::string* error);

}  // namespace gufo::models::qwen38_jlens

#endif  // QWEN38_JLENS_PROBE_HPP_

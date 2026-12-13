// SPDX-License-Identifier: Apache-2.0
// Shape of pplx-decider-gufo-extension src/probe.cpp (MIT, LICENSES/pplx-decider.txt).
#include "src/qwen38/probe.hpp"

#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/text.hpp>

#include "src/qwen38/source_host.hpp"

namespace gufo::models::qwen38_jlens {

bool Probe(std::string_view model_root) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(model_root, ec))
    return false;
  std::string error;
  const auto reader =
      gufo::core::GgufReader::OpenFile(std::string(model_root), &error);
  if (!reader)
    return false;
  if (reader->GetMetadataString("qwen35.decision.type").has_value())
    return false;
  // The file must be one core's Qwen3.8-27B provider runs: the lens reads
  // that runner's residual stream.
  const auto* core = gufo::ext::FindTextProvider(kCoreProviderId);
  return core != nullptr && core->probe_gguf != nullptr &&
         core->probe_gguf(*reader);
}

bool Resolve(std::string_view model_root, std::string* error) {
  if (Probe(model_root))
    return true;
  if (error)
    *error = "not a Qwen3.8-27B GGUF that Gufo's Qwen provider (" +
             std::string(kCoreProviderId) +
             ") accepts: " + std::string(model_root);
  return false;
}

}  // namespace gufo::models::qwen38_jlens

// SPDX-License-Identifier: Apache-2.0
// Registration as in pplx-decider-gufo-extension src/provider.cpp (MIT,
// LICENSES/pplx-decider.txt). Scaffold: Decide answers {"op":"info"} only and
// never creates the core runner.
#include <filesystem>
#include <gufo/ext/decision.hpp>
#include <gufo/ext/generated/qwen38_jlens_constants.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>
#include <memory>

#include "src/qwen38/probe.hpp"

namespace {

using gufo::json::Value;

class InfoRunner final : public gufo::ext::DecisionRunner {
public:
  InfoRunner(std::string model, std::string lens)
      : model_(std::move(model)), lens_(std::move(lens)) {}

  Value Decide(const Value& request) override {
    if (!request.is_object() || request.member_str("op") != "info")
      throw std::invalid_argument(
          "this scaffold answers {\"op\":\"info\"} only");
    Value out = Value::object();
    out["extension"] = "qwen38_jlens";
    out["model"] = std::filesystem::path(model_).filename().string();
    out["lens_file"] = lens_.empty()
                           ? std::string()
                           : std::filesystem::path(lens_).filename().string();
    out["lens_present"] = !lens_.empty() && std::filesystem::is_regular_file(lens_);
    std::string error;
    const auto reader = gufo::core::GgufReader::OpenFile(model_, &error);
    out["core_probe_provider_found"] =
        reader && gufo::ext::ProbeTextProvider(*reader) != nullptr;
    const auto* provider = gufo::ext::FindTextProvider("qwen27-q4");
    out["core_find_provider_found"] = provider != nullptr;
    out["runner_created"] = false;
    return out;
  }
  std::string ModelId() const override { return "qwen3.8-27b-jlens"; }

private:
  std::string model_, lens_;
};

std::unique_ptr<gufo::ext::DecisionRunner> CreateRunner(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error) {
  std::string reason;
  if (!gufo::models::qwen38_jlens::Resolve(options.model_root, &reason)) {
    if (error)
      *error = reason;
    return nullptr;
  }
  std::string lens;
  if (const auto* given = gufo::ext::FindOption<std::string>(
          options.provider_options, "--lens"))
    lens = *given;
  return std::make_unique<InfoRunner>(options.model_root, lens);
}

}  // namespace

void qwen38_jlens_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_qwen38_jlens::kProvider_qwen38_jlens);
  registry.AddDecisionProvider({
      .id = "qwen38-jlens",
      .probe = &gufo::models::qwen38_jlens::Probe,
      .resolve = &gufo::models::qwen38_jlens::Resolve,
      .create = &CreateRunner,
  });
}

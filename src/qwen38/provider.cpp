// SPDX-License-Identifier: Apache-2.0
// The qwen38-jlens decision provider. Registration as in
// pplx-decider-gufo-extension src/provider.cpp (MIT, LICENSES/pplx-decider.txt).
//
// create: the lens file (--lens, default beside the model), the readout head
// from the GGUF, the core Qwen3.8-27B runner as the activation source, and
// the device readout; Decide routes the /v1/systemone contract through them
// (src/qwen38/decider.cpp). There is no CPU provider.
#include <algorithm>
#include <filesystem>
#include <gufo/ext/decision.hpp>
#include <gufo/ext/generated/qwen38_jlens_constants.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <stdexcept>
#include <string>

#include "src/qwen38/decider.hpp"
#include "src/qwen38/head_gguf.hpp"
#include "src/qwen38/probe.hpp"
#include "src/qwen38/prompt.hpp"
#include "src/qwen38/source_host.hpp"

#include "src/jlens/readout_hip.hpp"

namespace {

namespace jl = gufo::models::qwen38_jlens;

constexpr std::string_view kDefaultLensFile = "Qwen3.8-27B_jacobian_lens.pt";

std::string LensPath(const gufo::ext::DecisionRunnerOptions& options) {
  if (const auto* given = gufo::ext::FindOption<std::string>(
          options.provider_options, "--lens"))
    return *given;
  return (std::filesystem::path(options.model_root).parent_path() /
          kDefaultLensFile)
      .string();
}

std::string FileName(const std::string& path) {
  return std::filesystem::path(path).filename().string();
}

// What the device readout reads from; outlives it (DeciderParts::resources).
struct Resources {
  Resources(const std::string& lens_path, const gufo::core::GgufReader& reader)
      : lens(jlens::LensFile::Open(lens_path)), head(jl::LoadQwenHead(reader)) {}
  jlens::LensFile lens;
  jl::QwenHead head;
};

std::unique_ptr<gufo::ext::DecisionRunner> Create(
    const gufo::ext::DecisionRunnerOptions& options) {
  std::string reason;
  if (!jl::Resolve(options.model_root, &reason))
    throw std::runtime_error(reason);
  const std::string lens_path = LensPath(options);
  std::error_code ec;
  if (!std::filesystem::is_regular_file(lens_path, ec))
    throw std::runtime_error("lens file not found: " + lens_path +
                             " (pass --lens)");
  std::string open_error;
  std::shared_ptr<const gufo::core::GgufReader> reader =
      gufo::core::GgufReader::OpenFile(options.model_root, &open_error);
  if (!reader)
    throw std::runtime_error("cannot open " + options.model_root + ": " +
                             open_error);
  // The lens and the head first: they fail fast, before the 27B is loaded.
  const auto resources = std::make_shared<Resources>(lens_path, *reader);
  const jlens::HeadSpec& head = resources->head.Spec();

  jl::DeciderParts parts;
  if (options.maximum_context_tokens > 0)
    parts.limits.max_tokens =
        std::min(parts.limits.max_tokens, options.maximum_context_tokens);
  parts.d_model = head.d_model;
  parts.vocab = head.vocab;
  parts.anchor_layer = head.anchor_layer;
  parts.lens = {.file = FileName(lens_path),
                .d_model = resources->lens.d_model,
                .n_prompts = resources->lens.n_prompts,
                .source_layers = resources->lens.source_layers};
  parts.base = {.file = FileName(options.model_root),
                .quantization = reader->GetQuantizationLabel(),
                .unembed_type = std::string(resources->head.UnembedType()),
                .provider = std::string(jl::kCoreProviderId)};
  parts.prompt = jl::QwenPrompt::FromGguf(*reader);

  auto source = jl::HostActivationSource::Create({
      .model_path = options.model_root,
      .reader = reader,
      .max_context = static_cast<std::uint32_t>(parts.limits.max_tokens),
  });
  parts.limits.max_tokens = std::min(parts.limits.max_tokens, source->MaxTokens());
  parts.base.provider = source->ProviderId();
  parts.source = std::move(source);
  parts.readout = jlens::CreateHip(resources->lens, head);
  parts.resources = resources;
  return std::make_unique<jl::LensDecider>(std::move(parts));
}

std::unique_ptr<gufo::ext::DecisionRunner> CreateRunner(
    const gufo::ext::DecisionRunnerOptions& options, std::string* error) {
  try {
    return Create(options);
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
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

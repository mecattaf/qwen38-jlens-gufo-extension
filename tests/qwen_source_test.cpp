// SPDX-License-Identifier: Apache-2.0
// HostActivationSource against a fake core text runner registered through the
// public provider registry, on the host header this target was compiled
// with: stock (last layer only) or with hidden-state layer selection.
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "src/qwen38/probe.hpp"
#include "src/qwen38/source_host.hpp"
#include "tests/qwen_support.hpp"

namespace {

using namespace qwen38_test;
namespace jl = gufo::models::qwen38_jlens;
using gufo::ext::TextHiddenStateStatus;

FakeRunnerConfig g_config;
std::shared_ptr<FakeRunnerLog> g_log = std::make_shared<FakeRunnerLog>();
bool g_create_fails = false;

bool AcceptTiny(const gufo::core::GgufReader& reader) {
  return reader.GetMetadataString("general.architecture").value_or("") ==
             "qwen35" &&
         reader.GetMetadataUint32("qwen35.embedding_length").value_or(0) == 16;
}
bool RejectAll(const gufo::core::GgufReader&) { return false; }

std::shared_ptr<gufo::ext::TextModelRunner> CreateFake(
    const gufo::ext::TextRunnerOptions& options, std::string* error) {
  if (g_create_fails) {
    if (error)
      *error = "fake runner refused";
    return nullptr;
  }
  // The source passes the GGUF it resolved and the lens context.
  if (!options.reader || options.max_context != 512 || options.session_count != 1) {
    if (error)
      *error = "unexpected runner options";
    return nullptr;
  }
  return std::make_shared<FakeRunner>(g_config, g_log);
}

std::vector<std::uint8_t> TinyModel(bool with_mtp) {
  GgufBuilder gguf;
  gguf.Str("general.architecture", "qwen35")
      .U32("qwen35.embedding_length", 16)
      .U32("qwen35.block_count", with_mtp ? 5 : 4);
  if (with_mtp)
    gguf.U32("qwen35.nextn_predict_layers", 1);
  return gguf.Build();
}

void RegisterProviders() {
  gufo::ext::RegisterTextProvider({.id = std::string(jl::kCoreProviderId),
                                   .probe_gguf = &AcceptTiny,
                                   .create = &CreateFake});
  gufo::ext::RegisterTextProvider(
      {.id = "test-rejects", .probe_gguf = &RejectAll, .create = &CreateFake});
  gufo::ext::RegisterTextProvider(
      {.id = "test-no-create", .probe_gguf = &AcceptTiny, .create = nullptr});
}

std::unique_ptr<jl::HostActivationSource> Make(
    const std::vector<std::uint8_t>& model, std::string provider = std::string(
                                                jl::kCoreProviderId)) {
  return jl::HostActivationSource::Create({.model_path = "tiny.gguf",
                                           .reader = OpenGguf(model),
                                           .max_context = 512,
                                           .session_count = 1,
                                           .provider_id = std::move(provider)});
}

bool SameValues(const jlens::Activations& a,
                const std::vector<std::uint32_t>& tokens,
                const std::vector<std::uint32_t>& layers) {
  if (a.rows != tokens.size() || a.width != 16 || a.layers != layers ||
      a.values.size() != tokens.size() * layers.size() * 16)
    return false;
  std::size_t i = 0;
  for (const auto t : tokens)
    for (const auto l : layers)
      for (std::size_t c = 0; c < 16; ++c)
        if (a.values[i++] != FakeValue(t, l, c))
          return false;
  return true;
}

void CheckErrorText() {
  Expect(jl::StockHostLayerError(63) ==
             "per-layer readout needs a Gufo host with hidden-state layer "
             "selection (gufo-org/gufo PR \"feat(ext): select decoder layers "
             "for text hidden-state encoding\"); this host serves layer 63 only",
         "the stock-host error names the host change and the anchor layer");
}

void CheckLayerCount() {
  const auto with_mtp = TinyModel(true);
  const auto plain = TinyModel(false);
  Expect(jl::QwenDecoderLayerCount(*OpenGguf(with_mtp)) == 4,
         "embedded MTP layers are not decoder layers");
  Expect(jl::QwenDecoderLayerCount(*OpenGguf(plain)) == 4,
         "block_count without MTP");
  const auto none = GgufBuilder().Str("general.architecture", "qwen35").Build();
  Expect(jl::QwenDecoderLayerCount(*OpenGguf(none)) == 0,
         "no block_count, no layers");
}

void CheckResolveAndEncode() {
  g_config = {};
  const auto model = TinyModel(true);
  auto source = Make(model);
  Expect(source->LayerCount() == 4 && source->Width() == 16 &&
             source->MaxTokens() == 32 && source->AnchorLayer() == 3,
         "layers, width and limit come from the model file and the runner");
  Expect(source->ProviderId() == jl::kCoreProviderId,
         "the core provider is the one resolved");
  Expect(source->LayerSelect() == jl::kHostHeaderHasLayerSelect,
         "layer selection follows the host header when the runner reports "
         "layers");

  const std::vector<std::uint32_t> tokens{7, 3, 250};
  const std::vector<std::uint32_t> anchor{3};
  const auto last = source->Encode(tokens, anchor);
  Expect(SameValues(last, tokens, anchor), "the anchor layer is the last "
                                           "decoder layer's residual");
  if constexpr (jl::kHostHeaderHasLayerSelect) {
    Expect(g_log->last_layers == anchor,
           "a layer-selecting host is asked for the anchor by number");
    const std::vector<std::uint32_t> some{0, 2, 3};
    const auto many = source->Encode(tokens, some);
    Expect(SameValues(many, tokens, some), "[token][layer][width] for a "
                                           "selection");
    Expect(g_log->last_layers == some, "the selection is passed through");
  } else {
    Expect(g_log->last_layers.empty(),
           "a stock host is asked with an empty selection");
    const std::vector<std::uint32_t> source_layer{0};
    const auto message = Throws<std::invalid_argument>(
        [&] { (void)source->Encode(tokens, source_layer); });
    Expect(message && *message == jl::StockHostLayerError(3),
           "a stock host rejects a source layer with the host-change text");
  }

  // Invalid requests never reach the runner.
  const std::size_t calls = g_log->calls;
  const std::vector<std::uint32_t> none{};
  const std::vector<std::uint32_t> unordered{2, 1};
  const std::vector<std::uint32_t> outside{4};
  const std::vector<std::uint32_t> too_many(33, 1);
  Expect(Throws<std::invalid_argument>([&] { (void)source->Encode(tokens, none); })
             .has_value(),
         "no layers is invalid");
  Expect(Throws<std::invalid_argument>(
             [&] { (void)source->Encode(tokens, unordered); })
             .has_value(),
         "unordered layers are invalid");
  Expect(Throws<std::invalid_argument>(
             [&] { (void)source->Encode(tokens, outside); })
             .has_value(),
         "a layer past the last is invalid");
  Expect(Throws<std::invalid_argument>([&] { (void)source->Encode(none, anchor); })
             .has_value(),
         "no tokens is invalid");
  Expect(Throws<std::invalid_argument>(
             [&] { (void)source->Encode(too_many, anchor); })
             .has_value(),
         "more tokens than the encoder takes is invalid");
  Expect(g_log->calls == calls, "invalid requests are not executed");
}

void CheckStockRunner() {
  // A runner that reports no layer count is a stock host's runner, whatever
  // header this test was compiled with.
  g_config = {};
  g_config.report_layers = false;
  const auto model = TinyModel(true);
  auto source = Make(model);
  Expect(!source->LayerSelect(), "no reported layers, no selection");
  Expect(source->LayerCount() == 4, "the model file gives the layer count");
  const std::vector<std::uint32_t> tokens{1, 2};
  const std::vector<std::uint32_t> anchor{3};
  const auto last = source->Encode(tokens, anchor);
  Expect(SameValues(last, tokens, anchor) && g_log->last_layers.empty(),
         "a stock runner serves the anchor from an empty selection");
  for (const std::vector<std::uint32_t>& layers :
       {std::vector<std::uint32_t>{0}, std::vector<std::uint32_t>{2, 3}}) {
    const auto message = Throws<std::invalid_argument>(
        [&] { (void)source->Encode(tokens, layers); });
    Expect(message && *message == jl::StockHostLayerError(3),
           "a stock runner rejects source layers with the host-change text");
  }
}

void CheckStatusMapping() {
  const auto model = TinyModel(true);
  const std::vector<std::uint32_t> tokens{1, 2};
  const std::vector<std::uint32_t> anchor{3};
  g_config = {};
  g_config.forced = TextHiddenStateStatus::kInvalidInput;
  g_config.forced_message = "bad token";
  {
    auto source = Make(model);
    const auto message = Throws<std::invalid_argument>(
        [&] { (void)source->Encode(tokens, anchor); });
    Expect(message && message->find("bad token") != std::string::npos,
           "kInvalidInput becomes std::invalid_argument with the runner's text");
  }
  for (const auto status :
       {TextHiddenStateStatus::kFailed, TextHiddenStateStatus::kCancelled}) {
    g_config.forced = status;
    g_config.forced_message = "device fault";
    auto source = Make(model);
    bool runtime = false;
    bool invalid = false;
    try {
      (void)source->Encode(tokens, anchor);
    } catch (const std::invalid_argument&) {
      invalid = true;
    } catch (const std::runtime_error& e) {
      runtime = std::string(e.what()).find("device fault") != std::string::npos;
    }
    Expect(runtime && !invalid,
           "kFailed and kCancelled become std::runtime_error");
  }
  g_config = {};
}

void CheckResolutionErrors() {
  g_config = {};
  const auto model = TinyModel(true);
  const auto missing = Throws<std::runtime_error>([&] {
    (void)Make(model, "test-missing");
  });
  Expect(missing && missing->find("test-missing") != std::string::npos,
         "a missing provider is named");
  const auto rejects = Throws<std::runtime_error>([&] {
    (void)Make(model, "test-rejects");
  });
  Expect(rejects && rejects->find("does not accept") != std::string::npos &&
             rejects->find(jl::kCoreProviderId) != std::string::npos,
         "a provider that does not accept the file says so and names the "
         "provider the file probes as");
  const auto no_create = Throws<std::runtime_error>([&] {
    (void)Make(model, "test-no-create");
  });
  Expect(no_create && no_create->find("GPU build") != std::string::npos,
         "a provider without a runner factory names the GPU build");
  g_create_fails = true;
  const auto refused = Throws<std::runtime_error>([&] { (void)Make(model); });
  Expect(refused && refused->find("fake runner refused") != std::string::npos,
         "the runner factory's error is passed on");
  g_create_fails = false;
  const auto other =
      GgufBuilder().Str("general.architecture", "llama").U32("llama.block_count", 4).Build();
  const auto unknown = Throws<std::runtime_error>([&] { (void)Make(other); });
  Expect(unknown && unknown->find("does not accept") != std::string::npos,
         "a file the core provider does not accept is refused");
  if constexpr (jl::kHostHeaderHasLayerSelect) {
    g_config.reported_layers = 6;
    const auto mismatch = Throws<std::invalid_argument>([&] { (void)Make(model); });
    Expect(mismatch && mismatch->find("6 decoder layers") != std::string::npos,
           "a runner layer count that disagrees with the file is refused");
    g_config = {};
  }
}

void CheckProbe(const std::filesystem::path& scratch) {
  std::filesystem::create_directories(scratch);
  const auto write = [&](const std::string& name,
                         const std::vector<std::uint8_t>& bytes) {
    const auto path = scratch / name;
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    return path.string();
  };
  const auto good = write("qwen_probe_good.gguf", TinyModel(true));
  auto decision_bytes = GgufBuilder()
                            .Str("general.architecture", "qwen35")
                            .U32("qwen35.embedding_length", 16)
                            .U32("qwen35.block_count", 4)
                            .Str("qwen35.decision.type", "d1")
                            .Build();
  const auto decision = write("qwen_probe_decision.gguf", decision_bytes);
  Expect(jl::Probe(good), "the probe accepts a file the core provider accepts");
  Expect(!jl::Probe(decision), "the probe leaves decision checkpoints alone");
  Expect(!jl::Probe((scratch / "missing.gguf").string()),
         "the probe rejects a missing file");
  std::string error;
  Expect(!jl::Resolve(decision, &error) &&
             error.find(jl::kCoreProviderId) != std::string::npos,
         "Resolve explains a refusal");
}

}  // namespace

int main(int argc, char** argv) {
  std::printf("host header hidden-state layer selection: %s\n",
              jl::kHostHeaderHasLayerSelect ? "yes" : "no");
  RegisterProviders();
  try {
    CheckErrorText();
    CheckLayerCount();
    CheckResolveAndEncode();
    CheckStockRunner();
    CheckStatusMapping();
    CheckResolutionErrors();
    CheckProbe(argc > 1 ? std::filesystem::path(argv[1])
                        : std::filesystem::current_path() / "qwen_source_test");
  } catch (const std::exception& e) {
    Expect(false, std::string("unexpected exception: ") + e.what());
  }
  return Finish("qwen38_jlens.qwen_source");
}

// SPDX-License-Identifier: Apache-2.0
// Gate G2 capture (docs/EVALUATION.md): the residual stream that Gufo's own
// Qwen3.8-27B runner returns, for every decoder layer, as float32 .npy files
// for tools/eval/compare.py --acts.
//
// This program is NOT part of the extension and is not built by it. It is
// built inside a Gufo checkout that has hidden-state layer selection
// (gufo-org/gufo PR #2001), as one more Qwen HIP test executable
// (docs/RECIPES.md, "G2 capture"). Reason: outside a Gufo host nothing
// registers the in-tree Qwen text provider, and an external extension may not
// link the in-tree Qwen module. Here the provider is registered the way the
// host registers it, and the runner is created through the provider's own
// `create`, the same path the extension's provider takes inside `gufo serve`.
//
//   qwen_hidden_states_dump --gguf PATH.gguf --prompts FILE --out-dir DIR
//
// FILE has one line per prompt: `<id> <comma-separated token ids>`. One model
// load serves every line; DIR/<id>.npy is float32 [token][layer][width] with
// every decoder layer (64 on Qwen3.8-27B), layer l = output of block l, not
// normalized.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <gufo/ext/registry.hpp>

#include "src/ext/text.hpp"
#include "src/formats/gguf/cpp/gguf_reader.hpp"

void qwen_provider_register(gufo::ext::Registry& registry);

namespace {

[[noreturn]] void Die(const std::string& message) {
  std::fprintf(stderr, "qwen_hidden_states_dump: %s\n", message.c_str());
  std::exit(2);
}

std::vector<std::uint32_t> ParseIds(const std::string& text) {
  std::vector<std::uint32_t> out;
  std::size_t i = 0;
  while (i < text.size()) {
    std::size_t j = text.find(',', i);
    if (j == std::string::npos) j = text.size();
    try {
      out.push_back(static_cast<std::uint32_t>(std::stoul(text.substr(i, j - i))));
    } catch (const std::exception&) {
      Die("bad token id list '" + text + "'");
    }
    i = j + 1;
  }
  return out;
}

void WriteNpy(const std::string& path, const std::vector<float>& values,
              std::size_t rows, std::size_t layers, std::size_t width) {
  std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                       std::to_string(rows) + ", " + std::to_string(layers) +
                       ", " + std::to_string(width) + "), }";
  while ((10 + header.size() + 1) % 64 != 0) header.push_back(' ');
  header.push_back('\n');
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) Die("cannot write " + path);
  out.write("\x93NUMPY\x01\x00", 8);
  const auto length = static_cast<std::uint16_t>(header.size());
  const char le[2] = {static_cast<char>(length & 0xFF), static_cast<char>(length >> 8)};
  out.write(le, 2);
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  out.write(reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(float)));
  if (!out) Die("write failed for " + path);
}

double Since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int main(int argc, char** argv) {
  std::string gguf, prompts_path, out_dir;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (i + 1 >= argc) Die("missing value after " + arg);
    if (arg == "--gguf") gguf = argv[++i];
    else if (arg == "--prompts") prompts_path = argv[++i];
    else if (arg == "--out-dir") out_dir = argv[++i];
    else Die("unknown argument " + arg);
  }
  if (gguf.empty() || prompts_path.empty() || out_dir.empty())
    Die("usage: --gguf PATH --prompts FILE --out-dir DIR");
  struct Job { std::string id; std::vector<std::uint32_t> tokens; };
  std::vector<Job> jobs;
  {
    std::ifstream in(prompts_path);
    if (!in) Die("cannot read " + prompts_path);
    std::string id, ids;
    while (in >> id >> ids) jobs.push_back({id, ParseIds(ids)});
  }
  if (jobs.empty()) Die("no prompts in " + prompts_path);
  try {
    static gufo::ext::Registry registry;
    registry.BeginExtension({.name = "qwen", .version = "", .source = ""});  // as the host does before an entry point
    qwen_provider_register(registry);
    const gufo::ext::TextProvider* provider = gufo::ext::FindTextProvider("qwen27-q4");
    if (provider == nullptr || provider->create == nullptr)
      Die("the in-tree Qwen provider qwen27-q4 is not available in this build");
    const auto t0 = std::chrono::steady_clock::now();
    std::string error;
    auto owner = gufo::core::GgufReader::OpenFile(gguf, &error);
    if (!owner) Die("cannot open " + gguf + ": " + error);
    std::shared_ptr<const gufo::core::GgufReader> reader(std::move(owner));
    if (provider->probe_gguf != nullptr && !provider->probe_gguf(*reader))
      Die("qwen27-q4 does not accept " + gguf);
    gufo::ext::TextRunnerOptions options{.model_path = gguf, .reader = reader, .max_context = 512};
    std::shared_ptr<gufo::ext::TextModelRunner> runner = provider->create(options, &error);
    if (!runner) Die("could not create the runner: " + error);
    const auto encoding = runner->HiddenStateEncoding();
    if (!encoding || encoding->layer_count == 0)
      Die("this host has no hidden-state layer selection (layer_count 0)");
    std::vector<std::uint32_t> layers;
    for (std::size_t l = 0; l < encoding->layer_count; ++l)
      layers.push_back(static_cast<std::uint32_t>(l));
    std::fprintf(stderr, "provider %s layers=%zu width=%zu prompts=%zu create %.2f s\n",
                 provider->id.c_str(), layers.size(), encoding->width, jobs.size(), Since(t0));
    for (const auto& job : jobs) {
      const auto t1 = std::chrono::steady_clock::now();
      gufo::ext::TextHiddenStates states;
      gufo::ext::TextHiddenStateRequest request{};
      request.tokens = job.tokens;
      request.layers = layers;
      if (runner->EncodeHiddenStates(request, &states, &error) != gufo::ext::TextHiddenStateStatus::kOk)
        Die(job.id + ": encoding failed: " + error);
      if (states.rows != job.tokens.size() || states.layers.size() != layers.size() ||
          states.values.size() != states.rows * layers.size() * states.width)
        Die(job.id + ": unexpected shape");
      const std::string path = out_dir + "/" + job.id + ".npy";
      WriteNpy(path, states.values, states.rows, layers.size(), states.width);
      std::fprintf(stderr, "%s: [%zu][%zu][%zu] encode %.3f s -> %s\n", job.id.c_str(), states.rows,
                   layers.size(), states.width, Since(t1), path.c_str());
    }
  } catch (const std::exception& e) {
    Die(e.what());
  }
  return 0;
}

// SPDX-License-Identifier: Apache-2.0
// Gate G2 capture (docs/EVALUATION.md): the residual stream the host returns,
// written as float32 .npy for tools/eval/compare.py --acts.
//
//   jlens_capture_acts --gguf PATH.gguf --tokens 760,7919,... --out FILE.npy
//       [--layers 0-63]
//   jlens_capture_acts --gguf PATH.gguf --prompts FILE --out-dir DIR
//       [--layers 0-63]
//
// Creates Gufo's own Qwen runner through HostActivationSource, encodes the
// token ids and writes `[token][layer][width]` for the chosen decoder layers
// (default: every layer, which on a stock host is refused except the last
// one). With --prompts, each line is `<id> <comma-separated token ids>` and
// one model load serves every line (DIR/<id>.npy). Needs the GPU; nothing
// here reads a lens or the head.
//
// A standalone tool is not a Gufo host, so nothing has registered the in-tree
// Qwen text provider. When the build has the in-tree Qwen module (target
// gufo_qwen_hip, in-tree builds only), extension.cmake defines
// JLENS_CAPTURE_REGISTER_QWEN and the tool registers it the way the host does,
// through the module's registration function.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gufo/ext/registry.hpp>

#include "src/qwen38/source_host.hpp"

#if defined(JLENS_CAPTURE_REGISTER_QWEN)
void qwen_provider_register(gufo::ext::Registry& registry);
#endif

namespace {

[[noreturn]] void Die(const std::string& message) {
  std::fprintf(stderr, "jlens_capture_acts: %s\n", message.c_str());
  std::exit(2);
}

std::vector<std::uint32_t> ParseList(const std::string& text) {
  std::vector<std::uint32_t> out;
  std::size_t i = 0;
  while (i < text.size()) {
    std::size_t j = text.find(',', i);
    if (j == std::string::npos) j = text.size();
    const std::string item = text.substr(i, j - i);
    if (item.empty()) Die("empty item in list '" + text + "'");
    try {
      const std::size_t dash = item.find('-');
      if (dash == std::string::npos) {
        out.push_back(static_cast<std::uint32_t>(std::stoul(item)));
      } else {
        const auto a = std::stoul(item.substr(0, dash));
        const auto b = std::stoul(item.substr(dash + 1));
        if (b < a) Die("descending range '" + item + "'");
        for (auto v = a; v <= b; ++v) out.push_back(static_cast<std::uint32_t>(v));
      }
    } catch (const std::exception&) {
      Die("bad list item '" + item + "'");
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
  // Version 1.0: 10 bytes of preamble, header padded to a multiple of 64
  // with spaces and ended by a newline.
  while ((10 + header.size() + 1) % 64 != 0) header.push_back(' ');
  header.push_back('\n');
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) Die("cannot write " + path);
  const char magic[] = "\x93NUMPY\x01\x00";
  out.write(magic, 8);
  const std::uint16_t length = static_cast<std::uint16_t>(header.size());
  const char le[2] = {static_cast<char>(length & 0xFF),
                      static_cast<char>(length >> 8)};
  out.write(le, 2);
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  out.write(reinterpret_cast<const char*>(values.data()),
            static_cast<std::streamsize>(values.size() * sizeof(float)));
  if (!out) Die("write failed for " + path);
}

}  // namespace

int main(int argc, char** argv) {
  std::string gguf, tokens_text, out_path, layers_text, prompts_path, out_dir;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) Die("missing value after " + arg);
      return argv[++i];
    };
    if (arg == "--gguf") gguf = value();
    else if (arg == "--tokens") tokens_text = value();
    else if (arg == "--out") out_path = value();
    else if (arg == "--layers") layers_text = value();
    else if (arg == "--prompts") prompts_path = value();
    else if (arg == "--out-dir") out_dir = value();
    else Die("unknown argument " + arg);
  }
  // (id, tokens, output path) for every encode.
  struct Job { std::string id; std::vector<std::uint32_t> tokens; std::string out; };
  std::vector<Job> jobs;
  if (!prompts_path.empty()) {
    if (gguf.empty() || out_dir.empty() || !tokens_text.empty())
      Die("usage: --gguf PATH --prompts FILE --out-dir DIR [--layers LIST]");
    std::ifstream in(prompts_path);
    if (!in) Die("cannot read " + prompts_path);
    std::string id, toks;
    while (in >> id >> toks) jobs.push_back({id, ParseList(toks), out_dir + "/" + id + ".npy"});
    if (jobs.empty()) Die("no prompts in " + prompts_path);
  } else {
    if (gguf.empty() || tokens_text.empty() || out_path.empty())
      Die("usage: --gguf PATH --tokens LIST --out FILE.npy [--layers LIST]");
    jobs.push_back({"tokens", ParseList(tokens_text), out_path});
  }
  try {
#if defined(JLENS_CAPTURE_REGISTER_QWEN)
    static gufo::ext::Registry registry;
    if (gufo::ext::FindTextProvider("qwen27-q4") == nullptr)
      qwen_provider_register(registry);
#endif
    using gufo::models::qwen38_jlens::HostActivationSource;
    using gufo::models::qwen38_jlens::HostSourceOptions;
    std::size_t longest = 0;
    for (const auto& job : jobs) longest = job.tokens.size() > longest ? job.tokens.size() : longest;
    HostSourceOptions options;
    options.model_path = gguf;
    options.max_context = static_cast<std::uint32_t>(longest > 512 ? longest : 512);
    const auto t0 = std::chrono::steady_clock::now();
    auto source = HostActivationSource::Create(options);
    const double create_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::vector<std::uint32_t> layers;
    if (layers_text.empty()) {
      for (std::size_t l = 0; l < source->LayerCount(); ++l)
        layers.push_back(static_cast<std::uint32_t>(l));
    } else {
      layers = ParseList(layers_text);
    }
    std::fprintf(stderr, "layer_select=%s layers=%zu prompts=%zu create %.2f s\n",
                 source->LayerSelect() ? "yes" : "no", layers.size(), jobs.size(), create_s);
    for (const auto& job : jobs) {
      const auto t1 = std::chrono::steady_clock::now();
      const jlens::Activations acts = source->Encode(job.tokens, layers);
      const double encode_s =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
      WriteNpy(job.out, acts.values, acts.rows, acts.layers.size(), acts.width);
      std::fprintf(stderr, "%s: wrote %s: [%zu][%zu][%zu] encode %.3f s\n", job.id.c_str(),
                   job.out.c_str(), acts.rows, acts.layers.size(), acts.width, encode_s);
    }
  } catch (const std::exception& error) {
    Die(error.what());
  }
  return 0;
}

// SPDX-License-Identifier: Apache-2.0
// Gate G2 capture (docs/EVALUATION.md): the residual stream the host returns,
// written as float32 .npy for tools/eval/compare.py --acts.
//
//   jlens_capture_acts --gguf PATH.gguf --tokens 760,7919,... --out FILE.npy
//       [--layers 0-63]
//
// Creates Gufo's own Qwen runner through HostActivationSource, encodes the
// token ids once and writes `[token][layer][width]` for the chosen decoder
// layers (default: every layer, which on a stock host is refused except the
// last one). Needs the GPU; nothing here reads a lens or the head.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/qwen38/source_host.hpp"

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
  std::string gguf, tokens_text, out_path, layers_text;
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
    else Die("unknown argument " + arg);
  }
  if (gguf.empty() || tokens_text.empty() || out_path.empty())
    Die("usage: --gguf PATH --tokens LIST --out FILE.npy [--layers LIST]");
  try {
    using gufo::models::qwen38_jlens::HostActivationSource;
    using gufo::models::qwen38_jlens::HostSourceOptions;
    const std::vector<std::uint32_t> tokens = ParseList(tokens_text);
    HostSourceOptions options;
    options.model_path = gguf;
    options.max_context = static_cast<std::uint32_t>(
        tokens.size() > 512 ? tokens.size() : 512);
    auto source = HostActivationSource::Create(options);
    std::vector<std::uint32_t> layers;
    if (layers_text.empty()) {
      for (std::size_t l = 0; l < source->LayerCount(); ++l)
        layers.push_back(static_cast<std::uint32_t>(l));
    } else {
      layers = ParseList(layers_text);
    }
    std::fprintf(stderr, "layer_select=%s layers=%zu tokens=%zu\n",
                 source->LayerSelect() ? "yes" : "no", layers.size(),
                 tokens.size());
    const jlens::Activations acts = source->Encode(tokens, layers);
    WriteNpy(out_path, acts.values, acts.rows, acts.layers.size(), acts.width);
    std::fprintf(stderr, "wrote %s: [%zu][%zu][%zu]\n", out_path.c_str(),
                 acts.rows, acts.layers.size(), acts.width);
  } catch (const std::exception& error) {
    Die(error.what());
  }
  return 0;
}

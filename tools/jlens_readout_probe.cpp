// SPDX-License-Identifier: Apache-2.0
// Gate G1 probe (plan 1.8): feed saved FP32 activations to the device readout
// and write the rows as JSON.
//
//   jlens_readout_probe --lens PATH.pt --gguf PATH.gguf --h FILE.npy
//       --layers LIST --top-k N --out FILE.json
//       [--file-layers LIST] [--positions LIST] [--max-resident N]
//       [--chunk-rows N] [--device N] [--no-split]
//
// FILE.npy is little-endian float32, C order, shape [token][layer][width]
// (width == the lens d_model). The layer axis holds the model layers named by
// --file-layers (default 0..n-1, the whole stack); --layers picks the ones to
// read out (default: all of the file's). --positions defaults to every token.
// LIST is comma separated numbers and a-b ranges, e.g. "16-62,63".
// The head (norm weight, eps, unembedding) comes from LoadQwenHead, declared
// in src/qwen38/head_gguf.hpp (qwen-source package); until that file lands the
// identical declaration below stands in for it.
#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/jlens/api.hpp"
#include "src/jlens/readout_hip.hpp"

#if defined(__has_include) && __has_include("src/qwen38/head_gguf.hpp")
#include "src/qwen38/head_gguf.hpp"
#else
// Same signature as src/qwen38/head_gguf.hpp declares it (global namespace).
jlens::HeadSpec LoadQwenHead(const std::string& gguf_path);
#endif

namespace {

[[noreturn]] void Die(const std::string& msg) {
  std::fprintf(stderr, "jlens_readout_probe: %s\n", msg.c_str());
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
    const std::size_t dash = item.find('-');
    try {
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

struct Npy {
  std::vector<std::size_t> shape;
  std::vector<float> data;
};

Npy LoadNpy(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) Die("cannot open " + path);
  std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                          std::istreambuf_iterator<char>());
  if (bytes.size() < 10 || std::memcmp(bytes.data(), "\x93NUMPY", 6) != 0) {
    Die(path + " is not an .npy file");
  }
  const unsigned major = static_cast<unsigned char>(bytes[6]);
  std::size_t header_len = 0, header_at = 0;
  if (major == 1) {
    header_len = static_cast<unsigned char>(bytes[8]) |
                 (static_cast<unsigned char>(bytes[9]) << 8);
    header_at = 10;
  } else if (major == 2 || major == 3) {
    if (bytes.size() < 12) Die("truncated .npy header");
    for (int b = 0; b < 4; ++b) {
      header_len |= static_cast<std::size_t>(static_cast<unsigned char>(bytes[8 + b])) << (8 * b);
    }
    header_at = 12;
  } else {
    Die("unsupported .npy version");
  }
  if (header_at + header_len > bytes.size()) Die("truncated .npy header");
  const std::string header(bytes.data() + header_at, header_len);
  if (header.find("'<f4'") == std::string::npos &&
      header.find("\"<f4\"") == std::string::npos) {
    Die("the .npy must be little-endian float32 ('<f4'): " + header);
  }
  if (header.find("True") != std::string::npos &&
      header.find("fortran_order': True") != std::string::npos) {
    Die("Fortran-order .npy is not supported");
  }
  const std::size_t sp = header.find("'shape'");
  if (sp == std::string::npos) Die("no shape in .npy header");
  const std::size_t open = header.find('(', sp);
  const std::size_t close = header.find(')', open);
  if (open == std::string::npos || close == std::string::npos) Die("bad shape");
  Npy npy;
  std::string dims = header.substr(open + 1, close - open - 1);
  std::size_t i = 0;
  while (i < dims.size()) {
    while (i < dims.size() && (dims[i] == ' ' || dims[i] == ',')) ++i;
    if (i >= dims.size()) break;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(dims.c_str() + i, &end, 10);
    if (end == dims.c_str() + i) Die("bad shape '" + dims + "'");
    npy.shape.push_back(static_cast<std::size_t>(v));
    i = static_cast<std::size_t>(end - dims.c_str());
  }
  std::size_t count = 1;
  for (auto d : npy.shape) count *= d;
  const std::size_t payload = bytes.size() - header_at - header_len;
  if (payload != count * sizeof(float)) {
    Die(path + ": payload is " + std::to_string(payload) + " bytes, shape needs " +
        std::to_string(count * sizeof(float)));
  }
  npy.data.resize(count);
  std::memcpy(npy.data.data(), bytes.data() + header_at + header_len, payload);
  return npy;
}

void WriteList(std::FILE* f, const std::vector<std::uint32_t>& v) {
  std::fputc('[', f);
  for (std::size_t i = 0; i < v.size(); ++i) {
    std::fprintf(f, i ? ",%u" : "%u", v[i]);
  }
  std::fputc(']', f);
}
void WriteFloats(std::FILE* f, const std::vector<float>& v) {
  std::fputc('[', f);
  for (std::size_t i = 0; i < v.size(); ++i) {
    std::fprintf(f, i ? ",%.9g" : "%.9g", static_cast<double>(v[i]));
  }
  std::fputc(']', f);
}
std::string JsonEscape(const std::string& s) {
  std::string out;
  for (const char c : s) {
    if (c == '"' || c == '\\') {
      out += '\\';
      out += c;
    } else if (static_cast<unsigned char>(c) < 0x20) {
      out += ' ';
    } else {
      out += c;
    }
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string lens_path, gguf_path, h_path, out_path, layers_arg, file_layers_arg,
      positions_arg;
  std::size_t top_k = 32;
  jlens::HipOptions options;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto value = [&]() -> std::string {
      if (i + 1 >= argc) Die("missing value for " + a);
      return argv[++i];
    };
    if (a == "--lens") lens_path = value();
    else if (a == "--gguf") gguf_path = value();
    else if (a == "--h") h_path = value();
    else if (a == "--out") out_path = value();
    else if (a == "--layers") layers_arg = value();
    else if (a == "--file-layers") file_layers_arg = value();
    else if (a == "--positions") positions_arg = value();
    else if (a == "--top-k") top_k = std::stoul(value());
    else if (a == "--max-resident") options.max_resident_layers = std::stoul(value());
    else if (a == "--chunk-rows") options.chunk_rows = std::stoul(value());
    else if (a == "--device") options.device = std::stoi(value());
    else if (a == "--no-split") options.split_activations = false;
    else Die("unknown argument " + a);
  }
  if (lens_path.empty() || gguf_path.empty() || h_path.empty() || out_path.empty()) {
    Die("usage: --lens PATH --gguf PATH --h FILE.npy [--layers LIST] --top-k N --out FILE.json");
  }
  try {
    const Npy npy = LoadNpy(h_path);
    if (npy.shape.size() != 3) Die("the .npy must be 3-D [token][layer][width]");
    const std::size_t tokens = npy.shape[0], file_n_layers = npy.shape[1],
                      width = npy.shape[2];

    const jlens::LensFile lens = jlens::LensFile::Open(lens_path);
    if (lens.d_model != width) {
      Die("lens d_model " + std::to_string(lens.d_model) + " differs from the .npy width " +
          std::to_string(width));
    }
    const jlens::HeadSpec head = LoadQwenHead(gguf_path);
    if (head.d_model != width) Die("head d_model differs from the .npy width");

    std::vector<std::uint32_t> file_layers;
    if (file_layers_arg.empty()) {
      for (std::size_t l = 0; l < file_n_layers; ++l) file_layers.push_back(static_cast<std::uint32_t>(l));
    } else {
      file_layers = ParseList(file_layers_arg);
    }
    if (file_layers.size() != file_n_layers) {
      Die("--file-layers names " + std::to_string(file_layers.size()) +
          " layers, the .npy layer axis is " + std::to_string(file_n_layers));
    }
    const std::vector<std::uint32_t> layers =
        layers_arg.empty() ? file_layers : ParseList(layers_arg);
    std::vector<std::uint32_t> positions;
    if (positions_arg.empty()) {
      for (std::size_t t = 0; t < tokens; ++t) positions.push_back(static_cast<std::uint32_t>(t));
    } else {
      positions = ParseList(positions_arg);
    }

    jlens::Activations act;
    act.rows = tokens;
    act.width = width;
    act.layers = layers;
    act.values.resize(tokens * layers.size() * width);
    for (std::size_t li = 0; li < layers.size(); ++li) {
      std::size_t src = file_layers.size();
      for (std::size_t k = 0; k < file_layers.size(); ++k) {
        if (file_layers[k] == layers[li]) src = k;
      }
      if (src == file_layers.size()) {
        Die("layer " + std::to_string(layers[li]) + " is not in the .npy");
      }
      for (std::size_t t = 0; t < tokens; ++t) {
        std::memcpy(act.values.data() + (t * layers.size() + li) * width,
                    npy.data.data() + (t * file_n_layers + src) * width,
                    width * sizeof(float));
      }
    }

    hipDeviceProp_t prop{};
    int device = 0;
    if (hipGetDevice(&device) == hipSuccess) (void)hipGetDeviceProperties(&prop, device);

    const auto t0 = std::chrono::steady_clock::now();
    auto readout = jlens::CreateHip(lens, head, options);
    const auto t1 = std::chrono::steady_clock::now();
    const std::vector<jlens::ReadoutRow> rows = readout->Run(act, positions, top_k);
    const auto t2 = std::chrono::steady_clock::now();
    const double create_s = std::chrono::duration<double>(t1 - t0).count();
    const double run_s = std::chrono::duration<double>(t2 - t1).count();

    std::FILE* f = std::fopen(out_path.c_str(), "w");
    if (f == nullptr) Die("cannot write " + out_path);
    std::fprintf(f,
                 "{\"lens\":\"%s\",\"gguf\":\"%s\",\"h\":\"%s\",\"device\":\"%s\","
                 "\"d_model\":%zu,\"vocab\":%zu,\"top_k\":%zu,\"tokens\":%zu,"
                 "\"split_activations\":%s,\"create_seconds\":%.3f,"
                 "\"run_seconds\":%.3f,\"layers\":",
                 JsonEscape(lens_path).c_str(), JsonEscape(gguf_path).c_str(),
                 JsonEscape(h_path).c_str(), JsonEscape(prop.gcnArchName).c_str(),
                 width, head.vocab, top_k, tokens,
                 options.split_activations ? "true" : "false", create_s, run_s);
    WriteList(f, layers);
    std::fputs(",\"positions\":", f);
    WriteList(f, positions);
    std::fputs(",\"rows\":[", f);
    for (std::size_t r = 0; r < rows.size(); ++r) {
      std::fprintf(f, "%s{\"layer\":%u,\"position\":%u,\"ids\":", r ? ",\n" : "\n",
                   rows[r].layer, rows[r].position);
      WriteList(f, rows[r].ids);
      std::fputs(",\"logits\":", f);
      WriteFloats(f, rows[r].logits);
      std::fputs(",\"logprobs\":", f);
      WriteFloats(f, rows[r].logprobs);
      std::fputc('}', f);
    }
    std::fputs("\n]}\n", f);
    if (std::fclose(f) != 0) Die("write failed for " + out_path);
    std::printf("wrote %zu rows to %s (create %.2f s, run %.2f s)\n", rows.size(),
                out_path.c_str(), create_s, run_s);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "jlens_readout_probe: %s\n", e.what());
    return 1;
  }
  return 0;
}

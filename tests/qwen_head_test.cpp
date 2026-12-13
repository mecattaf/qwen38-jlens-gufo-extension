// SPDX-License-Identifier: Apache-2.0
// LoadQwenHead and the binary16 conversion.
//
//   qwen38_jlens_qwen_head_test                 synthetic GGUFs (CPU, no model)
//   qwen38_jlens_qwen_head_test GGUF REFERENCE  a real Qwen3.8-27B GGUF against
//       tests/tools/qwen_head_reference.py's reading of the same file with
//       the Python `gguf` package (exit 77 when either path is missing)
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>
#include <vector>

#include "src/qwen38/head_gguf.hpp"
#include "tests/qwen_support.hpp"

namespace {

using namespace qwen38_test;
namespace jl = gufo::models::qwen38_jlens;

constexpr std::uint32_t kF32 = 0, kF16 = 1, kQ8_0 = 8, kI32 = 26, kBF16 = 30;
constexpr std::size_t kWidth = 64;
constexpr std::size_t kVocab = 6;

std::uint16_t ReferenceHalf(float value) {
  return std::bit_cast<std::uint16_t>(static_cast<_Float16>(value));
}

void CheckHalfConversion() {
  std::size_t mismatches = 0;
  std::uint32_t first = 0;
  for (std::uint64_t bits = 0; bits <= 0xFFFFFFFFULL; bits += 4099) {
    const float value = std::bit_cast<float>(static_cast<std::uint32_t>(bits));
    const std::uint16_t ours = jl::FloatToHalfBits(value);
    const std::uint16_t theirs = ReferenceHalf(value);
    const bool both_nan = std::isnan(value) && (ours & 0x7C00U) == 0x7C00U &&
                          (ours & 0x3FFU) != 0;
    if (ours != theirs && !both_nan) {
      if (mismatches++ == 0)
        first = static_cast<std::uint32_t>(bits);
    }
  }
  Expect(mismatches == 0, "binary16 rounding matches the compiler's _Float16 "
                          "over a sweep of binary32 (first mismatch 0x" +
                              [&] {
                                char b[16];
                                std::snprintf(b, sizeof b, "%08x", first);
                                return std::string(b);
                              }() +
                              ")");
  struct Case {
    float in;
    std::uint16_t out;
  };
  for (const Case c : {Case{0.0F, 0x0000}, Case{-0.0F, 0x8000},
                       Case{1.0F, 0x3C00}, Case{65504.0F, 0x7BFF},
                       Case{65519.99F, 0x7BFF}, Case{65520.0F, 0x7C00},
                       Case{std::ldexp(1.0F, -24), 0x0001},
                       Case{std::ldexp(1.0F, -25), 0x0000},
                       Case{std::ldexp(3.0F, -25), 0x0002},
                       Case{std::ldexp(1.0F, -14), 0x0400},
                       Case{std::ldexp(1023.5F, -24), 0x0400},
                       Case{1.0F + std::ldexp(1.0F, -11), 0x3C00},
                       Case{1.0F + std::ldexp(3.0F, -11), 0x3C02}}) {
    Expect(jl::FloatToHalfBits(c.in) == c.out,
           "binary16 of " + std::to_string(c.in));
  }
  Expect(jl::FloatToHalfBits(std::numeric_limits<float>::infinity()) == 0x7C00 &&
             jl::FloatToHalfBits(-std::numeric_limits<float>::infinity()) == 0xFC00,
         "infinities");
  const auto nan = jl::FloatToHalfBits(std::numeric_limits<float>::quiet_NaN());
  Expect((nan & 0x7C00U) == 0x7C00U && (nan & 0x3FFU) != 0, "NaN stays NaN");
}

// Values exact in binary32 with a known binary16 image.
float Value(std::size_t row, std::size_t col) {
  return static_cast<float>(static_cast<int>((row * 37 + col * 11) % 29) - 14) *
         0.0625F;
}

struct Encoded {
  std::uint32_t type;
  std::vector<std::uint8_t> bytes;
  std::vector<std::uint16_t> expected;  // vocab x width binary16 bits
};

Encoded Encode(std::uint32_t type) {
  Encoded e{type, {}, {}};
  for (std::size_t r = 0; r < kVocab; ++r) {
    if (type == kQ8_0) {
      // Per block of 32: scale 2^-4 (exact in binary16), q = 16 * value.
      for (std::size_t b = 0; b < kWidth / 32; ++b) {
        const std::uint16_t d = 0x2C00;  // 0.0625
        e.bytes.push_back(static_cast<std::uint8_t>(d & 0xFF));
        e.bytes.push_back(static_cast<std::uint8_t>(d >> 8));
        for (std::size_t i = 0; i < 32; ++i) {
          const float v = Value(r, b * 32 + i);
          e.bytes.push_back(static_cast<std::uint8_t>(
              static_cast<std::int8_t>(std::lround(v * 16.0F))));
          e.expected.push_back(jl::FloatToHalfBits(v));
        }
      }
      continue;
    }
    for (std::size_t c = 0; c < kWidth; ++c) {
      // A value with more precision than binary16, so rounding is exercised.
      const float v = Value(r, c) + static_cast<float>(c) * 1e-4F;
      if (type == kF32) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
        e.bytes.insert(e.bytes.end(), p, p + 4);
        e.expected.push_back(jl::FloatToHalfBits(v));
      } else if (type == kF16) {
        const std::uint16_t h = jl::FloatToHalfBits(v);
        e.bytes.push_back(static_cast<std::uint8_t>(h & 0xFF));
        e.bytes.push_back(static_cast<std::uint8_t>(h >> 8));
        e.expected.push_back(h);
      } else if (type == kBF16) {
        const std::uint16_t b = static_cast<std::uint16_t>(
            std::bit_cast<std::uint32_t>(v) >> 16);  // truncation is fine here
        e.bytes.push_back(static_cast<std::uint8_t>(b & 0xFF));
        e.bytes.push_back(static_cast<std::uint8_t>(b >> 8));
        e.expected.push_back(jl::FloatToHalfBits(
            std::bit_cast<float>(static_cast<std::uint32_t>(b) << 16)));
      } else {  // I32: not a weight format
        const std::int32_t i = static_cast<std::int32_t>(r + c);
        const auto* p = reinterpret_cast<const std::uint8_t*>(&i);
        e.bytes.insert(e.bytes.end(), p, p + 4);
      }
    }
  }
  return e;
}

std::vector<float> Norm() {
  std::vector<float> norm;
  for (std::size_t c = 0; c < kWidth; ++c)
    norm.push_back(0.5F + static_cast<float>(c) * 0.03125F);
  return norm;
}

GgufBuilder Base(std::uint32_t blocks) {
  GgufBuilder gguf;
  gguf.Str("general.architecture", "qwen35")
      .U32("qwen35.embedding_length", kWidth)
      .U32("qwen35.block_count", blocks);
  return gguf;
}

void CheckSynthetic() {
  for (const auto type : {kF32, kF16, kBF16, kQ8_0}) {
    const Encoded e = Encode(type);
    const auto bytes = Base(3)
                           .F32("qwen35.attention.layer_norm_rms_epsilon", 1e-5F)
                           .Tensor("output_norm.weight", {kWidth}, kF32, Bytes(Norm()))
                           .Tensor("output.weight", {kWidth, kVocab}, type, e.bytes)
                           .Build();
    auto head = jl::LoadQwenHead(*OpenGguf(bytes));
    const auto& s = head.Spec();
    const std::string name = "type " + std::to_string(type) + ": ";
    Expect(s.d_model == kWidth && s.vocab == kVocab && s.anchor_layer == 2,
           name + "shape and anchor");
    Expect(s.norm_weight == Norm() && s.norm_eps == 1e-5F && head.EpsFromFile(),
           name + "norm weight and epsilon from the file");
    Expect(s.output_scale == 1.0F && s.logit_softcap == 0.0F,
           name + "no output scale, no softcap");
    Expect(std::vector<std::uint16_t>(s.unembed_f16.begin(), s.unembed_f16.end()) ==
               e.expected,
           name + "unembedding dequantized to binary16");
    Expect(head.UnembedTensor() == "output.weight", name + "untied head");
    // Moving keeps the view valid.
    jl::QwenHead moved = std::move(head);
    Expect(moved.Spec().unembed_f16.size() == kVocab * kWidth &&
               moved.Spec().unembed_f16[kWidth] == e.expected[kWidth],
           name + "a moved head keeps its unembedding");
  }

  // Tied head, MTP layers, default epsilon.
  const Encoded tied = Encode(kF16);
  const auto tied_bytes = Base(4)
                              .U32("qwen35.nextn_predict_layers", 1)
                              .Tensor("output_norm.weight", {kWidth}, kF32, Bytes(Norm()))
                              .Tensor("token_embd.weight", {kWidth, kVocab}, kF16, tied.bytes)
                              .Build();
  const auto head = jl::LoadQwenHead(*OpenGguf(tied_bytes));
  Expect(head.UnembedTensor() == "token_embd.weight" &&
             head.Spec().anchor_layer == 2 && head.DecoderLayers() == 3 &&
             head.Spec().norm_eps == jl::kQwenDefaultRmsEps && !head.EpsFromFile(),
         "tied head, MTP layers excluded from the anchor, core's epsilon");

  const auto fails = [](const std::vector<std::uint8_t>& bytes,
                        const std::string& needle) {
    const auto message = Throws<std::runtime_error>(
        [&] { (void)jl::LoadQwenHead(*OpenGguf(bytes)); });
    return message && message->find(needle) != std::string::npos;
  };
  const Encoded f16 = Encode(kF16);
  Expect(fails(Base(3).Tensor("output.weight", {kWidth, kVocab}, kF16, f16.bytes).Build(),
               "output_norm.weight"),
         "a missing norm is named");
  Expect(fails(Base(3)
                   .Tensor("output_norm.weight", {kWidth}, kF32, Bytes(Norm()))
                   .Tensor("output.weight", {kWidth / 2, kVocab * 2}, kF16, f16.bytes)
                   .Build(),
               "shape"),
         "a wrong unembedding shape is refused");
  const Encoded i32 = Encode(kI32);
  Expect(fails(Base(3)
                   .Tensor("output_norm.weight", {kWidth}, kF32, Bytes(Norm()))
                   .Tensor("output.weight", {kWidth, kVocab}, kI32, i32.bytes)
                   .Build(),
               "I32"),
         "a storage type the dequantizers do not handle is named");
  Expect(fails(GgufBuilder().Str("general.architecture", "qwen35").Build(),
               "embedding_length"),
         "a file without a width is refused");
}

// The tool-facing global LoadQwenHead(path): same values, the view stays
// valid after the call.
void CheckToolEntry(const std::filesystem::path& scratch) {
  std::filesystem::create_directories(scratch);
  const Encoded e = Encode(kQ8_0);
  const auto bytes = Base(3)
                         .Tensor("output_norm.weight", {kWidth}, kF32, Bytes(Norm()))
                         .Tensor("output.weight", {kWidth, kVocab}, kQ8_0, e.bytes)
                         .Build();
  const auto path = (scratch / "qwen_head_tool.gguf").string();
  std::ofstream(path, std::ios::binary)
      .write(reinterpret_cast<const char*>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
  const jlens::HeadSpec head = ::LoadQwenHead(path);
  Expect(head.d_model == kWidth && head.vocab == kVocab &&
             head.anchor_layer == 2 && head.norm_weight == Norm() &&
             std::vector<std::uint16_t>(head.unembed_f16.begin(),
                                        head.unembed_f16.end()) == e.expected,
         "the tool entry returns the same head and keeps its buffer");
}

// ------------------------------------------------------------- real file ----

double HalfUlp(double v) {
  const double a = std::fabs(v);
  if (a < std::ldexp(1.0, -14))
    return std::ldexp(1.0, -24);
  return std::ldexp(1.0, static_cast<int>(std::floor(std::log2(a))) - 10);
}

int CheckRealFile(const std::string& gguf, const std::string& reference) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(gguf, ec) ||
      !std::filesystem::is_regular_file(reference, ec)) {
    std::printf("skipped: %s or %s not found\n", gguf.c_str(), reference.c_str());
    return 77;
  }
  std::ifstream in(reference);
  std::stringstream text;
  text << in.rdbuf();
  const auto ref = gufo::json::parse(text.str());
  const auto start = std::chrono::steady_clock::now();
  const auto head = jl::LoadQwenHead(gguf);
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  const auto& s = head.Spec();
  std::printf("loaded %s: d_model %zu vocab %zu anchor %u eps %g (%s) norm %s "
              "unembed %s %s in %.1f s\n",
              std::filesystem::path(gguf).filename().c_str(), s.d_model, s.vocab,
              s.anchor_layer, static_cast<double>(s.norm_eps),
              head.EpsFromFile() ? "file" : "core default",
              std::string(head.NormType()).c_str(), head.UnembedTensor().c_str(),
              std::string(head.UnembedType()).c_str(), seconds);
  Expect(s.d_model == 5120 && s.vocab == 248320, "Qwen3.8-27B head shape "
                                                 "5120 x 248320");
  Expect(s.d_model == ref.member_size("width") && s.vocab == ref.member_size("vocab"),
         "shape agrees with the gguf reading");
  Expect(s.anchor_layer + 1 == ref.member_size("decoder_layers") &&
             s.anchor_layer == 63,
         "anchor is decoder layer 63");
  Expect(std::string(head.UnembedType()) == ref.member_str("unembed_type") &&
             head.UnembedTensor() == ref.member_str("unembed_tensor"),
         "the same tensor and storage type");
  const double ref_eps = ref.member_double("eps", 1e-6);
  Expect(std::fabs(s.norm_eps - ref_eps) <= 1e-12 + 1e-6 * ref_eps,
         "epsilon agrees");

  const auto& norm = ref.find("norm_weight")->items();
  std::size_t norm_exact = 0;
  double norm_max = 0;
  bool norm_ok = norm.size() == s.norm_weight.size();
  for (std::size_t i = 0; norm_ok && i < norm.size(); ++i) {
    const double diff = std::fabs(s.norm_weight[i] - norm[i].as_double());
    norm_max = std::max(norm_max, diff);
    norm_exact += diff == 0;
    norm_ok = diff <= HalfUlp(norm[i].as_double());
  }
  Expect(norm_ok, "output_norm.weight equals the gguf reading");
  double mean = 0;
  for (const auto v : s.norm_weight)
    mean += v;
  mean /= static_cast<double>(s.norm_weight.size());

  const auto& rows = ref.find("unembed_rows")->items();
  std::size_t exact = 0, total = 0;
  double worst_ulps = 0;
  bool rows_ok = !rows.empty();
  for (std::size_t r = 0; rows_ok && r < rows.size(); ++r) {
    const auto& values = rows[r].items();
    rows_ok = values.size() == s.d_model;
    for (std::size_t c = 0; rows_ok && c < values.size(); ++c) {
      const double want = values[c].as_double();
      const double got = HalfToFloat(s.unembed_f16[r * s.d_model + c]);
      const double ulps = std::fabs(got - want) / HalfUlp(want);
      worst_ulps = std::max(worst_ulps, ulps);
      exact += jl::FloatToHalfBits(static_cast<float>(want)) ==
               s.unembed_f16[r * s.d_model + c];
      ++total;
      rows_ok = ulps <= 1.0;
    }
  }
  Expect(rows_ok, "the first unembedding rows equal the gguf reading within "
                  "binary16 rounding");
  std::printf("norm: %zu/%zu exact, max |diff| %g, mean %.4f; unembedding rows "
              "%zu: %zu/%zu binary16-exact, worst %.3f binary16 ulp\n",
              norm_exact, norm.size(), norm_max, mean, rows.size(), exact, total,
              worst_ulps);
  return Finish("qwen38_jlens.qwen_head_q4");
}

}  // namespace

int main(int argc, char** argv) {
  if (argc == 3) {
    try {
      return CheckRealFile(argv[1], argv[2]);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "FAILED: %s\n", e.what());
      return 1;
    }
  }
  try {
    CheckHalfConversion();
    CheckSynthetic();
    CheckToolEntry(argc == 2 ? std::filesystem::path(argv[1])
                             : std::filesystem::current_path() / "qwen_head_test");
  } catch (const std::exception& e) {
    Expect(false, std::string("unexpected exception: ") + e.what());
  }
  return Finish("qwen38_jlens.qwen_head");
}

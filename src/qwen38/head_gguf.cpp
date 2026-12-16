// SPDX-License-Identifier: Apache-2.0
#include "src/qwen38/head_gguf.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <exception>
#include <list>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

#include "src/qwen38/source_host.hpp"

namespace gufo::models::qwen38_jlens {

namespace {

using gufo::core::GgmlType;
using gufo::core::GgufTensorInfo;

[[noreturn]] void Fail(const std::string& tensor, const std::string& why) {
  throw std::runtime_error("Qwen head: " + tensor + ": " + why);
}

// Never null. A pointer, not a reference: GCC's -Wdangling-reference takes a
// reference result for one bound to the `name` temporary.
const GgufTensorInfo* Require(const gufo::core::GgufReader& reader,
                              const std::string& name) {
  const GgufTensorInfo* info = reader.FindTensor(name);
  if (info == nullptr)
    Fail(name, "missing from the GGUF");
  if (info->data == nullptr || !info->sized)
    Fail(name, "has no readable data");
  return info;
}

// Bytes of one row of `elements` values in `type`, or zero.
std::size_t RowBytes(GgmlType type, std::size_t elements) {
  return gufo::core::EncodedSizeBytes(type, elements);
}

std::string Dims(const GgufTensorInfo& info) {
  std::string out = "[";
  for (std::size_t i = 0; i < info.dimensions.size(); ++i)
    out += (i ? ", " : "") + std::to_string(info.dimensions[i]);
  return out + "]";
}

}  // namespace

std::uint16_t FloatToHalfBits(float value) noexcept {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  const auto sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000U);
  const std::uint32_t magnitude = bits & 0x7FFFFFFFU;
  if (magnitude >= 0x7F800000U)  // infinity or NaN
    return static_cast<std::uint16_t>(
        sign | (magnitude > 0x7F800000U ? 0x7E00U : 0x7C00U));
  if (magnitude >= 0x477FF000U)  // 65520 and above round to infinity
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  if (magnitude < 0x38800000U) {  // below 2^-14: subnormal or zero
    // |value| * 2^24 is exact here (< 2^10); round half to even. 1024 is the
    // smallest normal's encoding, which is the correct carry.
    const float scaled = std::bit_cast<float>(magnitude) * 16777216.0F;
    auto integer = static_cast<std::uint32_t>(scaled);
    const float rest = scaled - static_cast<float>(integer);
    if (rest > 0.5F || (rest == 0.5F && (integer & 1U) != 0))
      ++integer;
    return static_cast<std::uint16_t>(sign | integer);
  }
  const std::uint32_t exponent = (magnitude >> 23) - 127U + 15U;
  const std::uint32_t mantissa = magnitude & 0x7FFFFFU;
  std::uint32_t half = (exponent << 10) | (mantissa >> 13);
  const std::uint32_t rest = mantissa & 0x1FFFU;
  if (rest > 0x1000U || (rest == 0x1000U && (half & 1U) != 0))
    ++half;  // a carry into the exponent is the correct rounding
  return static_cast<std::uint16_t>(sign | half);
}

QwenHead LoadQwenHead(const std::string& gguf_path) {
  std::string error;
  const auto reader = gufo::core::GgufReader::OpenFile(gguf_path, &error);
  if (!reader)
    throw std::runtime_error("cannot open " + gguf_path + ": " + error);
  return LoadQwenHead(*reader);
}

QwenHead LoadQwenHead(const gufo::core::GgufReader& reader) {
  const std::string arch(
      reader.GetMetadataString("general.architecture").value_or("qwen"));
  const auto width_key = reader.GetMetadataUint32(arch + ".embedding_length");
  if (!width_key || *width_key == 0)
    Fail(arch + ".embedding_length", "missing from the GGUF");
  const std::size_t width = *width_key;
  const std::size_t layers = QwenDecoderLayerCount(reader);
  if (layers == 0)
    Fail(arch + ".block_count", "missing from the GGUF");

  QwenHead head;
  head.decoder_layers_ = layers;

  // Final RMSNorm.
  const GgufTensorInfo& norm = *Require(reader, "output_norm.weight");
  if (norm.ElementCount() != width)
    Fail("output_norm.weight", "shape " + Dims(norm) + ", expected [" +
                                   std::to_string(width) + "]");
  if (RowBytes(norm.type, width) == 0 || RowBytes(norm.type, width) > norm.size_bytes)
    Fail("output_norm.weight",
         "storage " + std::string(gufo::core::ToString(norm.type)) + " is not readable");
  head.spec_.norm_weight.resize(width);
  if (!gufo::quant::DequantizeRow(norm.type, norm.data,
                                  head.spec_.norm_weight.data(), width))
    Fail("output_norm.weight", "storage " + std::string(gufo::core::ToString(norm.type)) +
                                   " is not supported by the dequantizers");
  head.norm_type_ = gufo::core::ToString(norm.type);
  const auto eps = reader.GetMetadataFloat32(arch + ".attention.layer_norm_rms_epsilon");
  head.eps_from_file_ = eps.has_value() && *eps > 0.0F;
  head.spec_.norm_eps = head.eps_from_file_ ? *eps : kQwenDefaultRmsEps;

  // Unembedding: GGUF dimensions are [width, vocab] (row length first).
  head.unembed_tensor_ = reader.HasTensor("output.weight") ? "output.weight"
                                                           : "token_embd.weight";
  const GgufTensorInfo& unembed = *Require(reader, head.unembed_tensor_);
  if (unembed.dimensions.size() != 2 || unembed.dimensions[0] != width ||
      unembed.dimensions[1] == 0)
    Fail(head.unembed_tensor_, "shape " + Dims(unembed) + ", expected [" +
                                   std::to_string(width) + ", vocab]");
  const std::size_t vocab = unembed.dimensions[1];
  const std::size_t row_bytes = RowBytes(unembed.type, width);
  if (row_bytes == 0)
    Fail(head.unembed_tensor_, "storage " + std::string(gufo::core::ToString(unembed.type)) +
                                   " has no row size for width " +
                                   std::to_string(width));
  if (vocab > head.unembed_.max_size() / width)
    Fail(head.unembed_tensor_, "decoded matrix exceeds the vector size limit");
  if (vocab > unembed.size_bytes / row_bytes)
    Fail(head.unembed_tensor_, "holds " + std::to_string(unembed.size_bytes) +
                                   " bytes, expected " + std::to_string(vocab) +
                                   " rows of " + std::to_string(row_bytes) + " bytes");
  head.unembed_type_ = gufo::core::ToString(unembed.type);
  const auto* source = static_cast<const std::uint8_t*>(unembed.data);
  {
    std::vector<float> row(width);
    if (!gufo::quant::DequantizeRow(unembed.type, source, row.data(), width))
      Fail(head.unembed_tensor_, "storage " +
                                     std::string(gufo::core::ToString(unembed.type)) +
                                     " is not supported by the dequantizers");
  }
  head.unembed_.resize(vocab * width);

  // Rows are independent: dequantize them on a few threads.
  const std::size_t hardware = std::max(1U, std::thread::hardware_concurrency());
  const std::size_t workers = std::min<std::size_t>({hardware, 16, vocab});
  std::atomic<bool> failed{false};
  std::exception_ptr failure;
  std::mutex failure_mutex;
  const auto work = [&](std::size_t begin, std::size_t end) {
    try {
      std::vector<float> row(width);
      for (std::size_t r = begin; r < end && !failed.load(); ++r) {
        if (!gufo::quant::DequantizeRow(unembed.type, source + r * row_bytes,
                                        row.data(), width))
          Fail(head.unembed_tensor_, "row " + std::to_string(r) +
                                         " could not be dequantized");
        std::uint16_t* out = head.unembed_.data() + r * width;
        for (std::size_t c = 0; c < width; ++c)
          out[c] = FloatToHalfBits(row[c]);
      }
    } catch (...) {
      const std::lock_guard lock(failure_mutex);
      if (!failure)
        failure = std::current_exception();
      failed.store(true);
    }
  };
  {
    std::vector<std::jthread> threads;
    const std::size_t per = (vocab + workers - 1) / workers;
    for (std::size_t w = 0; w < workers; ++w) {
      const std::size_t begin = w * per;
      const std::size_t end = std::min(vocab, begin + per);
      if (begin < end)
        threads.emplace_back(work, begin, end);
    }
  }
  if (failure)
    std::rethrow_exception(failure);

  head.spec_.d_model = width;
  head.spec_.vocab = vocab;
  head.spec_.output_scale = 1.0F;
  head.spec_.logit_softcap = 0.0F;
  head.spec_.unembed_f16 =
      std::span<const std::uint16_t>(head.unembed_.data(), head.unembed_.size());
  head.spec_.anchor_layer = static_cast<std::uint32_t>(layers - 1);
  return head;
}

}  // namespace gufo::models::qwen38_jlens

jlens::HeadSpec LoadQwenHead(const std::string& gguf_path) {
  static std::mutex mutex;
  static std::list<gufo::models::qwen38_jlens::QwenHead> kept;
  auto head = gufo::models::qwen38_jlens::LoadQwenHead(gguf_path);
  const std::lock_guard lock(mutex);
  kept.push_back(std::move(head));
  return kept.back().Spec();
}

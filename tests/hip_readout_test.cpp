// SPDX-License-Identifier: Apache-2.0
// Device readout against an independent double-precision scalar readout, on a
// synthetic lens (d_model 64, vocab 1000, layers 0..2, anchor layer 3).
// Written for the hardware round (plan step 2): not run in the code round.
// Exit 0 pass, 1 fail, 77 skip (no HIP device).
//
// The scalar reference here is local so the test builds without the jlens
// core branch; at integrate time, define JLENS_HIP_TEST_WITH_CORE and add the
// `CreateReference` comparison where marked.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "src/jlens/readout_hip.hpp"

namespace {

constexpr std::size_t kD = 64;
constexpr std::size_t kVocab = 1000;
constexpr std::uint32_t kAnchor = 3;
constexpr double kLogitTolerance = 1e-3;

std::uint16_t ToHalfBits(float v) {
  const _Float16 h = static_cast<_Float16>(v);
  std::uint16_t bits;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}
double FromHalfBits(std::uint16_t bits) {
  _Float16 h;
  std::memcpy(&h, &bits, sizeof(h));
  return static_cast<double>(static_cast<float>(h));
}

struct Fixture {
  std::vector<std::vector<std::uint16_t>> j;  // layers 0..2
  std::vector<std::uint16_t> unembed;
  std::vector<float> norm;
  jlens::Activations act;
};

Fixture MakeFixture() {
  std::mt19937 rng(20261213);
  std::normal_distribution<float> n01(0.0F, 1.0F);
  Fixture f;
  for (int l = 0; l < 3; ++l) {
    std::vector<std::uint16_t> j(kD * kD);
    for (auto& v : j) {
      v = ToHalfBits(n01(rng) / std::sqrt(static_cast<float>(kD)));
    }
    f.j.push_back(std::move(j));
  }
  f.unembed.resize(kVocab * kD);
  for (auto& v : f.unembed) {
    v = ToHalfBits(n01(rng) / std::sqrt(static_cast<float>(kD)) * 2.0F);
  }
  f.norm.resize(kD);
  for (auto& v : f.norm) {
    v = 0.5F + std::abs(n01(rng));
  }
  f.act.rows = 40;  // tokens
  f.act.width = kD;
  f.act.layers = {0, 1, 2, kAnchor};
  f.act.values.resize(f.act.rows * f.act.layers.size() * kD);
  for (auto& v : f.act.values) {
    v = n01(rng) * 3.0F;
  }
  return f;
}

jlens::HeadSpec MakeHead(const Fixture& f, float scale, float cap) {
  jlens::HeadSpec head;
  head.d_model = kD;
  head.vocab = kVocab;
  head.norm_weight = f.norm;
  head.norm_eps = 1e-6F;
  head.output_scale = scale;
  head.logit_softcap = cap;
  head.unembed_f16 = std::span<const std::uint16_t>(f.unembed);
  head.anchor_layer = kAnchor;
  return head;
}

struct RefRow {
  std::vector<std::uint32_t> ids;  // top-k
  std::vector<double> logits, logprobs;
  std::vector<double> all;  // every logit
};

RefRow Reference(const Fixture& f, const jlens::HeadSpec& head, std::uint32_t layer,
                 std::uint32_t position, std::size_t k) {
  const std::size_t layer_index =
      std::find(f.act.layers.begin(), f.act.layers.end(), layer) -
      f.act.layers.begin();
  const float* h = f.act.values.data() +
                   (position * f.act.layers.size() + layer_index) * kD;
  std::vector<double> y(kD);
  for (std::size_t i = 0; i < kD; ++i) {
    double acc = 0.0;
    if (layer == head.anchor_layer) {
      acc = h[i];
    } else {
      for (std::size_t c = 0; c < kD; ++c) {
        acc += FromHalfBits(f.j[layer][i * kD + c]) * static_cast<double>(h[c]);
      }
    }
    y[i] = acc;
  }
  double ss = 0.0;
  for (double v : y) ss += v * v;
  const double inv = 1.0 / std::sqrt(ss / kD + head.norm_eps);
  for (std::size_t i = 0; i < kD; ++i) {
    y[i] = y[i] * inv * f.norm[i] * head.output_scale;
  }
  RefRow row;
  row.all.resize(kVocab);
  for (std::size_t v = 0; v < kVocab; ++v) {
    double z = 0.0;
    for (std::size_t c = 0; c < kD; ++c) {
      z += FromHalfBits(f.unembed[v * kD + c]) * y[c];
    }
    if (head.logit_softcap > 0.0F) {
      z = head.logit_softcap * std::tanh(z / head.logit_softcap);
    }
    row.all[v] = z;
  }
  double top = *std::max_element(row.all.begin(), row.all.end());
  double sum = 0.0;
  for (double z : row.all) sum += std::exp(z - top);
  const double lse = top + std::log(sum);
  std::vector<std::uint32_t> order(kVocab);
  for (std::size_t i = 0; i < kVocab; ++i) order[i] = static_cast<std::uint32_t>(i);
  std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
    return row.all[a] > row.all[b] || (row.all[a] == row.all[b] && a < b);
  });
  for (std::size_t i = 0; i < k; ++i) {
    row.ids.push_back(order[i]);
    row.logits.push_back(row.all[order[i]]);
    row.logprobs.push_back(row.all[order[i]] - lse);
  }
  return row;
}

int failures = 0;
void Fail(const std::string& msg) {
  std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
  ++failures;
}

void RunCase(const char* name, const Fixture& f, float scale, float cap,
             const jlens::HipOptions& options) {
  const jlens::HeadSpec head = MakeHead(f, scale, cap);
  auto readout = jlens::CreateHip(
      kD, {0, 1, 2},
      [&f](std::uint32_t layer) {
        return std::span<const std::uint16_t>(f.j.at(layer));
      },
      head, options);
  const std::vector<std::uint32_t> positions = {0, 5, 17, 39};
  constexpr std::size_t kTopK = 5;
  const auto rows = readout->Run(f.act, positions, kTopK);
  if (rows.size() != f.act.layers.size() * positions.size()) {
    Fail(std::string(name) + ": wrong row count " + std::to_string(rows.size()));
    return;
  }
  double worst_logit = 0.0;
  double worst_logprob = 0.0;
  std::size_t index = 0;
  for (const std::uint32_t layer : f.act.layers) {
    for (const std::uint32_t pos : positions) {
      const auto& row = rows[index++];
      if (row.layer != layer || row.position != pos || row.ids.size() != kTopK ||
          row.logits.size() != kTopK || row.logprobs.size() != kTopK) {
        Fail(std::string(name) + ": row shape or label wrong at layer " +
             std::to_string(layer) + " position " + std::to_string(pos));
        continue;
      }
      const RefRow ref = Reference(f, head, layer, pos, kTopK);
      if (row.ids != ref.ids) {
        Fail(std::string(name) + ": top-5 ids differ at layer " +
             std::to_string(layer) + " position " + std::to_string(pos));
      }
      for (std::size_t i = 0; i < kTopK; ++i) {
        // Compare by id: the device logit of the id it chose against the
        // reference logit of the same id, so a swapped pair is reported once.
        const double want = ref.all[row.ids[i]];
        worst_logit = std::max(worst_logit, std::abs(row.logits[i] - want));
        worst_logprob = std::max(
            worst_logprob, std::abs(row.logprobs[i] - ref.logprobs[i]));
      }
    }
  }
  std::printf("%s: max |logit - ref| = %.3e, max |logprob - ref| = %.3e\n", name,
              worst_logit, worst_logprob);
  if (!(worst_logit <= kLogitTolerance)) {
    Fail(std::string(name) + ": logit error above " +
         std::to_string(kLogitTolerance));
  }
  if (!(worst_logprob <= kLogitTolerance)) {
    Fail(std::string(name) + ": logprob error above " +
         std::to_string(kLogitTolerance));
  }
  // JLENS_HIP_TEST_WITH_CORE: compare `rows` with CreateReference(...) on the
  // same lens once jlens-core and a .pt fixture writer are integrated.
}

void ExpectThrow(const char* what, const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::runtime_error&) {
    return;
  }
  Fail(std::string("no error for ") + what);
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("SKIP: no HIP device\n");
    return 77;
  }
  const Fixture f = MakeFixture();
  jlens::HipOptions plain;
  RunCase("plain", f, 1.0F, 0.0F, plain);
  RunCase("output_scale", f, 0.37F, 0.0F, plain);
  RunCase("softcap", f, 1.0F, 4.0F, plain);
  RunCase("scale+softcap", f, 2.5F, 6.0F, plain);
  // Chunking and LRU: 7 rows per chunk (rows of one layer straddle chunks),
  // one resident J layer (every layer segment re-uploads).
  jlens::HipOptions small;
  small.chunk_rows = 7;
  small.max_resident_layers = 1;
  small.top_k_threads = 3;
  RunCase("chunk7_lru1", f, 1.0F, 4.0F, small);

  // Errors are exceptions, not fallbacks.
  const jlens::HeadSpec head = MakeHead(f, 1.0F, 0.0F);
  auto readout = jlens::CreateHip(
      kD, {0, 1, 2},
      [&f](std::uint32_t layer) {
        return std::span<const std::uint16_t>(f.j.at(layer));
      },
      head, plain);
  const std::vector<std::uint32_t> bad_position = {40};
  ExpectThrow("position past rows",
              [&] { (void)readout->Run(f.act, bad_position, 5); });
  const std::vector<std::uint32_t> ok_position = {0};
  ExpectThrow("top_k 0", [&] { (void)readout->Run(f.act, ok_position, 0); });
  jlens::Activations unknown_layer = f.act;
  unknown_layer.layers = {7, 1, 2, kAnchor};
  ExpectThrow("layer without a matrix",
              [&] { (void)readout->Run(unknown_layer, ok_position, 5); });
  jlens::Activations huge = f.act;
  huge.values[0] = 1.0e30F;
  ExpectThrow("activation beyond binary16",
              [&] { (void)readout->Run(huge, ok_position, 5); });

  if (failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", failures);
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}

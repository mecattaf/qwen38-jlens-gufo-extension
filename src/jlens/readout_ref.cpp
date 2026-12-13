// SPDX-License-Identifier: Apache-2.0
#include "src/jlens/readout_ref.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

#include "src/jlens/half.hpp"

namespace jlens {
namespace {

class ReferenceReadout final : public Readout {
public:
  ReferenceReadout(const LensFile& lens, const HeadSpec& head) : lens_(lens), head_(head) {
    if (head.d_model == 0 || head.vocab == 0) throw std::invalid_argument("readout: empty head");
    if (head.d_model != lens.d_model)
      throw std::invalid_argument("readout: head d_model " + std::to_string(head.d_model) +
                                  " differs from the lens d_model " + std::to_string(lens.d_model));
    if (head.norm_weight.size() != head.d_model)
      throw std::invalid_argument("readout: norm_weight has the wrong length");
    if (head.unembed_f16.size() != head.vocab * head.d_model)
      throw std::invalid_argument("readout: unembed_f16 must hold vocab * d_model values");
    if (!(head.norm_eps >= 0.0F)) throw std::invalid_argument("readout: norm_eps is negative");
    if (head.logit_softcap < 0.0F) throw std::invalid_argument("readout: logit_softcap is negative");
  }

  std::vector<ReadoutRow> Run(const Activations& act, std::span<const std::uint32_t> positions,
                              std::size_t top_k) override {
    const std::size_t d = head_.d_model;
    if (act.width != d) throw std::invalid_argument("readout: activation width differs from d_model");
    const std::size_t per_token = act.layers.size() * d;
    if (act.values.size() != act.rows * per_token)
      throw std::invalid_argument("readout: activation buffer does not match rows x layers x width");
    if (top_k == 0) throw std::invalid_argument("readout: top_k must be at least 1");
    top_k = std::min(top_k, head_.vocab);
    for (std::uint32_t p : positions)
      if (p >= act.rows) throw std::out_of_range("readout: position " + std::to_string(p) + " beyond " +
                                                 std::to_string(act.rows) + " rows");
    std::vector<ReadoutRow> out;
    std::vector<double> y(d);
    std::vector<float> z(head_.vocab);
    for (std::size_t li = 0; li < act.layers.size(); ++li) {
      const std::uint32_t layer = act.layers[li];
      const bool anchor = layer == head_.anchor_layer;
      std::span<const std::uint16_t> J;
      if (!anchor) J = lens_.J(layer);
      for (std::uint32_t pos : positions) {
        const float* h = act.values.data() + pos * per_token + li * d;
        if (anchor) {
          for (std::size_t i = 0; i < d; ++i) y[i] = h[i];
        } else {
          for (std::size_t i = 0; i < d; ++i) {
            double s = 0.0;
            const std::uint16_t* row = J.data() + i * d;
            for (std::size_t j = 0; j < d; ++j) s += static_cast<double>(HalfToFloat(row[j])) * h[j];
            y[i] = static_cast<float>(s);
          }
        }
        double ms = 0.0;
        for (std::size_t i = 0; i < d; ++i) ms += y[i] * y[i];
        ms /= static_cast<double>(d);
        const double inv = 1.0 / std::sqrt(ms + static_cast<double>(head_.norm_eps));
        for (std::size_t i = 0; i < d; ++i)
          y[i] = static_cast<float>(y[i] * inv * head_.norm_weight[i]) * head_.output_scale;
        for (std::size_t v = 0; v < head_.vocab; ++v) {
          const std::uint16_t* w = head_.unembed_f16.data() + v * d;
          double s = 0.0;
          for (std::size_t i = 0; i < d; ++i) s += static_cast<double>(HalfToFloat(w[i])) * y[i];
          float zv = static_cast<float>(s);
          if (head_.logit_softcap > 0.0F)
            zv = head_.logit_softcap * std::tanh(zv / head_.logit_softcap);
          z[v] = zv;
        }
        double mx = z[0];
        for (float v : z) mx = std::max<double>(mx, v);
        double sum = 0.0;
        for (float v : z) sum += std::exp(static_cast<double>(v) - mx);
        const double lse = mx + std::log(sum);

        std::vector<std::uint32_t> order(head_.vocab);
        std::iota(order.begin(), order.end(), 0U);
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(top_k), order.end(),
                          [&](std::uint32_t a, std::uint32_t b) {
                            return z[a] > z[b] || (z[a] == z[b] && a < b);
                          });
        ReadoutRow row;
        row.layer = layer;
        row.position = pos;
        for (std::size_t k = 0; k < top_k; ++k) {
          row.ids.push_back(order[k]);
          row.logits.push_back(z[order[k]]);
          row.logprobs.push_back(static_cast<float>(static_cast<double>(z[order[k]]) - lse));
        }
        out.push_back(std::move(row));
      }
    }
    return out;
  }

private:
  const LensFile& lens_;
  const HeadSpec& head_;
};

}  // namespace

std::unique_ptr<Readout> CreateReference(const LensFile& lens, const HeadSpec& head) {
  return std::make_unique<ReferenceReadout>(lens, head);
}

}  // namespace jlens

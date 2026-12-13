// SPDX-License-Identifier: Apache-2.0
#include <cmath>
#include <string>

#include "src/jlens/api.hpp"
#include "src/jlens/readout_ref.hpp"
#include "tests/support/check.hpp"

using namespace jlens;
using jlens_test::Expect;
using jlens_test::Throws;

int main() {
  const auto c = jlens_test::ReadJson(jlens_test::Fixtures() / "synth_case.json");
  const std::size_t d = c.member_size("d_model");
  const std::size_t vocab = c.member_size("vocab");
  const std::uint32_t anchor = static_cast<std::uint32_t>(c.member_size("anchor_layer"));

  for (const char* file : {"lens_synth.pt", "lens_synth_zip64.pt"}) {
    LensFile lens = LensFile::Open((jlens_test::Fixtures() / file).string());
    std::vector<std::uint16_t> unembed;
    for (const auto& v : c.find("unembed_f16_bits")->items()) unembed.push_back(static_cast<std::uint16_t>(v.as_size()));
    HeadSpec head;
    head.d_model = d;
    head.vocab = vocab;
    for (const auto& v : c.find("norm_weight")->items()) head.norm_weight.push_back(static_cast<float>(v.as_double()));
    head.norm_eps = static_cast<float>(c.member_double("norm_eps"));
    head.unembed_f16 = unembed;
    head.anchor_layer = anchor;

    for (const auto& cs : c.find("cases")->items()) {
      const std::string name = std::string(file) + "/" + cs.member_str("name");
      head.output_scale = static_cast<float>(cs.member_double("output_scale"));
      head.logit_softcap = static_cast<float>(cs.member_double("logit_softcap"));
      Activations act;
      act.width = d;
      for (const auto& l : cs.find("layers")->items()) act.layers.push_back(static_cast<std::uint32_t>(l.as_size()));
      const auto& h = cs.find("h")->items();
      act.rows = h.size();
      for (const auto& tok : h)
        for (const auto& layer : tok.items())
          for (const auto& v : layer.items()) act.values.push_back(static_cast<float>(v.as_double()));
      std::vector<std::uint32_t> positions;
      for (const auto& p : cs.find("positions")->items()) positions.push_back(static_cast<std::uint32_t>(p.as_size()));

      auto ref = CreateReference(lens, head);
      const auto rows = ref->Run(act, positions, vocab);
      const auto& want = cs.find("rows")->items();
      Expect(rows.size() == want.size() && rows.size() == act.layers.size() * positions.size(),
             name + ": row count is layers x positions");
      double worst = 0;
      bool ids_ok = true, order_ok = true;
      for (std::size_t r = 0; r < rows.size() && r < want.size(); ++r) {
        order_ok = order_ok && rows[r].layer == want[r].member_size("layer") &&
                   rows[r].position == want[r].member_size("position");
        const auto& ids = want[r].find("ids")->items();
        const auto& lg = want[r].find("logits")->items();
        const auto& lp = want[r].find("logprobs")->items();
        ids_ok = ids_ok && rows[r].ids.size() == vocab;
        for (std::size_t k = 0; ids_ok && k < vocab; ++k) {
          ids_ok = ids_ok && rows[r].ids[k] == ids[k].as_size();
          worst = std::max(worst, std::fabs(rows[r].logits[k] - lg[k].as_double()));
          worst = std::max(worst, std::fabs(rows[r].logprobs[k] - lp[k].as_double()));
        }
      }
      Expect(order_ok, name + ": rows are layer-major in the given order");
      Expect(ids_ok, name + ": token ids match numpy");
      Expect(worst < 1e-5, name + ": logits and logprobs within 1e-5 of numpy (worst " +
                               std::to_string(worst) + ")");

      const auto top3 = ref->Run(act, positions, 3);
      Expect(top3.size() == rows.size() && top3[0].ids.size() == 3 && top3[0].ids[2] == rows[0].ids[2] &&
                 top3[0].logits[1] == rows[0].logits[1],
             name + ": top_k 3 is a prefix of the full ranking");
      Expect(ref->Run(act, positions, 1000)[0].ids.size() == vocab, name + ": top_k above vocab is clamped");
      double psum = 0;
      for (float lpv : rows[0].logprobs) psum += std::exp(lpv);
      Expect(std::fabs(psum - 1.0) < 1e-5, name + ": probabilities sum to 1");
    }

    // Anchor layer uses J = identity: reading layer 3 does not need a matrix.
    {
      head.output_scale = 1.0F;
      head.logit_softcap = 0.0F;
      Activations act;
      act.rows = 1;
      act.width = d;
      act.layers = {anchor};
      act.values.assign(d, 0.5F);
      for (std::size_t i = 0; i < d; ++i) act.values[i] = 0.25F * static_cast<float>(i) - 1.5F;
      auto ref = CreateReference(lens, head);
      const std::uint32_t pos[] = {0};
      Expect(ref->Run(act, pos, 5).size() == 1, std::string(file) + ": anchor row needs no J");
      act.layers = {9};
      Expect(Throws<std::out_of_range>([&] { ref->Run(act, pos, 5); }, "layer 9 has no matrix"),
             std::string(file) + ": a layer without J is refused");
      act.layers = {anchor};
      const std::uint32_t far[] = {4};
      Expect(Throws<std::out_of_range>([&] { ref->Run(act, far, 5); }, "position 4"),
             std::string(file) + ": a position beyond the rows is refused");
      Expect(Throws<std::invalid_argument>([&] { ref->Run(act, pos, 0); }, "top_k"), std::string(file) + ": top_k 0 refused");
      act.width = d + 1;
      Expect(Throws<std::invalid_argument>([&] { ref->Run(act, pos, 5); }, "width"), std::string(file) + ": wrong width refused");
      HeadSpec bad = head;
      bad.d_model = d + 1;
      Expect(Throws<std::invalid_argument>([&] { CreateReference(lens, bad); }, "d_model"),
             std::string(file) + ": head d_model mismatch refused");
      bad = head;
      bad.norm_weight.pop_back();
      Expect(Throws<std::invalid_argument>([&] { CreateReference(lens, bad); }, "norm_weight"),
             std::string(file) + ": short norm_weight refused");
    }
  }
  return jlens_test::Finish("readout_ref_test");
}

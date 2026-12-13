// SPDX-License-Identifier: Apache-2.0
#include <string>

#include "src/jlens/api.hpp"
#include "src/jlens/lens.hpp"
#include "tests/support/check.hpp"

using namespace jlens;
using jlens_test::Expect;
using jlens_test::Throws;

namespace {

void Check(const std::string& file, const gufo::json::Value& c) {
  LensFile lens = LensFile::Open((jlens_test::Fixtures() / file).string());
  Expect(lens.d_model == 16, file + ": d_model 16");
  Expect(lens.n_prompts == 7, file + ": n_prompts 7");
  Expect((lens.source_layers == std::vector<std::uint32_t>{0, 1, 2}), file + ": source layers 0,1,2");
  const gufo::json::Value* bits = c.find("J_f16_bits");
  bool same = true;
  for (std::uint32_t l : lens.source_layers) {
    const auto j = lens.J(l);
    const auto& want = bits->find(std::to_string(l))->items();
    same = same && j.size() == 256 && want.size() == 256;
    for (std::size_t i = 0; same && i < 256; ++i) same = j[i] == static_cast<std::uint16_t>(want[i].as_size());
  }
  Expect(same, file + ": J(layer) matches the generator's fp16 bits");
  Expect(Throws<std::out_of_range>([&] { lens.J(3); }, "layer 3 has no matrix"), file + ": J(3) refused");
  LensFile copy = lens;  // the copy shares the mapping
  Expect(copy.J(0).data() == lens.J(0).data(), file + ": a copy shares the mapping");
  const auto raw = LensStorageBytes(lens, 1);
  Expect(raw.size() == 512 && raw.data() == reinterpret_cast<const std::uint8_t*>(lens.J(1).data()),
         file + ": storage bytes are the J span");
}

}  // namespace

int main() {
  const auto c = jlens_test::ReadJson(jlens_test::Fixtures() / "synth_case.json");
  Check("lens_synth.pt", c);
  Check("lens_synth_zip64.pt", c);
  LensFile one = LensFile::Open((jlens_test::Fixtures() / "lens_synth_single.pt").string());
  Expect(one.source_layers == std::vector<std::uint32_t>{2} && one.J(2).size() == 256,
         "single-layer lens (SETITEM, APPEND forms)");
  Expect(Throws<std::out_of_range>([&] { one.J(0); }, "no matrix"), "single-layer lens has no layer 0");
  LensFile empty{};
  Expect(Throws<std::out_of_range>([&] { empty.J(0); }, "no matrix"), "a default LensFile has no matrices");
  return jlens_test::Finish("lens_test");
}

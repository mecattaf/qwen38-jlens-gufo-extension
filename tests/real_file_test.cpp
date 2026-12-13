// SPDX-License-Identifier: Apache-2.0
// real_file_test <lens.pt>: opens a real lens (no torch), prints the layer
// count, d_model, n_prompts and the sha256 of the first and last storages.
// With an optional second argument "--expect <layers> <d_model>" it fails
// when they differ. Skips (77) without a path argument.
#include <cstdio>
#include <string>

#include "src/jlens/api.hpp"
#include "src/jlens/lens.hpp"
#include "tests/support/check.hpp"
#include "tests/support/sha256.hpp"

using namespace jlens;
using jlens_test::Expect;

int main(int argc, char** argv) {
  if (argc < 2) {
    std::printf("SKIP  pass the path of a lens .pt file to run this test\n");
    return 77;
  }
  const std::string path = argv[1];
  LensFile lens = LensFile::Open(path);
  std::printf("file: %s\nlayers: %zu\nd_model: %zu\nn_prompts: %zu\n", path.c_str(),
              lens.source_layers.size(), lens.d_model, lens.n_prompts);
  const std::uint32_t first = lens.source_layers.front();
  const std::uint32_t last = lens.source_layers.back();
  std::printf("source_layers: %u..%u\n", first, last);
  const auto b0 = LensStorageBytes(lens, first);
  const auto bn = LensStorageBytes(lens, last);
  std::printf("storage layer %u: %zu bytes sha256 %s\n", first, b0.size(), jlens_test::Sha256Hex(b0).c_str());
  std::printf("storage layer %u: %zu bytes sha256 %s\n", last, bn.size(), jlens_test::Sha256Hex(bn).c_str());
  Expect(b0.size() == lens.d_model * lens.d_model * 2, "first storage has d*d*2 bytes");
  Expect(bn.size() == lens.d_model * lens.d_model * 2, "last storage has d*d*2 bytes");
  Expect(lens.J(first).size() == lens.d_model * lens.d_model, "J(first) spans d*d values");
  bool finite = true;
  for (std::size_t i = 0; i < 4096 && i < lens.J(last).size(); ++i)
    finite = finite && ((lens.J(last)[i] & 0x7C00U) != 0x7C00U);
  Expect(finite, "the first 4096 values of the last matrix are finite fp16");
  if (argc >= 5 && std::string(argv[2]) == "--expect") {
    Expect(lens.source_layers.size() == std::stoul(argv[3]), std::string("layer count is ") + argv[3]);
    Expect(lens.d_model == std::stoul(argv[4]), std::string("d_model is ") + argv[4]);
  }
  return jlens_test::Finish("real_file_test");
}

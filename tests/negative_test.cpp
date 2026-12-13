// SPDX-License-Identifier: Apache-2.0
// Every file listed in neg_cases.json must be refused with the stated message.
#include <string>

#include "src/jlens/api.hpp"
#include "tests/support/check.hpp"

using namespace jlens;
using jlens_test::Expect;

int main() {
  const auto cases = jlens_test::ReadJson(jlens_test::Fixtures() / "neg_cases.json");
  Expect(cases.items().size() >= 12, "the negative list has at least 12 files");
  for (const auto& c : cases.items()) {
    const std::string file = c.member_str("file");
    const std::string needle = c.member_str("contains");
    std::string message;
    const bool ok = jlens_test::Throws<std::runtime_error>(
        [&] { LensFile::Open((jlens_test::Fixtures() / file).string()); }, needle, &message);
    Expect(ok, file + " is refused with '" + needle + "' (got: " + message + ")");
  }
  Expect(jlens_test::Throws<std::runtime_error>([] { LensFile::Open("/nonexistent/lens.pt"); }, "cannot open"),
         "a missing path is refused");
  return jlens_test::Finish("negative_test");
}

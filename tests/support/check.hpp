// SPDX-License-Identifier: Apache-2.0
// Minimal test helpers: PASS/FAIL lines, file and JSON readers.
#ifndef JLENS_TESTS_CHECK_HPP_
#define JLENS_TESTS_CHECK_HPP_

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <sstream>
#include <string>

namespace jlens_test {

inline int failures = 0;

inline void Expect(bool ok, const std::string& what) {
  std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++failures;
}

/// True when running `fn` throws an exception of type E whose what() contains `needle`.
template <typename E, typename F>
bool Throws(F&& fn, const std::string& needle, std::string* message = nullptr) {
  try {
    fn();
  } catch (const E& e) {
    if (message) *message = e.what();
    return std::string(e.what()).find(needle) != std::string::npos;
  } catch (...) {
    return false;
  }
  return false;
}

inline std::string ReadText(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "cannot open %s\n", path.string().c_str());
    std::exit(1);
  }
  std::ostringstream text;
  text << in.rdbuf();
  return text.str();
}

inline gufo::json::Value ReadJson(const std::filesystem::path& path) {
  return gufo::json::parse(ReadText(path));
}

inline std::filesystem::path Fixtures() { return JLENS_TEST_FIXTURES; }
inline std::filesystem::path Golden() { return JLENS_TEST_GOLDEN; }

inline int Finish(const char* name) {
  std::printf("%s: %s (%d failure%s)\n", name, failures == 0 ? "ok" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}

}  // namespace jlens_test

#endif  // JLENS_TESTS_CHECK_HPP_

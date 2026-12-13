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
#include <stdexcept>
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

// A small JSON reader for tests. gufo::json::parse lives in the host
// executable, which a standalone test binary does not link; the Value type
// itself is header-only and is what the code under test builds and reads.
class JsonReader {
public:
  explicit JsonReader(const std::string& s) : s_(s) {}
  gufo::json::Value Parse() {
    gufo::json::Value v = Val();
    Ws();
    if (p_ != s_.size()) Bad("trailing characters");
    return v;
  }

private:
  [[noreturn]] void Bad(const char* why) {
    throw std::runtime_error(std::string("test json: ") + why + " at byte " + std::to_string(p_));
  }
  void Ws() {
    while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\n' || s_[p_] == '\t' || s_[p_] == '\r')) ++p_;
  }
  bool Eat(char c) {
    Ws();
    if (p_ < s_.size() && s_[p_] == c) {
      ++p_;
      return true;
    }
    return false;
  }
  gufo::json::Value Val() {
    Ws();
    if (p_ >= s_.size()) Bad("unexpected end");
    const char c = s_[p_];
    if (c == '{') {
      ++p_;
      auto o = gufo::json::Value::object();
      if (Eat('}')) return o;
      do {
        Ws();
        std::string k = Str();
        if (!Eat(':')) Bad("expected ':'");
        o.append_member(std::move(k), Val());
      } while (Eat(','));
      if (!Eat('}')) Bad("expected '}'");
      return o;
    }
    if (c == '[') {
      ++p_;
      auto a = gufo::json::Value::array();
      if (Eat(']')) return a;
      do a.push_back(Val());
      while (Eat(','));
      if (!Eat(']')) Bad("expected ']'");
      return a;
    }
    if (c == '"') return gufo::json::Value(Str());
    if (s_.compare(p_, 4, "true") == 0) { p_ += 4; return gufo::json::Value(true); }
    if (s_.compare(p_, 5, "false") == 0) { p_ += 5; return gufo::json::Value(false); }
    if (s_.compare(p_, 4, "null") == 0) { p_ += 4; return gufo::json::Value(); }
    char* end = nullptr;
    const double d = std::strtod(s_.c_str() + p_, &end);
    if (end == s_.c_str() + p_) Bad("bad value");
    p_ = static_cast<std::size_t>(end - s_.c_str());
    return gufo::json::Value(d);
  }
  static void Utf8(std::string& o, unsigned cp) {
    if (cp < 0x80) o += static_cast<char>(cp);
    else if (cp < 0x800) { o += static_cast<char>(0xC0 | (cp >> 6)); o += static_cast<char>(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) { o += static_cast<char>(0xE0 | (cp >> 12)); o += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); o += static_cast<char>(0x80 | (cp & 0x3F)); }
    else { o += static_cast<char>(0xF0 | (cp >> 18)); o += static_cast<char>(0x80 | ((cp >> 12) & 0x3F)); o += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); o += static_cast<char>(0x80 | (cp & 0x3F)); }
  }
  unsigned Hex4() {
    if (p_ + 4 > s_.size()) Bad("short \\u escape");
    unsigned v = static_cast<unsigned>(std::stoul(s_.substr(p_, 4), nullptr, 16));
    p_ += 4;
    return v;
  }
  std::string Str() {
    if (p_ >= s_.size() || s_[p_] != '"') Bad("expected string");
    ++p_;
    std::string o;
    while (p_ < s_.size() && s_[p_] != '"') {
      char c = s_[p_++];
      if (c != '\\') { o += c; continue; }
      if (p_ >= s_.size()) Bad("bad escape");
      c = s_[p_++];
      switch (c) {
        case 'n': o += '\n'; break;
        case 't': o += '\t'; break;
        case 'r': o += '\r'; break;
        case 'b': o += '\b'; break;
        case 'f': o += '\f'; break;
        case 'u': {
          unsigned cp = Hex4();
          if (cp >= 0xD800 && cp < 0xDC00 && p_ + 1 < s_.size() && s_[p_] == '\\' && s_[p_ + 1] == 'u') {
            p_ += 2;
            cp = 0x10000 + ((cp - 0xD800) << 10) + (Hex4() - 0xDC00);
          }
          Utf8(o, cp);
          break;
        }
        default: o += c;
      }
    }
    if (p_ >= s_.size()) Bad("unterminated string");
    ++p_;
    return o;
  }
  const std::string& s_;
  std::size_t p_{0};
};

inline gufo::json::Value ParseJson(const std::string& text) { return JsonReader(text).Parse(); }
inline gufo::json::Value ReadJson(const std::filesystem::path& path) { return ParseJson(ReadText(path)); }

inline std::filesystem::path Fixtures() { return JLENS_TEST_FIXTURES; }
inline std::filesystem::path Golden() { return JLENS_TEST_GOLDEN; }

inline int Finish(const char* name) {
  std::printf("%s: %s (%d failure%s)\n", name, failures == 0 ? "ok" : "FAILED", failures,
              failures == 1 ? "" : "s");
  return failures == 0 ? 0 : 1;
}

}  // namespace jlens_test

#endif  // JLENS_TESTS_CHECK_HPP_

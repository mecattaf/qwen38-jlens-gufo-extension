// SPDX-License-Identifier: Apache-2.0
#include <string>
#include <vector>

#include "src/jlens/pt_reader.hpp"
#include "tests/support/check.hpp"

using namespace jlens;
using jlens_test::Expect;
using jlens_test::Throws;
namespace pk = jlens::pickle;

namespace {

// Programs are char arrays so that embedded NUL bytes survive.
template <std::size_t N>
pk::NodePtr Load(const char (&s)[N]) {
  return pk::Load({reinterpret_cast<const std::uint8_t*>(s), N - 1});
}

template <std::size_t N>
bool Refuses(const char (&program)[N], const std::string& needle) {
  return Throws<std::runtime_error>([&] { Load(program); }, needle);
}

void CheckArchive(const std::string& file, const std::string& prefix) {
  const std::string path = (jlens_test::Fixtures() / file).string();
  PtArchive ar = PtArchive::Open(path);
  Expect(ar.prefix() == prefix, file + ": prefix is " + prefix);
  Expect(ar.byteorder() == "little", file + ": byteorder little");
  const pk::Node& root = *ar.root();
  Expect(root.kind == pk::Node::Kind::kDict, file + ": root is a dict");
  const pk::Node* d = root.Find("d_model");
  Expect(d && d->i == 16, file + ": d_model 16");
  const pk::Node* n = root.Find("n_prompts");
  Expect(n && n->i == 7, file + ": n_prompts 7");
  const pk::Node* sl = root.Find("source_layers");
  Expect(sl && sl->items.size() == 3 && sl->items[2]->i == 2, file + ": source_layers [0,1,2]");
  const pk::Node* J = root.Find("J");
  Expect(J && J->dict.size() == 3, file + ": J has 3 layers");
  const pk::Node* t = J ? J->FindInt(1) : nullptr;
  Expect(t && t->kind == pk::Node::Kind::kTensor, file + ": J[1] is a tensor");
  if (t) {
    Expect(t->tensor.storage.type == "torch.HalfStorage" && t->tensor.storage.key == "1" &&
               t->tensor.storage.numel == 256 && t->tensor.shape == std::vector<std::int64_t>{16, 16} &&
               t->tensor.stride == std::vector<std::int64_t>{16, 1} && t->tensor.offset == 0 &&
               !t->tensor.requires_grad,
           file + ": J[1] tensor fields");
    Expect(ar.Storage("1").size() == 512, file + ": storage 1 has 512 bytes");
  }
  Expect(Throws<std::runtime_error>([&] { ar.Storage("99"); }, "no entry"), file + ": missing storage refused");
}

}  // namespace

int main() {
  CheckArchive("lens_synth.pt", "lens_synth/");
  CheckArchive("lens_synth_zip64.pt", "lens_synth_zip64/");

  // zip64: the directory carries sentinels and the zip64 extra field.
  {
    PtArchive ar = PtArchive::Open((jlens_test::Fixtures() / "lens_synth_zip64.pt").string());
    Expect(ar.entry_count() == 9, "zip64 archive has 9 entries");
    Expect(ar.EntrySize("data/0") == 512, "zip64 entry size comes from the extra field");
  }

  // In-memory parsing and truncation.
  {
    const std::string text = jlens_test::ReadText(jlens_test::Fixtures() / "lens_synth.pt");
    std::span<const std::uint8_t> all(reinterpret_cast<const std::uint8_t*>(text.data()), text.size());
    Expect(PtArchive::FromBytes(all).entry_count() == 9, "FromBytes parses the archive");
    Expect(Throws<std::runtime_error>([&] { PtArchive::FromBytes(all.first(all.size() - 5)); },
                                      "end of central directory not found"),
           "a file cut inside the end record is refused");
    Expect(Throws<std::runtime_error>([&] { PtArchive::FromBytes(all.first(10)); }, "not a zip"),
           "a tiny file is refused");
    Expect(Throws<std::runtime_error>([] { PtArchive::Open("/nonexistent/lens.pt"); }, "cannot open"),
           "a missing file is refused");
  }

  // Pickle programs, byte by byte.
  {
    auto dict = Load("\x80\x02}q\x00X\x01\x00\x00\x00kK\x05s.");
    const pk::Node* v = dict->Find("k");
    Expect(v && v->i == 5, "SETITEM stores a string key");
    auto list = Load("\x80\x02]q\x00(K\x01M\x02\x01J\xff\xff\xff\xff" "e.");
    Expect(list->items.size() == 3 && list->items[1]->i == 258 && list->items[2]->i == -1,
           "APPENDS with BININT1/2/4");
    auto one = Load("\x80\x02]K\x07" "a.");
    Expect(one->items.size() == 1 && one->items[0]->i == 7, "APPEND");
    auto tup = Load("\x80\x02K\x01K\x02K\x03\x87.");
    Expect(tup->items.size() == 3, "TUPLE3");
    auto marked = Load("\x80\x02(K\x01\x88\x89t.");
    Expect(marked->items.size() == 3 && marked->items[1]->b && !marked->items[2]->b,
           "MARK, NEWTRUE, NEWFALSE, TUPLE");
    auto lng = Load("\x80\x02]r\x2c\x01\x00\x00j\x2c\x01\x00\x00\x86.");
    Expect(lng->items.size() == 2 && lng->items[0].get() == lng->items[1].get(),
           "LONG_BINPUT / LONG_BINGET share one object");
    auto sm = Load("\x80\x02}q\x07h\x07\x86.");
    Expect(sm->items[0].get() == sm->items[1].get(), "BINGET shares one object");
    auto ordered = Load("\x80\x02" "ccollections\nOrderedDict\n)R.");
    Expect(ordered->kind == pk::Node::Kind::kDict && ordered->dict.empty(), "OrderedDict() REDUCE");
    auto empty = Load("\x80\x02)]}\x87.");
    Expect(empty->items.size() == 3, "EMPTY_TUPLE / EMPTY_LIST / EMPTY_DICT");
  }

  {
    std::vector<std::uint8_t> levels(64, 0x85);
    levels.front() = ')';
    levels.push_back('.');
    Expect(pk::Load(levels)->depth == 64, "depth boundary accepted");
    levels.insert(levels.end() - 1, 0x85);
    Expect(Throws<std::runtime_error>([&] { pk::Load(levels); }, "nesting limit"),
           "nested tuple limit enforced");
    std::vector<std::uint8_t> nodes(65537, ')');
    nodes.back() = 0x85;
    Expect(Throws<std::runtime_error>([&] { pk::Load(nodes); }, "node limit"),
           "node budget applies across the program");
    std::vector<std::uint8_t> marks(65, '(');
    Expect(Throws<std::runtime_error>([&] { pk::Load(marks); }, "mark limit"),
           "mark depth bounded separately");
  }

  // Refusals, each with a precise message.
  Expect(Refuses("\x80\x02N.", "opcode 0x4e 'N' is not supported"), "NONE opcode refused");
  Expect(Refuses("\x80\x02\x8a\x01\x05.", "opcode 0x8a is not supported"), "LONG1 refused");
  Expect(Refuses("\x80\x02" "cos\nsystem\n.", "global 'os.system' is not allowed"), "os.system refused");
  Expect(Refuses("\x80\x02" "cbuiltins\neval\n.", "global 'builtins.eval' is not allowed"), "eval refused");
  Expect(Refuses("\x80\x02" "ctorch\nFloatStorage\n.", "unsupported storage dtype"), "FloatStorage refused");
  Expect(Refuses("\x80\x02" "ctorch\nBFloat16Storage\n.", "only torch.HalfStorage"), "bf16 storage refused");
  Expect(Refuses("\x80\x02" "ctorch\nHalfStorage\n)R.", "REDUCE of global 'torch.HalfStorage'"),
         "REDUCE of a storage class refused");
  Expect(Refuses("\x80\x02}K\x01R.", "not an allowed global"), "REDUCE of a non-global refused");
  Expect(Refuses("\x80\x02X\x05\x00\x00\x00" "ab", "overruns data"), "short BINUNICODE refused");
  Expect(Refuses("\x80\x02K", "data ends"), "truncated BININT1 refused");
  Expect(Refuses("\x80\x02", "data ends while reading opcode"), "program without STOP refused");
  Expect(Refuses("\x80\x02\x85.", "stack underflow"), "TUPLE1 on an empty stack refused");
  Expect(Refuses("\x80\x02h\x05.", "unset memo index 5"), "BINGET of an unset index refused");
  Expect(Refuses("\x80\x02K\x01K\x02.", "STOP with 2 items"), "STOP with two items refused");
  Expect(Refuses("\x80\x01}.", "unsupported pickle protocol 1"), "protocol 1 refused");
  Expect(Refuses("\x80\x02}(K\x01u.", "odd number"), "odd SETITEM refused");
  Expect(Refuses("\x80\x02K\x05(K\x01K\x02u.", "target is not a dict"), "SETITEMS on an int refused");
  Expect(Refuses("\x80\x02}(]K\x01u.", "neither an int nor a string"), "list as dict key refused");
  Expect(Refuses("\x80\x02t.", "no MARK"), "TUPLE without MARK refused");
  Expect(Refuses("\x80\x02(\x85.", "stack underflow"), "TUPLE1 with a mark but no item refused");
  return jlens_test::Finish("pt_reader_test");
}

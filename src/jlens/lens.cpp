// SPDX-License-Identifier: Apache-2.0
#include "src/jlens/lens.hpp"

#include <limits>
#include <stdexcept>
#include <string>

namespace jlens {
namespace {

[[noreturn]] void Fail(const std::string& what) { throw std::runtime_error("lens: " + what); }

std::int64_t IntMember(const pickle::Node& root, const char* key) {
  const pickle::Node* n = root.Find(key);
  if (!n) Fail(std::string("data.pkl has no '") + key + "' entry");
  if (n->kind != pickle::Node::Kind::kInt)
    Fail(std::string("'") + key + "' is not an integer");
  return n->i;
}

}  // namespace

LensFile LensFile::Open(const std::string& path) {
  auto impl = std::make_shared<LensImpl>(LensImpl{PtArchive::Open(path), {}, {}});
  const PtArchive& ar = impl->archive;
  const pickle::Node& root = *ar.root();
  if (root.kind != pickle::Node::Kind::kDict) Fail("data.pkl does not hold a dict");
  if (ar.byteorder() != "little")
    Fail("byteorder is '" + ar.byteorder() + "'; only little-endian files are supported");

  const std::int64_t d = IntMember(root, "d_model");
  const std::int64_t n_prompts = IntMember(root, "n_prompts");
  if (d <= 0 || d > 1 << 20) Fail("d_model " + std::to_string(d) + " is out of range");
  if (n_prompts < 0) Fail("n_prompts is negative");

  const pickle::Node* layers = root.Find("source_layers");
  if (!layers) Fail("data.pkl has no 'source_layers' entry");
  if (layers->kind != pickle::Node::Kind::kList && layers->kind != pickle::Node::Kind::kTuple)
    Fail("'source_layers' is not a list");
  LensFile out;
  out.d_model = static_cast<std::size_t>(d);
  out.n_prompts = static_cast<std::size_t>(n_prompts);
  for (const auto& l : layers->items) {
    if (l->kind != pickle::Node::Kind::kInt || l->i < 0 ||
        l->i > std::numeric_limits<std::uint32_t>::max())
      Fail("'source_layers' holds a value that is not a layer index");
    out.source_layers.push_back(static_cast<std::uint32_t>(l->i));
  }
  if (out.source_layers.empty()) Fail("'source_layers' is empty");

  const pickle::Node* jd = root.Find("J");
  if (!jd || jd->kind != pickle::Node::Kind::kDict) Fail("data.pkl has no 'J' dict");
  for (const auto& [key, val] : jd->dict) {
    if (key->kind != pickle::Node::Kind::kInt || key->i < 0 ||
        key->i > std::numeric_limits<std::uint32_t>::max())
      Fail("a key of 'J' is not a layer index");
    const auto layer = static_cast<std::uint32_t>(key->i);
    const std::string L = "layer " + std::to_string(layer);
    if (val->kind != pickle::Node::Kind::kTensor) Fail(L + ": the value is not a tensor");
    const pickle::TensorRef& t = val->tensor;
    if (t.storage.type != "torch.HalfStorage")
      Fail(L + ": dtype " + t.storage.type + " is not torch.HalfStorage");
    if (t.storage.location != "cpu") Fail(L + ": storage location is '" + t.storage.location + "', not cpu");
    if (t.shape.size() != 2 || t.shape[0] != d || t.shape[1] != d)
      Fail(L + ": shape is not (" + std::to_string(d) + ", " + std::to_string(d) + ")");
    if (t.stride.size() != 2 || t.stride[0] != d || t.stride[1] != 1)
      Fail(L + ": stride is not contiguous (" + std::to_string(d) + ", 1)");
    if (t.offset != 0) Fail(L + ": storage offset " + std::to_string(t.offset) + " is not 0");
    if (t.requires_grad) Fail(L + ": tensor requires grad");
    if (t.storage.numel != d * d)
      Fail(L + ": storage holds " + std::to_string(t.storage.numel) + " elements, expected " +
           std::to_string(d * d));
    const std::string entry = "data/" + t.storage.key;
    const std::uint64_t want = static_cast<std::uint64_t>(d) * static_cast<std::uint64_t>(d) * 2;
    std::span<const std::uint8_t> bytes;
    try {
      if (ar.EntrySize(entry) != want)
        Fail(L + ": storage entry '" + entry + "' has " + std::to_string(ar.EntrySize(entry)) +
             " bytes, expected " + std::to_string(want));
      bytes = ar.Entry(entry);
    } catch (const std::runtime_error& e) {
      const std::string m = e.what();
      if (m.rfind("lens: ", 0) == 0) throw;
      Fail(L + ": " + m);
    }
    if (reinterpret_cast<std::uintptr_t>(bytes.data()) % alignof(std::uint16_t) != 0)
      Fail(L + ": storage '" + entry + "' is not 2-byte aligned in the file");
    if (!impl->j.emplace(layer, std::span<const std::uint16_t>(
                                    reinterpret_cast<const std::uint16_t*>(bytes.data()),
                                    static_cast<std::size_t>(d * d)))
             .second)
      Fail(L + " appears twice in 'J'");
    impl->storage_key[layer] = entry;
  }
  for (std::uint32_t l : out.source_layers)
    if (impl->j.find(l) == impl->j.end())
      Fail("source layer " + std::to_string(l) + " has no matrix in 'J'");
  out.impl = std::move(impl);
  return out;
}

std::span<const std::uint16_t> LensFile::J(std::uint32_t layer) const {
  if (impl) {
    const auto it = impl->j.find(layer);
    if (it != impl->j.end()) return it->second;
  }
  throw std::out_of_range("lens: layer " + std::to_string(layer) + " has no matrix");
}

std::span<const std::uint8_t> LensStorageBytes(const LensFile& lens, std::uint32_t layer) {
  if (lens.impl) {
    const auto it = lens.impl->storage_key.find(layer);
    if (it != lens.impl->storage_key.end()) return lens.impl->archive.Entry(it->second);
  }
  throw std::out_of_range("lens: layer " + std::to_string(layer) + " has no matrix");
}

}  // namespace jlens

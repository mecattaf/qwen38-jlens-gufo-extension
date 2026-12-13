// SPDX-License-Identifier: Apache-2.0
// Internal state behind jlens::LensFile (declared in api.hpp).
#ifndef JLENS_LENS_HPP_
#define JLENS_LENS_HPP_

#include <map>
#include <span>

#include "src/jlens/api.hpp"
#include "src/jlens/pt_reader.hpp"

namespace jlens {

/// Owns the mapped archive. `j` points into the mapping.
struct LensImpl {
  PtArchive archive;
  std::map<std::uint32_t, std::span<const std::uint16_t>> j;  // layer -> d*d fp16 bits
  std::map<std::uint32_t, std::string> storage_key;           // layer -> "data/<key>" suffix
};

/// The bytes of the storage behind `layer`, as stored (for hashing and tools).
std::span<const std::uint8_t> LensStorageBytes(const LensFile& lens, std::uint32_t layer);

}  // namespace jlens

#endif  // JLENS_LENS_HPP_

// SPDX-License-Identifier: Apache-2.0
// Scalar reference readout (tests and parity references only; never linked
// into a shipped provider).
#ifndef JLENS_READOUT_REF_HPP_
#define JLENS_READOUT_REF_HPP_

#include <memory>

#include "src/jlens/api.hpp"

namespace jlens {

/// Reference implementation of Readout in plan section 1.6 order:
///   y = J_l h (layer == head.anchor_layer: y = h)
///   y = y * rsqrt(mean(y^2) + norm_eps) * norm_weight
///   y *= output_scale
///   z = W_U y;  if logit_softcap > 0: z = cap * tanh(z / cap)
///   logprob = z - logsumexp(z)
/// Values are fp32; sums and the logsumexp use double accumulators.
/// Rows come out layer-major (the order of Activations::layers), then in the
/// order of `positions`; ids are sorted by logit descending, ties by lower id.
/// `lens` and everything `head` points to must outlive the returned object.
/// Throws std::invalid_argument on inconsistent inputs and std::out_of_range
/// for a layer without a matrix or a position beyond the rows.
std::unique_ptr<Readout> CreateReference(const LensFile& lens, const HeadSpec& head);

}  // namespace jlens

#endif  // JLENS_READOUT_REF_HPP_

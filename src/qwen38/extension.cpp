// SPDX-License-Identifier: Apache-2.0
#include <gufo/ext/registry.hpp>

// The decision provider registers from gufo_qwen38_jlens_hip
// (qwen38_jlens_provider_register, src/qwen38/provider.cpp;
// extension.json providers[0].target), which exists only in a HIP build:
// there is no CPU provider.
void qwen38_jlens_register(gufo::ext::Registry& registry) { (void)registry; }

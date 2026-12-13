# Upstream material

| Source | Revision | Used for | Here |
| --- | --- | --- | --- |
| [gufo-org/gufo](https://github.com/gufo-org/gufo) v0.41.0 (MIT) | `06aea4c2a05a199eb053e10a14ec6ee4b858673f` | the in-tree Qwen text provider, reached through `<gufo/ext/text.hpp>` and `EncodeHiddenStates`; used, not copied | `src/qwen38/` |
| gemmascope-gufo-extension (MIT) | `c4443ed` | `extension.json` and `extension.cmake` shape, `models.lock.json` layout, docs layout; later the half-weight GEMM and row kernels | whole tree |
| franzmoca/gemma4-gufo-extension (MIT, Francesco Moca) | `a71716a9d739a000157202b603dd337272265db5` | extension layout, test helper, HIP kernels (via gemmascope) | `src/jlens/hip/half_gemm.*` (kernel with an added accumulate flag), `src/jlens/hip/readout_kernels.*` (RMSNorm row kernel shape) |
| ConjunctionCreature/pplx-decider-gufo-extension (MIT) | `e03b0ad` | decision provider registration and probe, linking pattern | `src/qwen38/provider.cpp`, `probe.cpp` |
| anthropics/jacobian-lens; Neuronpedia `jlens` | `7724688` (jlens) | lens semantics, behaviour only | `src/jlens/` |
| eyes-ml/Qwen3.8-27B_jacobian-lens (Apache-2.0) | `f8608c19b441f605d87ce46b80184f3774d75f2c` | the lens weights | `models.lock.json` |
| unsloth/Qwen3.8-27B-GGUF (Apache-2.0) | `ce331efc48d5722b4b8041f72793e530eae18d9b` | base weights, core's own pin | `models.lock.json` |

`src/jlens/api.hpp` is the fixed interface other work packages code against.

`src/jlens/readout_hip.cpp` follows gemmascope c4443ed `src/sae.cpp` for the host top-k (heap scan, ties to the lower id), MIT credit as above.

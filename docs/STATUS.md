# Status

Labels: written / compiled / cpu-tested / measured / assumed (see [QUALITY.md](QUALITY.md)).
Updated after the hardware round of 2026-12-13 (AMD Strix Halo, gfx1151, Linux 7.4-rc6, Gufo 0.41.0 stock and patched).

## State in one paragraph

**Measured on the device.** The device readout, the host change, the lens math (G1), the shipped serve path against the bf16
reference (G3, Q8 and Q4), `gufo decide`, and the stock-host fallback all ran on the GPU. Every gate that ran passes with a
wide margin, and no gate was relaxed. Gate G2, the host's activations against the bf16 ones, was measured after the release
commit and passes. Every claim names its kit job; copies of the job files are under [evidence/](evidence/).

## Host dependency

The per-layer lens needs `TextHiddenStateRequest::layers` in Gufo. The change is a pull request,
**[gufo-org/gufo#2001](https://github.com/gufo-org/gufo/pull/2001)** ("feat(ext): select decoder layers for text hidden-state
encoding"), branch `feat/text-hidden-state-layers` of `mecattaf/gufo`. Its Qwen HIP test passes on the device (below). Two
host builds were tested:

- **patched:** v0.41.0 with the same commit cherry-picked (`mecattaf/gufo` branch `v0.41.0-hidden-layers`, `f45e00e6`,
  Extension API 0.3.77). It serves the full lens.
- **stock:** Gufo v0.41.0 (`06aea4c2`, API 0.3.76). The extension installs, loads and serves the anchor layer only. Any source
  layer is answered with 400 `invalid_request`, naming gufo-org/gufo#2001.

The extension source is one tree for both hosts. It detects the field at compile time.

## Device results (kit jobs, 2026-12-13)

| Step | Kit job (`$K/out/...`) | Result |
| --- | --- | --- |
| Device readout test (synthetic lens, d=64, vocab 1000) | `qwen38-lens-small-20261213T022023Z` | passes. Five cases; max abs logit error 2.3e-6, max abs logprob error 1.9e-6 against a double-precision readout (gate 1e-3) |
| G1: reference activations through the device readout, 63 lens layers plus the anchor, 193 positions, 12,352 rows | same job | **top-1 1.0000, mean top-10 Jaccard 0.99999, mean abs delta logprob 2.2e-5 nat** (gates 0.99, 0.97, 0.05). Head from the Q8 GGUF (BF16 unembedding) |
| Host change: `qwen_text_hidden_states_test` on the Q4 GGUF | `qwen38-lens-host-test-20261213T022347Z` | passes. `[63]` is bit-identical to the default; a 7-layer request's last block is bit-identical to it; a middle block equals that layer requested alone; a 4,104-token prompt over two prefill chunks keeps its order. About 200 s, peak GTT 25.8 GB |
| G3, Q8, patched host, `gufo serve decision`, 8 prompts as raw text, every layer and position | `qwen38-lens-all-20261213T025956Z/q8-hs` | **layers 16 to 62: top-1 0.9786, Jaccard 0.9676**; all 63 lens layers: 0.9768, 0.9664; **anchor top-1 against the model's own bf16 final top-1 0.9845** (gates 0.85, 0.70, 0.95). Token ids equal the reference's for all 8 prompts |
| G3, Q4, patched host | `.../q4-hs` | layers 16 to 62: top-1 0.9355, Jaccard 0.9045; anchor 0.9637 (Q4 model-id gate 0.75, 0.60: passes; it also clears the Q8 gate) |
| `gufo decide`, Q8: `{"op":"info"}` and one lens request (prompt `wiki-1`, 19 tokens, every layer, last position, top 10) from one model load | `.../q8-hs/decide.out` | both answered. The token ids equal the reference's, and there are 64 rows. Layer 63's top-1 is ` It` (id 1049), the bf16 model's own top-1 at that position; layer 62 through the lens gives the same token |
| Stock host, Q4: info, anchor-only readout, a source layer | `.../q4-stock` | `layer_select:false`, `host_change:"gufo-org/gufo PR #2001"`. Anchor rows for all 193 positions agree with the bf16 model's top-1 at 0.9637, the same figure as on the patched host. `layers:[20]` gets 400 with the documented message |
| G2: host residuals against bf16, per layer, Q8 and Q4 | `qwen38-lens-g2-20261213T043145Z` | **passes. Lowest per-layer mean cosine: Q8 0.99978, Q4 0.99651** (gate 0.98 for Q8). See "Gate G2" |

Memory and speed: [HARDWARE.md](HARDWARE.md). The CPU lane was busy during every device job (`overlap` in each job). Parity
is unaffected, but the speed figures were measured under CPU load.

## Gate G2

**Measured after the release commit, passes.** Kit job `qwen38-lens-g2-20261213T043145Z` ([evidence](evidence/g2-20261213T043145Z/))
ran the host-tree capture `tools/host/qwen_hidden_states_dump.cpp`. The capture creates Gufo's Qwen runner through the
in-tree provider and asks `EncodeHiddenStates` for all 64 layers of the 8 reference prompts. Each layer's residual is
compared with the bf16 reference by cosine and averaged over the 193 positions.

| | Lowest per-layer mean cosine | Layer 0 | Layer 31 | Layer 62 | Layer 63 | Gate (Q8) |
| --- | --- | --- | --- | --- | --- | --- |
| Q8 (UD-Q8_K_XL) | **0.99978** (layer 60) | 0.99999 | 0.99991 | 0.99979 | 0.99982 | 0.98 at every layer: passes |
| Q4 (UD-Q4_K_XL) | 0.99651 (layer 59) | 0.99995 | 0.99886 | 0.99678 | 0.99773 | passes as well |

The cosine drops slowly with depth and stays far above the gate, and the G3 numbers agree with that. The capture of all 64
layers took 2.6 to 3.1 s per prompt (13 prompt passes). The two capture attempts before this one produced no activations:

1. Inside `qwen38-lens-all-20261213T025956Z`, the old extension tool target could not reach the Qwen provider (deviation 1).
2. In `qwen38-lens-g2-20261213T034252Z` ([evidence](evidence/g2-20261213T034252Z/)), the host-tree tool stopped before any
   GPU work with "BeginExtension must precede provider registration". The tool now begins an extension first, as the host
   does before it calls an extension's entry point. The released extension code did not change.

## Build and test results

The builds ran on the GPU host under the build lock (`-j24`, `MemoryMax=32G`) and the CPU tests under the ref lock
(`MemoryMax=16G`, runtime isolation, no GPU visible). The extension's own files compile without warnings.

| Build | Host | Result |
| --- | --- | --- |
| In-tree, stock | Gufo v0.41.0 (`06aea4c2`), API 0.3.76 | 14 targets: provider, Qwen library, HIP readout test, G1 probe, 4 Qwen tests and 6 core tests. `ctest` 15/15 passed (1 skipped by design: `core_real_file` without a path; `core_real_file_path` runs the same test on the real lens). Layer selection printout: no |
| In-tree, patched | `v0.41.0-hidden-layers` (`f45e00e6`), API 0.3.77 | the same 14 targets. `ctest` 15/15 passed, same skip. Layer selection printout: yes |
| SDK install from a clean clone (`c97048d`, the commit the device ran), stock | `gufo-0.41.0` and its SDK | `Installed qwen38_jlens 0.1.0` in 16 s; `gufo diagnose --section extensions` lists `qwen38-jlens` available. This store served the stock-host job |
| SDK install from a clean clone (`c97048d`), patched | `gufo-0.41.0-hslayers` and its SDK | the same. This store served the Q8 and Q4 jobs |

Since `c97048d`, the shipped code is unchanged. Only docs, tools and payloads moved, plus the removal of the `jlens_capture_acts`
tool target (see deviations).

## Deviations in the hardware round

1. **G2 capture moved out of the extension.** `jlens_capture_acts` (an extension tool target) failed on the device with
   "this Gufo host has no text provider qwen27-q4". A standalone program is not a Gufo host, so nothing registers the
   in-tree Qwen provider. Gufo's external-extension isolation check also refuses to link the Qwen module, and rightly so.
   The capture is now `tools/host/qwen_hidden_states_dump.cpp`. It is built inside the patched Gufo checkout as one more Qwen
   HIP test executable ([RECIPES.md](RECIPES.md)), registers the provider the way the host does, and creates the runner
   through the provider's own `create`, the path the extension takes. The tool target was removed from `extension.json`
   and `extension.cmake`.
2. **`tools/eval/compare.py` read the probe's rows under the wrong key.** The G1 comparison inside the kit job matched no
   rows. It was recomputed off the lane from that job's own `g1-readout.json` with the fix (`70a60ec`). The device output was
   not rerun.
3. **Steps 2 and 4 ran in one kit job, and so did steps 5 to 8**, to save lane acquisitions (payloads `qwen38-lens-small.sh`
   and `qwen38-lens-all.sh`). Step 6 is the `gufo decide` call inside the Q8 step.
4. **`kLayerSelectHostChange`** names the pull request (`gufo-org/gufo PR #2001`). It was set after the host PR opened and
   before the device ran the serve steps (`c97048d`).
5. The `gufo decide` lens request took 40.4 s on Q8 because the lens file had dropped out of the page cache and was read
   over the network inside the job. With the file cached, the same request on Q4 took 3.9 s. Neither is a clean speed
   figure; the serve timings are.

## Banned-construct scan (`tools/dev/banned-scan.sh`)

The scan covers what ships: `src/`, `extension.cmake` and `extension.json`. It found no process launching, network access,
environment harvesting, dynamic loading or assembly, CMake process/download/fetch/install code, private Gufo headers, or
non-`ext` Gufo includes. One experimental public header is used and listed in the README:
`<gufo/ext/experimental/ggml_dequant.hpp>`, in `src/qwen38/head_gguf.cpp`. `production_paths` excludes `tests/`, `tools/`
(including `tools/host/`, which is never built by the extension) and `docs/`. `std::thread` is used for the host-side top-k
and the head dequantization (gemmascope precedent).

## Publication

The development history names internal hosts and paths, so the repository is published from one fresh commit
(`tools/dev/scrub-check.sh` passes on the tree): `c2eefe0241db72c4e7b5a5e0cebd497a04b8a125`, tag `v0.1.0`, source digest
`sha256:1c9fce52f0c8e4935366591e3ae227822d918b15de656ce4d486cadc51609b2a`. The G2 results and the URL-install check came
after that commit and are recorded in a later docs-only commit; the extension code is the tagged one.

Install by URL (`tools/dev/url-install.sh`): `gufo extension install https://github.com/mecattaf/qwen38-jlens-gufo-extension@<commit>` with the commit above
went into an empty store on each host (patched 8 s, stock 7 s, build cache warm). `gufo diagnose` lists `qwen38-jlens` available
on both. Kit job `qwen38-url-smoke-20261213T044419Z` ([evidence](evidence/url-smoke-20261213T044419Z/)) served each store on
the Q4 model. The patched host answered `layers [20,45,62,63]` with HTTP 200, and the stock host answered the anchor with
HTTP 200.

## Not run

- A corpus-scale evaluation: the reference is 8 prompts of at most 32 tokens (193 positions).
- Chat-templated input (`messages`) against a reference. The ChatML prompt in the set is sent as raw text.
- A long prompt near the 512-token limit on the device.
- A clean speed run with the CPU lane idle.
- The `gufo model install` route, followed by serving by model id.
- Any other GPU than gfx1151.

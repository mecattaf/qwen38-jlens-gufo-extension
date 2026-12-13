# Status

Labels: written / compiled / cpu-tested / measured / assumed (see [QUALITY.md](QUALITY.md)).
Updated at the integration of the four code branches (`jlens-core`, `readout-hip`, `qwen-source`, `reference`) into `main`.

## State in one paragraph

**Code complete on the CPU side, not run on the device.** The lens reader, the scalar readout, the contract, the Qwen-side
source and head, the HIP device readout, the provider, the G1 probe and the G2 capture tool are written and compiled against both
hosts; 15 CPU tests pass on each build. Nothing has run on the GPU or the NPU, so the device readout, the host change on the
device and every parity gate (G1 to G3) are open. The hardware round is [RECIPES.md](RECIPES.md).
The cut-line step 6 (patched host cannot be built or core provider unreachable) does **not** apply: the patched host was built,
and the core provider is visible from a decision process.

## Host dependency

The per-layer lens needs `TextHiddenStateRequest::layers` in Gufo. It is written, CPU-contract-tested and pushed, not merged and
not yet opened as a pull request (the device test comes first, step 3 of the hardware round):

- `mecattaf/gufo` branch `feat/text-hidden-state-layers` (commit `51aa2865`, on upstream main `a454f989`);
- `mecattaf/gufo` branch `v0.41.0-hidden-layers` (commit `f45e00e6`, the same change on tag v0.41.0; this is the device host).

A patched host reports Extension API 0.3.77, so `>= 0.3.76` loads on it and on stock v0.41.0. On stock Gufo the extension serves
the anchor layer only (cpu-tested with a fake runner; not run on a real stock host).

## Build and test results

All builds ran on the GPU host under the build lock (`-j24`, `MemoryMax=32G`, `df -h /nix` above 40 GB free), CPU tests under
the ref lock (`MemoryMax=16G`, inside the runtime isolation wrapper, no GPU visible). Extension files compile with no warnings.

| Build | Host | Result |
| --- | --- | --- |
| In-tree, stock | Gufo v0.41.0 (`06aea4c2`), API 0.3.76 | 15 targets built (provider, Qwen library, HIP readout test, G1 probe, G2 capture tool, 4 Qwen tests, 6 core tests): compiled. `ctest`: 15/15 passed, 1 skipped by design (`core_real_file` without a path; `core_real_file_path` is the same test with the real lens). Layer selection printout: no. |
| In-tree, patched | `v0.41.0-hidden-layers` (`f45e00e6`), API 0.3.77 | the same 15 targets compiled; `ctest` 15/15 passed, same skip. Layer selection printout: yes. |
| SDK install from a clean clone, stock | `gufo-0.41.0` + its SDK | `Installed qwen38_jlens 0.1.0`; `gufo diagnose --section extensions` lists `qwen38-jlens` available |
| SDK install from a clean clone, patched | `gufo-0.41.0-hslayers` + its SDK | the same |

Module stores (empty before each install), on the GPU host:
`<work root>/qwen38-jlens/int/modules-stock/store` and `<work root>/qwen38-jlens/int/modules-hslayers/store`
(work root `/var/tmp/extension-tests`; RECIPES.md has the environment each needs).

The CPU tests that ran (each build): `qwen_source`, `qwen_decider` (provider end to end with the fake source, contract JSON against
a double-precision oracle), `qwen_head` (synthetic F32/F16/BF16/Q8_0), `qwen_head_q4` (real Q4 GGUF), `qwen_tokenizer_{gguf,json}_{interim,reference}`
(6/6 and 8/8 prompts), `core_pt_reader`, `core_lens`, `core_negative`, `core_readout_ref`, `core_contract`, `core_real_file_path`
(real lens: 63 layers, d_model 5120, n_prompts 1000). Built and **not run**: `qwen38_jlens_hip_readout_test`, `jlens_readout_probe`,
`jlens_capture_acts` (all need the GPU).

## Docs and semantics check

`docs/LENS-SEMANTICS.md` (hook point, J orientation, epsilon, anchor) was read against `readout_ref.cpp`, `readout_hip.cpp` and
`source_host.cpp`: `y = J h` with J row-major `[out][in]`, anchor uses `y = h`, `y * rsqrt(mean(y^2) + eps) * norm_weight`,
`norm_weight` is the GGUF tensor (it already holds the checkpoint's `1 + w`), eps 1e-6, no output scale or softcap, layer `l` =
block `l`'s output and layer 63 is pre-norm. They agree; no code change was needed. The one open point of the semantics note (does
the GGUF fold the 1) was answered by the Q4 file: it does, and the note says so.

## Deviations from the plan (integrate)

1. The provider's contract is parsed by `src/qwen38/decider.cpp`, not by `src/jlens/contract.*`. `contract.*` is compiled into the
   library and tested (golden JSON) as the base-agnostic form for the muse family; the provider does not call it. Two parsers is
   duplication; it was kept because both are tested and merging them would change tested behaviour.
2. `provider.cpp` no longer gates the device path on `__has_include`: a missing readout header is now a compile error instead of a
   silent provider that reports "no device readout".
3. The core tests, written as a standalone CMake project by jlens-core, are in-tree targets (`qwen38_jlens_core_*_test`).
   `tests/CMakeLists.txt` stays as the standalone form.
4. Added `tools/jlens_capture_acts.cpp` (the G2 capture was missing from the plan), `tools/eval/serve_prompts.py` and the kit payloads
   in `tools/payloads/`. All written or compiled, none run.
5. Manifest `license` is `Apache-2.0 AND MIT` (the half-weight GEMM and layout are adapted from MIT code), following reax's form.
6. Not done: the `CreateReference` cross-check inside `hip_readout_test` (readout-hip left a marked spot): the test keeps its own
   double-precision reference, and `core_readout_ref` covers `CreateReference` against numpy. The head's host copy (2.54 GB) is
   still held after the device upload.

## Banned-construct scan (`tools/dev/banned-scan.sh`)

```
[process launching] none
[network] none
[environment harvesting] none
[dynamic loading and asm] none
[cmake process, download, fetch, install code] none
[private gufo headers] none
[non-ext gufo includes] none
[experimental public headers, listed in README]
  src/qwen38/head_gguf.cpp:10:#include <gufo/ext/experimental/ggml_dequant.hpp>
[prebuilt binaries in production paths]
  none (fixtures with .pt files exist only under tests/, excluded from production)
[model ids and keys of this extension]
  provider qwen38-jlens decision ['gguf:qwen27'] ['qwen3.8-27b-jlens']
  model qwen38-27b-jlens-q8
  model qwen38-27b-jlens-q4
```

The scan covers what ships (`src/`, `extension.cmake`, `extension.json`). `tests/`, `tools/` and `docs/` are excluded by
`production_paths`. `std::thread` and `std::jthread` are used in `src/jlens/readout_hip.cpp` and `src/qwen38/head_gguf.cpp` for the
host-side top-k and the head dequantization (gemmascope has the same precedent). Fixtures with `.pt` files are test data under `tests/`.

## Publication scrub (`tools/dev/scrub-check.sh --history`)

Tracked files: nothing found (internal host names, home and notes paths, work-session paths, personal names).
History: **earlier commits still contain such text** (the earlier commits of the docs and scripts); the author identity of every
commit is the maintainer's own name and email. **The filer must publish from a fresh single-commit history** (squash the tree
into one new commit authored as the maintainer, then tag it); the draft registry entry's revision and digest are placeholders until then.

## Registry draft

`registry/qwen38_jlens.json`: `base_model` `Qwen/Qwen3.8-27B`, `quantization` `UD-Q8_K_XL` and `UD-Q4_K_XL`, `drafting` empty,
`image_input` false, `license` `Apache-2.0 AND MIT`, `api_version` `>= 0.3.76`, and a release note that states the host dependency
and the stock fallback. It validates with `tools/registry.py check` (33 entries). The schema has no separate field for the host
dependency, so it is in the release `notes` and must also be in the pull request body. `revision` and `digest` are placeholders.
Whether `base_model` should read `Qwen3.8 27B` (as people name it) is the filer's call; the plan and the task say `Qwen/Qwen3.8-27B`.

## Not done

Any GPU or NPU execution; steps 2 to 8 of the hardware round; the host pull request (its device test is step 3); tag, public
repository, URL install, digest, registry pull request.

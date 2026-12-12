# Status

Updated at scaffold. Labels: written / compiled / cpu-tested / measured / assumed.

## Provider visibility from a decision process

VISIBLE (measured, stock SDK gufo-0.41.0, API 0.3.76). A decision process started by `gufo decide`
sees the core Qwen text provider: `ProbeTextProvider(reader)` returns a provider for a GGUF with
`general.architecture=qwen35`, `embedding_length=5120`, and `FindTextProvider("qwen27-q4")` returns one.
The `op:"info"` answer was `core_probe_provider_found:true, core_find_provider_found:true,
runner_created:false`. The cut-line step 6 does not apply on this point.
Caveat: the real Qwen3.8-27B-UD-Q4_K_XL GGUF was not on the Library yet, so the probe ran on a
metadata-only GGUF written by `tests/tools/make_probe_gguf.py` (no tensors, no weights). The real file
is expected to behave the same (core's own `ProbeQwenGguf` reads the same two keys) but was not run.
`gufo diagnose --section extensions --json` lists provider `qwen38-jlens` as available.

## Done

- extension.json, models.lock.json (sizes and LFS sha256 from the Hugging Face tree API at the pinned revisions): written.
- src/jlens/api.hpp (plan section 1.6): written.
- Stub provider answering `{"op":"info"}`: written; no runner is created.

## Not done

Everything else in the plan: lens reader, readout, activation source, head, contract, parity.

## Scaffold acceptance

- `gufo extension install <dir> --yes` into an empty store (`GUFO_EXTENSIONS_DIR`, empty `HOME`, `GUFO_SDK_DIR`
  pointing at `gufo-0.41.0-sdk/lib/gufo/sdk`): compiled, installed (9 s of compile, 10 min waiting for build.lock).
- `depends: ["qwen"]` is accepted by the stock SDK.

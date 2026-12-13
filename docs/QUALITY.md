# Quality: what is claimed, and how far it was checked

Every claim carries one label:

- **written**: the code or document exists; nothing was compiled or run to check this claim.
- **compiled**: it builds, warning-free in this extension's own files; nothing was run.
- **cpu-tested**: a test or a reference computation ran on the CPU (no GPU visible) and passed.
- **measured**: a number was read off a run; the run is named.
- **assumed**: believed from reading, arithmetic or the lens card; not checked.

Device results are from an AMD Strix Halo (gfx1151, Linux 7.4-rc6, Gufo 0.41.0 and the patched
v0.41.0 host), 2026-12-13. Every measured claim names its kit job; the job's own files are copied under
[docs/evidence/](evidence/) (`$K/out/<job>` on the GPU host).

## Lens file and reader (CPU)

| Claim | Label | Evidence |
| --- | --- | --- |
| The reader opens the real lens: 63 layers (0 to 62), d_model 5120, `n_prompts` 1000, each matrix 5120 x 5120 binary16 | cpu-tested | `qwen38_jlens.core_real_file_path`; sha256 of `data/0` `ffffe7356181828c08715aaa8575644d733ad3160e914540faaad6b0bc9b4a2f`, of `data/62` `760acbc78512294b482f44ed486d5c076bf743f03279721259ac6480b4ed75e6` |
| Zip32 and zip64 archives, stored entries only, are read without torch; the pickle reader accepts 27 opcodes and 3 globals and runs no code | cpu-tested | `core_pt_reader`, `core_lens` on hand-built archives that follow `torch.save`'s layout (torch is installed nowhere on the build host); the real file is the check against actual torch output |
| 12 malformed files (unknown global, compressed entry, wrong dtype, big-endian, truncated, non-square, offset, stride, missing layer, bad opcode, not a zip) are refused with the expected message | cpu-tested | `core_negative` |
| Only `torch.HalfStorage` is accepted | written | `pt_reader`; other dtypes are refused (tested), a different lens may need an extension |

## Readout math

| Claim | Label | Evidence |
| --- | --- | --- |
| The scalar readout equals a numpy computation within 1e-5 (plain, and with output scale and softcap) on zip32 and zip64 fixtures | cpu-tested | `core_readout_ref` |
| The documented orientation `y = J h` (not `J^T h`) is the one that agrees with the model: at layer 62 over 193 positions the top-1 of `J h_62` equals the model's own final top-1 at 0.746 against 0.290 for `J^T h_62`; mean cosine with `h_63` 0.877 against 0.268 | measured | bf16 transformers 5.17.0 reference on the CPU lane, `docs/EVALUATION.md`; kit output directory named there |
| Layer `l` of the host capture is the output of decoder block `l`, equal to transformers `hidden_states[l+1]`; layer 63 is taken before the final norm | measured | the same capture: hooks equal `hidden_states[l+1]` exactly (max abs diff 0.0) for l < 63; `hidden_states[64]` is post-norm |
| The GGUF `output_norm.weight` already holds `1 + w` of the checkpoint's norm; the readout multiplies by it and adds nothing | cpu-tested | Q4 GGUF against the bf16 checkpoint: 5120 values, max abs difference 0 |
| The anchor row (`y = h_63`, fp32 readout) agrees with the model's own bf16 final top-1 at 0.979 of positions | measured | the same capture; leaves 0.029 of slack against the 0.95 gate G3 |
| The device readout reproduces a double-precision readout on a synthetic lens (d=64, vocab 1000): plain, output scale, softcap, both, and a 7-row chunk with a 1-layer cache; max abs logit error 2.3e-6, max abs logprob error 1.9e-6 (gate 1e-3) | measured | `qwen38_jlens_hip_readout_test`, job `qwen38-lens-small-20261213T022023Z` ([evidence](evidence/small-20261213T022023Z/)) |
| Gate G1: the reference bf16-model activations through the device readout, all 63 lens layers plus the anchor, every position of the 8 prompts (12,352 rows), against the fp32 reference readout: top-1 agreement 1.0000, mean top-10 Jaccard 0.99999, mean abs delta logprob of the reference top-1 2.2e-5 nat (gates 0.99, 0.97, 0.05) | measured | `jlens_readout_probe` with the head from the Q8 GGUF, same job, `g1-compare.json` |
| Splitting activations into two binary16 halves keeps the low bits (about 22 bits instead of 11) | written | readout-hip deviation 1; with the split on (the default), G1 above passes with a wide margin; the split-off form is not measured. `split_activations=false` is a speed option only |

## Base model side

| Claim | Label | Evidence |
| --- | --- | --- |
| The head loads from the real Q4 GGUF: shape 5120 x 248320, norm F32 (5120 values equal to gguf-py), eps 1e-6 from the file, unembedding Q6_K untied, first 4 unembedding rows equal gguf-py rounded to binary16 (20480/20480, worst 0.5 binary16 ulp) | cpu-tested | `qwen38_jlens.qwen_head_q4` |
| The head of the Q8 file loads: unembedding BF16, base tensors Q8_0; G1 (which reads its head from the Q8 file) passes | measured | `info` answer in `evidence/all-20261213T025956Z/q8-hs/decide.out`; job `qwen38-lens-small-20261213T022023Z` |
| Anchor layer = decoder layers - 1 = 63 (`block_count` 65 minus `nextn_predict_layers` 1) | cpu-tested | real Q4 GGUF metadata |
| Token ids of the 8 reference prompts (and 6 interim prompts) equal the Hugging Face tokenizer's, through the GGUF tokenizer (the shipped path) and through `tokenizer.json` | cpu-tested | `qwen_tokenizer_{gguf,json}_{reference,interim}` |
| The core provider `qwen27-q4` is reachable from a decision process and creates the real runner, on both hosts | measured | `info` answers `"provider":"qwen27-q4"` with the real Q8 and Q4 files, patched and stock (`evidence/all-20261213T025956Z/*/decide.out`) |
| The activation source returns the right layers and the right error on a stock host | measured | fake runner on the CPU (`qwen_source`), and on the device: patched host `layer_select:true`, stock host `layer_select:false` with the documented 400 (`evidence/all-20261213T025956Z/q4-stock/stock-source-layer.json`) |
| The real Qwen3.8-27B runner returns `[token][layer][width]` residuals through `EncodeHiddenStates` with a layer selection: `[63]` alone is bit-identical to the default; a 7-layer request (two passes) has a last block bit-identical to the default; a middle layer's block equals that layer requested alone; a 4,104-token prompt over two prefill chunks keeps its order | measured | the host change's `qwen_text_hidden_states_test` on the Q4 GGUF, about 200 s on the device, peak GTT 25.8 GB; job `qwen38-lens-host-test-20261213T022347Z` ([evidence](evidence/host-test-20261213T022347Z/)) |
| One prefill pass captures at most 5 layers, so all 64 layers need 13 passes: a full request (64 layers, every position, 18 to 30 tokens) takes 2.7 to 3.3 s on Q8 | measured (short prompts); 512 tokens assumed (about 16.5 s, the host change's pass-cost estimate) | `evidence/all-20261213T025956Z/q8-hs/timings.json` (CPU lane busy at the time) |
| Quantized (Q8, Q4) activations stay close to the bf16 ones the lens was fitted on | assumed (activations); measured (readout) | G2, the per-layer activation cosine, did not produce a measurement ([STATUS](STATUS.md), "Gate G2"). G3 measures the readout of those activations: Q8 top-1 0.979, Q4 0.936 at layers 16 to 62 |

## Contract and provider

| Claim | Label | Evidence |
| --- | --- | --- |
| The `lens` and `info` answers match the double-precision oracle on a fake source; about 28 malformed requests are rejected before any device work; golden JSON bodies are stable | cpu-tested | `qwen_decider`, `core_contract` |
| On a stock host a source layer is rejected with text naming the host change and only the anchor is served | measured | stock Gufo 0.41.0, Q4: `layers:[20]` returns 400 `invalid_request` "per-layer readout needs a Gufo host with hidden-state layer selection (gufo-org/gufo PR #2001); this host serves layer 63 only"; 8 anchor-only requests over every position answered (193 rows, top-1 agreement with the bf16 model 0.9637) (`evidence/all-20261213T025956Z/q4-stock`) |
| The provider builds, installs into an empty store with the stock SDK and with the patched SDK, and is listed available by `gufo diagnose` | measured | clean-clone SDK installs of `c97048d`; those stores served every device step (`evidence/all-20261213T025956Z/*/diagnose-extensions.json`) |
| The provider creates the base runner, the lens, the head and the device readout and answers a request | measured | Q8 and Q4 on the patched host, Q4 on the stock host (`evidence/all-20261213T025956Z/`) |
| `gufo serve decision` and `gufo decide` serve it | measured | `gufo serve decision --model <gguf> --lens <pt>`: 8 requests per model, all 200; `gufo decide --jsonl`: `info` plus one lens request from one load (`evidence/all-20261213T025956Z/*/serve.log`, `*/decide.out`) |

## Parity gates

| Gate | What | Label |
| --- | --- | --- |
| G0 | CPU: real `.pt` parses, scalar readout equals numpy, token ids equal HF, contract golden | cpu-tested (above) |
| G1 | device readout fed the reference activations vs the reference readout | measured, passes (top-1 1.0000, Jaccard 0.99999, 2.2e-5 nat) |
| G2 | host residuals (Q8, Q4) vs bf16, mean cosine per layer | not run: the capture stopped before any GPU work; fixed, rerun queued |
| G3 | the shipped serve path vs the reference readout (layers 16 to 62), anchor top-1 | measured, passes. Q8: top-1 0.9786, Jaccard 0.9676, anchor 0.9845 (gates 0.85, 0.70, 0.95). Q4: 0.9355, 0.9045, anchor 0.9637 (Q4 gate 0.75, 0.60) |
| host | `text_hidden_states_test`: `[63]` equals the stock result bit for bit | measured, passes |

## Known limits

- The lens was fitted on bf16 text positions with 128-token raw WikiText prompts. Chat-templated input, vision positions and
  quantized activations are outside what the lens card tested; the drift is measured by G2 and G3, not assumed away.
- The reference covers 8 prompts of at most 32 tokens (193 positions), not a corpus.
- At most 512 tokens per request, `layers x positions <= 16384`, calls serialized.
- On stock Gufo only the anchor layer is served ([README](../README.md)).
- Speed figures in [HARDWARE.md](HARDWARE.md) were measured while the shared host's CPU lane was busy.
- Q4 drifts further from the bf16 reference than Q8 (G3 top-1 0.936 against 0.979 over layers 16 to 62); Q8 is the default model.

## What was not run

Gate G2 (above); a corpus-scale evaluation (the reference is 8 short prompts); `messages` input against a reference; a prompt near the 512-token
limit on the device; a clean speed run with the CPU lane idle; the `gufo model install` route; the `split_activations=false`
speed option; any NPU execution (none is intended: this extension is GPU only).

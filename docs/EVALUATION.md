# Evaluation: reference, fixtures and gates

Semantics (hook point, orientation, norm, eps, anchor) are in `docs/LENS-SEMANTICS.md`; read it first.

## Reference

- Model: `Qwen/Qwen3.8-27B` @ `37561816e66b5b9153b1b64c10968c18c1e6f4a0` (Library id `gufoext-qwen38-27b-bf16`), loaded with
  `AutoModelForImageTextToText`, bfloat16, `low_cpu_mem_usage=True`, on the CPU, text input only, `output_hidden_states=True`,
  `local_files_only=True`, no network, `python3 -I`. Lens: `Qwen3.8-27B_jacobian_lens.pt` (`torch.load(..., weights_only=True)`).
- Environment: the compute-host venv `/var/tmp/extension-tests/venv/python` (torch 2.14.1, transformers 5.17.0, numpy 2.5.3; the
  gemmascope, guard and embedding captures used it). transformers 5.17.0 loads `model_type: qwen3_5`; the lens was fitted
  on 5.10.1. The exact versions are in `MANIFEST.json`.
- Tool: `tools/reference/capture.py` (stages `forward` and `readout`, see its docstring), run by the kit payload
  `tools/reference/kit_payload.sh` (installed as `gpu-kit/payloads/qwen38-lens-ref.sh`, `# lane: cpu`).
- Prompts: `tests/fixtures/prompts.json`, 8 prompts of at most 32 tokens (4 WikiText-style, 2 code, 1 French, 1 ChatML),
  with HF token ids, raw text (no BOS, no template) exactly as the lens was fitted. Made by `tools/reference/make_prompts.py`.
- Hidden states are captured with forward hooks on all 64 decoder blocks, as jlens does. `hidden_states[64]` of
  transformers is post-norm and is not used; the capture checks `hook[l] == hidden_states[l+1]` for `l < 63`.

### Kit output directory (compute-host, never `/tmp`)

`/var/tmp/extension-tests/qwen38-jlens/ref/`

| file | content |
|---|---|
| `h_fp32/<prompt id>.npy` | float32 `[token][layer 0..63][5120]`, block output (layer 63 pre-norm) |
| `final_logits_top32.json` | the model's own bf16 logits, top-32 ids, logits, logprobs at every position |
| `reference_readout.jsonl` / `.json` | per (prompt, position) unit: layers 0..62 (lens) and 63 (anchor), top-32 ids, logits, logprobs, fp32 |
| `MANIFEST.json` | sha256 and size of every file, versions, coverage, orientation self-check |

Readout per row: `y = J_l @ h_l` (fp32 from the fp16 J), RMSNorm with eps 1e-6 and scale `1 + weight`, `z = y @ W_U^T`
(fp32 from the bf16 weight), `logprob = z - logsumexp(z)`; the anchor row uses `y = h_63`.
Kit step output (job log, memory trace) is under `/var/tmp/extension-tests/gpu-kit/out/qwen38-lens-ref-<utc>/`.

### Coverage of the reference readout (deviation, see the plan's Deviations section)

A full fp32 readout of every (prompt, position, layer) is about 3e16 flops (about 12.6k rows x 248,320 x 5,120 x 2), hours on
the CPU, and does not fit the 40-minute lane. `h_fp32` and `final_logits_top32.json` cover **every** position. The readout is
computed unit by unit, a unit being one (prompt, position) with all 63 source layers plus the anchor, in the priority order:
the last position of every prompt first, then the middle, quarter and three-quarter positions, then the rest, under a time
budget (`--readout-budget-s`). `MANIFEST.json` `readout.units_done / units_total` says how far it got; `reference_readout.jsonl`
is append-only and the stage is resumable (`STAGE=readout` payload run, or a second kit job). `tools/eval/compare.py` only
scores the rows present in both files and prints the counts. G1 therefore covers the units done (always all 64 layers of
each).

### Orientation self-check

At layer 62 on the units done: the fraction whose top-1 under `J @ h` and under `J.T @ h` equals the model's own final top-1,
plus, over all positions, the mean cosine of `J @ h_62` and `J.T @ h_62` with `h_63`. Both are in `MANIFEST.json`
(`orientation_check`, `orientation_cosine_all_positions`). The documented orientation is `J @ h`, which is what jlens does
(`lens.py:143` `residual @ J.T`). The result is written into the section "Measured" below once the capture ran.

## Gates (plan section 1.8; proposals, a relaxed gate is reported with the measured numbers and the gate used)

Run `tools/eval/compare.py` (`python3 -I`), which prints JSON for all layers and layers 16..62:

    python3 -I tools/eval/compare.py --ref <kit ref dir or tests/fixtures> --readout <responses> [--acts <dir>]

| gate | device | what | threshold |
|---|---|---|---|
| G0 | CPU | real `.pt` parses to 63 x (5120, 5120) half; scalar readout equals numpy on a d=16 lens within 1e-5; token ids of the 8 prompts equal `prompts.json`; contract golden | exact |
| G1 | GPU | reference `h` fed to the device readout, all 63 layers, the units done: top-1 agreement, mean top-10 Jaccard, mean abs delta logprob of the reference top-1 | >= 0.99, >= 0.97, <= 0.05 nat |
| G2 | GPU | host-captured `h_l` (Q8, then Q4) vs bf16 `h_l`: per-layer mean cosine (`--acts`), all layers reported | Q8 >= 0.98 at every layer |
| G3 | GPU | `gufo serve decision` responses vs reference readout, layers 16..62 (and all reported): top-1, Jaccard; anchor layer 63 top-1 vs the model's own final top-1 | Q8 >= 0.85, >= 0.70, anchor >= 0.95; Q4 as a model id only at >= 0.75, >= 0.60 |
| host | GPU | `text_hidden_states_test`: selecting `[63]` equals the stock result bit for bit; a multi-layer last block equals it | exact |

`compare.py` input forms: the extension's `/v1/systemone` responses (`{"readout":[{"layer","position","top":[{"id","logit","logprob"}]}]}`,
one per prompt id, as a JSON object or JSONL), or the probe's rows with `ids`, `logits`, `logprobs`. G2 takes a directory of
`<prompt id>.npy` float32 `[token][layer][5120]`.

Fixtures: `tests/fixtures/prompts.json`, `tests/fixtures/reference_readout.json` (top-10 of the units done, a few MB at most)
and `tests/fixtures/final_top1.json` (the model's top-1 at every position), written from the capture output by
`tools/reference/make_fixtures.py`.

## Dry test

`tools/reference/make_tiny.py` builds a tiny random `qwen3_5` model (d=64, 4 layers, vocab 512) with a fake lens; `capture.py`
runs on it under `ref.lock` (MemoryMax=16G) and `make_tiny.py --check` verifies that the readout equals the same
computation done with the model's own norm and `lm_head` modules in float32.

## Measured

(filled in after the capture)

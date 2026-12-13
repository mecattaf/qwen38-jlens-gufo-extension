# Evaluation: reference, fixtures and gates

Semantics (hook point, orientation, norm, eps, anchor) are in `docs/LENS-SEMANTICS.md`; read it first.

## Reference

- Model: `Qwen/Qwen3.8-27B` @ `37561816e66b5b9153b1b64c10968c18c1e6f4a0` (Library id `gufoext-qwen38-27b-bf16`), loaded with
  `AutoModelForImageTextToText`, bfloat16, `low_cpu_mem_usage=True`, on the CPU, text input only, `output_hidden_states=True`,
  `local_files_only=True`, no network, `python3 -I`. Lens: `Qwen3.8-27B_jacobian_lens.pt` (`torch.load(..., weights_only=True)`).
- Environment: the GPU host venv `/var/tmp/extension-tests/venv/python` (torch 2.14.1, transformers 5.17.0, numpy 2.5.3; the
  gemmascope, guard and embedding captures used it). transformers 5.17.0 loads `model_type: qwen3_5`; the lens was fitted
  on 5.10.1. The exact versions are in `MANIFEST.json`.
- Tool: `tools/reference/capture.py` (stages `forward` and `readout`, see its docstring), run by the kit payload
  `tools/reference/kit_payload.sh` (installed as `gpu-kit/payloads/qwen38-lens-ref.sh`, `# lane: cpu`).
- Prompts: `tests/fixtures/prompts.json`, 8 prompts of at most 32 tokens (4 WikiText-style, 2 code, 1 French, 1 ChatML),
  with HF token ids, raw text (no BOS, no template) exactly as the lens was fitted. Made by `tools/reference/make_prompts.py`.
- Hidden states are captured with forward hooks on all 64 decoder blocks, as jlens does. `hidden_states[64]` of
  transformers is post-norm and is not used; the capture checks `hook[l] == hidden_states[l+1]` for `l < 63`.

### Kit output directory (GPU host, never `/tmp`)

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

### Coverage of the reference readout

Complete: all 8 prompts, every position (193 units, each with all 63 source layers plus the anchor row). The tool is built
to degrade under a time budget (`--readout-budget-s`: units in priority order, last position of every prompt first,
append-only `reference_readout.jsonl`, resumable with `STAGE=readout`), because the plan estimated hours of CPU time; the
measured cost was 0.3 s per unit (65 rows x 248,320 x 5,120 fp32 GEMM), 122 s for all 193. `MANIFEST.json`
`readout.units_done / units_total` says whether a run was complete. `tools/eval/compare.py` only scores rows present in both
files and prints the counts.

### Orientation self-check

At layer 62 on the units done: the fraction whose top-1 under `J @ h` and under `J.T @ h` equals the model's own final top-1,
plus, over all positions, the mean cosine of `J @ h_62` and `J.T @ h_62` with `h_63`. Both are in `MANIFEST.json`
(`orientation_check`, `orientation_cosine_all_positions`). The documented orientation is `J @ h`, which is what jlens does
(`lens.py:143` `residual @ J.T`). The measured result is in "Measured" below.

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

Kit job `qwen38-lens-ref`, cpu lane, 2026-12-13 (kit out dir `/var/tmp/extension-tests/gpu-kit/out/qwen38-lens-ref-20261213T004523Z/`,
capture log inside; data in `/var/tmp/extension-tests/qwen38-jlens/ref/`). torch 2.14.1, transformers 5.17.0, python 3.13.16,
24 threads, peak RSS 48.5 GiB. Model load 2.5 min; the first forward 597 s (page-in of the checkpoint over NFS), later prompts
3 s each; readout 122 s for 193 units. `causal_conv1d` and `flash-linear-attention` are not installed, so transformers used
its reference PyTorch paths for the Gated DeltaNet layers (correct, slower).

- Hooks equal `hidden_states[l+1]` for l = 0..62 exactly (max abs difference 0.0); `hidden_states[64]` equals the final
  norm of block 63's output exactly (it is post-norm; the capture uses the hook for h_63).
- Orientation, layer 62, 193 positions: the top-1 of `J @ h_62` equals the model's own final top-1 at **0.746** of positions,
  `J.T @ h_62` at **0.290**. Mean cosine with `h_63`: `J @ h_62` 0.877, `J.T @ h_62` 0.268. The documented orientation `J @ h`
  (the one jlens uses) is the one that agrees.
- Anchor row (layer 63, `y = h_63`, fp32 readout) top-1 equals the model's own bf16 final top-1 at 0.979 of positions (the
  difference is bf16 versus fp32 head arithmetic; a G3 anchor gate of 0.95 against the model's own logits is therefore
  reachable but not slack-free).
- Fixture sizes: `reference_readout.json` (top-10) 3.1 MB. The full-size files stay on the GPU host (`reference_readout.json` 19 MB).

## Measured on the device (2026-12-13, gfx1151)

Kit jobs and their copied files: [evidence/](evidence/). All gates used the thresholds above; none was relaxed.

| Gate | Run | Rows | Result | Verdict |
|---|---|---|---|---|
| G1 | `qwen38-lens-small-20261213T022023Z`, `jlens_readout_probe`, head from the Q8 GGUF | 12,159 lens rows + 193 anchor rows | top-1 1.0000, mean top-10 Jaccard 0.99999, mean abs delta logprob 2.2e-5 nat; anchor row equals the fp32 reference anchor row at 1.0000 | passes |
| G3, Q8 | `qwen38-lens-all-20261213T025956Z/q8-hs`, `gufo serve decision`, raw text input | 9,071 (layers 16 to 62); 12,159 (all) | layers 16 to 62: top-1 0.9786, Jaccard 0.9676, abs delta logprob 0.025; all layers: 0.9768, 0.9664, 0.027; worst layer top-1 0.948 (layers 15 and 50); anchor against the model's own bf16 top-1 0.9845 | passes (0.85, 0.70, 0.95) |
| G3, Q4 | same job, `q4-hs` | same | layers 16 to 62: top-1 0.9355, Jaccard 0.9045, 0.088; all layers 0.9284, 0.9008; worst layer top-1 0.870 (layers 1 and 15); anchor 0.9637 | passes the Q4 model-id gate (0.75, 0.60) |
| G2 | `qwen38-lens-g2-20261213T043145Z`, `tools/host/qwen_hidden_states_dump.cpp` in the patched host tree | 193 positions x 64 layers, Q8 and Q4 | lowest per-layer mean cosine: Q8 0.99978 (layer 60), Q4 0.99651 (layer 59). Earlier attempt `...034252Z` stopped before any GPU work ([STATUS](STATUS.md), "Gate G2") | passes (0.98) |
| host | `qwen38-lens-host-test-20261213T022347Z` | n/a | `[63]` and the last block of a 7-layer request bit-identical to the default; chunked order kept | passes |

On the stock host (Q4), the anchor agrees with the bf16 model's top-1 at 0.9637, the same figure as on the patched host,
because both read the same default encoding. Even the fp32 reference anchor row (bf16 activations, fp32 head) agrees with the
bf16 model's own logits at only 0.979: near-ties are decided by head arithmetic. So the anchor gate measures that noise as
well as quantization drift.

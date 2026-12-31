# Qwen3.8-27B Jacobian lens benchmarks (qwen38_jlens 0.1.4)

The registry benchmark of `qwen38_jlens` 0.1.4 for the model
`qwen38-27b-jlens-q4`: Gufo's `model-bench` (`tools/bench/model-bench.py`) over
HTTP (`/v1/systemone`), on one Strix Halo (gfx1151) host. The results are in
[benchmarks.json](benchmarks.json) and the configuration in
[artifacts/bench.json](artifacts/bench.json). **Only the Q4 model was measured;
`qwen38-27b-jlens-q8` was not.**

- **Gufo:** v0.46.0 (`bfb658d4fc406042e2bac270613df935a41678f9`), built with
  Nix with this extension as a module. The host change that selects layers is
  in this Gufo: `{"op":"info"}` reports `layer_select: true`.
- **Extension:** `qwen38_jlens=0.1.4@05de78dfd4f2272e57169932b78901285d7d8de5`.
  The release commit differs from it only in the benchmarks files,
  `artifacts/bench.json` and this Markdown.
- **Host:** AMD Ryzen AI MAX+ 395 with Radeon 8060S (gfx1151, 40 CUs), 125 GiB
  LPDDR5X unified memory, Linux 7.4.0, ROCm 10.1.0.
- **Files:** `Qwen3.8-27B-UD-Q4_K_XL.gguf` and `Qwen3.8-27B_jacobian_lens.pt`
  of `models.lock.json`, installed with `gufo model install
  qwen38-27b-jlens-q4`. The server ran with its default options (`gufo serve
  decision --model <GGUF>`; the lens is found beside it): context 8,192 tokens.
- **Date:** all tables ran on 2026-12-31, one at a time, with no other Gufo or
  llama.cpp server running and no model download in progress. The host also
  ran other jobs on the CPU.

## What was measured

The model has no `noul`, `choice` or `score` questions, so Gufo's canonical decision requests could not be timed. The requests below (suite `ops`) are the model's own
`lens` requests ([docs/CONTRACT.md](CONTRACT.md)), written by `model-bench`'s
decision table runner with a different request body:

| Row | Request |
| --- | --- |
| `last-4-layers` | `{"op":"lens","text":<ticket>,"layers":[16,31,47,63],"positions":"last","top_k":10}` |
| `all-layers-last` | `"layers":"all"` (64 layers), `"positions":"last"` |
| `all-layers-all-positions` | `"layers":"all"`, `"positions":"all"` |

`<ticket>` is the invented support ticket of `model-bench`'s decision inputs,
cut to the given number of words, with a ticket number at the start that
differs in every request. Each row is one request at a time, median of 10 after
1 warm-up. The answer carries no `usage`, so `Input tokens per second` is the
number of tokens in the answer's `tokens` list over the request time. The rows
returned are 4, 64, 2,624 (41 tokens) and 9,408 (147 tokens) per request, with
the lens limit at 16,384 rows.

<!-- bench:ops -->
| Workload | Words per input | Median request (ms) | Input throughput (tok/s) |
| --- | ---: | ---: | ---: |
| last-4-layers | 32 | 246.28 | 166 |
| last-4-layers | 256 | 811.89 | 352 |
| all-layers-last | 32 | 2,296.53 | 18 |
| all-layers-last | 256 | 9,533.07 | 30 |
| all-layers-all-positions | 32 | 3,055.55 | 13 |
| all-layers-all-positions | 128 | 7,890.68 | 19 |
<!-- /bench -->

## Declined requests

Gufo's canonical decision requests (a ticket text with `noul`, `choice` and `score` questions, a picture, a recording) and the six standard examples are declined: the server refuses each with HTTP 400 (`the request needs "op": "info" or "lens"`), which the driver checked by sending every request once. They are not timed. The reason is stored with each point and in `samples/samples.json`.

<!-- bench:requests -->
| Workload | Words per input | Questions per request | Median request (ms) | Decisions (decisions/s) | Input throughput (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| text | 32 | 1 | N/A | N/A | N/A |
| text | 512 | 1 | N/A | N/A | N/A |
| text | 4,096 | 1 | N/A | N/A | N/A |
| text | 512 | 16 | N/A | N/A | N/A |
| image | 32 | 1 | N/A | N/A | N/A |
| audio | 32 | 1 | N/A | N/A | N/A |
<!-- /bench -->

Loading is cold: the file cache was dropped before the launch, and readiness is
HTTP 200 on `/ready`, which the server answers once the model is loaded.

<!-- bench:loading -->
| Variant | Ready (s) |
| --- | ---: |
| UD-Q4_K_XL GGUF with the jacobian lens | 5.14 |
<!-- /bench -->

Memory is the device-global peak of the server over three requests of the
row's shape (`all-layers-last` with 256 words, `all-layers-all-positions` with
128 words), minus the use before the server started.

<!-- bench:memory -->
| Workload | Peak device memory (GiB) |
| --- | ---: |
| all-layers-last | 28.77 |
| all-layers-all-positions | 28.94 |
<!-- /bench -->

## What was not measured

- **The Q8 model** (`qwen38-27b-jlens-q8`).
- **Canonical decision cells and standard examples:** declined (see above), not measured.
- **Other requests:** `messages` or `tokens` input, other layer sets, a prompt
  near the 512-token limit, concurrency (Gufo serializes the calls of a decision
  model), and any run with another `--context`.
- **Quality:** no accuracy is reported here; see [QUALITY.md](QUALITY.md) and
  [EVALUATION.md](EVALUATION.md).

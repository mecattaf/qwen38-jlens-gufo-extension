# qwen38-jlens-gufo-extension

A Gufo extension that reads the Qwen3.8-27B residual stream through a published **jacobian lens**: for each chosen
layer and token position it returns the top-k next-token predictions that layer's activation implies, so you can watch the
model's answer form layer by layer. The lens is `eyes-ml/Qwen3.8-27B_jacobian-lens` (63 matrices, one per source layer 0 to
62); the base model is `Qwen/Qwen3.8-27B` as the unsloth GGUF that Gufo's own Qwen runner already serves.
Capability `decision`, provider `qwen38-jlens`, model id `qwen3.8-27b-jlens`, served at `POST /v1/systemone`.

GPU only (HIP, gfx1151). There is no CPU provider; the scalar readout in `src/jlens/readout_ref.cpp` exists for tests.

## Gufo requirement for 0.1.4

The manifest declares API 0.3.111 or later; later 0.3 Gufo revisions accept it. Release 0.1.4 was built and benchmarked on Gufo v0.46.0 (API 0.3.154). [Layer selection](https://github.com/gufo-org/gufo/pull/2001)
has merged. The decision provider uses `gguf:qwen27-jlens` and delegates the actual GGUF probe to the host
Qwen text provider. The file format and the `qwen` dependency are unchanged.

The reader now caps nesting depth and node allocations and checks head dimensions before multiplication.
The GPU measurements below are from 0.1.0 on the v0.41.0-hidden-layers branch. The historical unpatched
v0.41.0 host could only read the anchor layer. See [the test history](docs/STATUS.md).

One request for all 64 layers costs 13 prefill passes on the host change as written (one pass taps at most 5 layers); see
[docs/HARDWARE.md](docs/HARDWARE.md).

## Install and run

```sh
gufo extension install https://github.com/mecattaf/qwen38-jlens-gufo-extension@v0.1.4
gufo model install qwen38-27b-jlens-q8      # UD-Q8_K_XL GGUF (31.5 GB) and the lens (3.3 GB); or qwen38-27b-jlens-q4
gufo serve decision --model <Qwen3.8-27B-UD-Q8_K_XL.gguf> --lens <Qwen3.8-27B_jacobian_lens.pt>
curl http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' \
  -d '{"op":"lens","text":"The Amazon River in South America is","layers":[30,45,62,63],"positions":"last","top_k":5}'
```

`--lens` defaults to `Qwen3.8-27B_jacobian_lens.pt` beside the model directory. One request without a server:
`gufo decide --model <gguf> --lens <pt> --request request.json`.

Build requirements: a Gufo SDK (API 0.3.111 or later) and the ROCm HIP toolchain for gfx1151, as for any Gufo HIP extension.
Developing and testing: [docs/RECIPES.md](docs/RECIPES.md).

## Contract (`qwen38_jlens/1`)

| Request | Answer |
| --- | --- |
| `{"op":"info"}` | lens metadata (`d_model`, `source_layers`, `n_prompts`), `anchor_layer`, base file and quantization, unembedding type, `layer_select`, limits, defaults |
| `{"op":"lens", <text \| messages \| tokens>, "layers": [..] \| "all", "positions": "last" \| "all" \| [..], "top_k": 10}` | tokens, and one row per (layer, position), layer-major: `{layer, position, top:[{id, token, logit, logprob}]}` |

`text` is tokenized raw (no chat template), as the lens was fitted; `messages` uses the public Qwen ChatML template.
Limits: 512 tokens, `layers x positions <= 16384`, `top_k <= 64`. Layer 63 is read out with the identity matrix. Calls are
serialized; there is no streaming. Full contract: [docs/CONTRACT.md](docs/CONTRACT.md). What the readout computes
(hook point, orientation, norm, epsilon, anchor): [docs/LENS-SEMANTICS.md](docs/LENS-SEMANTICS.md).

## Gufo compatibility

The manifest declares API `>= 0.3.111` with no upper bound, so later 0.3 Gufo revisions accept it. The provider uses experimental headers, which Gufo may change; if a later revision breaks the build, a later release fixes it.

| Header | Used for | File |
| --- | --- | --- |
| `<gufo/ext/experimental/ggml_dequant.hpp>` | dequantizing the GGUF unembedding (Q6_K, Q8_0, ...) to binary16 | `src/qwen38/head_gguf.cpp` |

No promised equivalent exists in Gufo v0.41.0. The extension reads the GGUF with the public `gguf_reader.hpp` and runs the base
model through the public text API (`<gufo/ext/text.hpp>`).

## Quality

[docs/QUALITY.md](docs/QUALITY.md) labels every claim written, compiled, cpu-tested, measured or assumed. Measured on gfx1151
against a bf16 Hugging Face reference: 8 prompts, 193 positions, every layer ([docs/EVALUATION.md](docs/EVALUATION.md)).

| Gate | Q8 (default) | Q4 | Threshold |
| --- | --- | --- | --- |
| G1, lens math on the device (reference activations) | top-1 1.0000, Jaccard 0.99999 | (same readout) | 0.99, 0.97 |
| G3, `gufo serve decision` end to end, layers 16 to 62 | top-1 0.979, top-10 Jaccard 0.968 | 0.936, 0.905 | Q8 0.85, 0.70; Q4 0.75, 0.60 |
| G3, anchor layer 63 against the model's own top-1 | 0.984 | 0.964 | 0.95 (Q8) |
| G2, host activations against bf16, lowest per-layer mean cosine | 0.99978 | 0.99651 | Q8 0.98 at every layer |

One request for every layer and position of a 30-token prompt takes about 3 s on Q8. GTT peaks at 38.8 GB on Q8 and 25.0 GB
on Q4 ([docs/HARDWARE.md](docs/HARDWARE.md)).

## How it works

The extension creates Gufo's own Qwen3.8-27B text runner in process (`FindTextProvider` / `ProbeTextProvider`) and reads
residuals through `TextModelRunner::EncodeHiddenStates`; no model code is copied. The readout is `y = J_l h`, an RMSNorm with
the model's own final norm, then the model's own unembedding (taken from the GGUF, binary16 on the device), then top-k. The
device readout splits activations into two binary16 halves so the math does not lose the low bits. Donors and credits are in
[NOTICE](NOTICE) and [UPSTREAM.md](UPSTREAM.md).

## Licences

Extension code: Apache-2.0 ([LICENSE](LICENSE)). Gufo (MIT), the gemma4 and gemmascope extensions (MIT, for the half-weight GEMM
and layout) and pplx-decider (MIT) are credited in NOTICE with their texts under `LICENSES/`. The lens weights
(`eyes-ml/Qwen3.8-27B_jacobian-lens`) and the base model (`Qwen/Qwen3.8-27B`, unsloth GGUF) are Apache-2.0; neither is
re-hosted, and `models.lock.json` pins revisions, sizes and sha256.

# The `qwen38_jlens/1` contract (`/v1/systemone`)

Served by `gufo serve decision --model <GGUF> --lens <lens.pt>` (POST `/v1/systemone`, body is the request object) and by
`gufo decide ... --request <file>`. Provider `qwen38-jlens`, model id `qwen3.8-27b-jlens`. Written by `src/qwen38/decider.cpp`;
the CPU test `qwen38_jlens.qwen_decider` checks the answers against a double-precision oracle and rejects about 28 malformed
requests (label: cpu-tested, with a fake activation source). Calls are serialized by the host. No streaming.

Unknown request fields are rejected.

## `{"op":"info"}`

```json
{"op":"info","extension":"qwen38_jlens","model_id":"qwen3.8-27b-jlens",
 "base":{"file":"Qwen3.8-27B-UD-Q8_K_XL.gguf","quantization":"...","unembed_type":"Q6_K","provider":"qwen27-q4",
         "layers":64,"width":5120,"vocab":248320},
 "lens":{"file":"Qwen3.8-27B_jacobian_lens.pt","d_model":5120,"n_prompts":1000,"source_layers":[0,1,"...",62]},
 "anchor_layer":63,"layer_select":true,
 "limits":{"max_tokens":512,"max_rows":16384,"max_top_k":64},
 "defaults":{"layers":[0,"...",63],"positions":"last","top_k":10}}
```

`layer_select` is `false` on a stock host; `host_change` then names the missing Gufo change, and the defaults list the anchor
only. The `contract` string `jlens/1` of `src/jlens/contract.*` is the base-agnostic form of the same bodies (golden files in
`tests/golden/`); the provider's decider writes the `qwen38_jlens` form above.

## `{"op":"lens", ...}`

| Field | Meaning |
| --- | --- |
| `text` or `messages` or `tokens` | exactly one. `text`: raw string, tokenized without a template and without added special tokens (control spellings such as `<\|im_start\|>` are parsed). `messages`: `[{"role","content"}]` through the public Qwen ChatML template; `add_generation_prompt` (default true) and `enable_thinking` (default true) are accepted with `messages` only. `tokens`: token ids. |
| `layers` | `"all"` (every lens layer plus the anchor), or a non-empty array of layer numbers, each a lens layer (0 to 62) or the anchor 63; sorted, no repeats. Default: every lens layer plus the anchor on a layer-selecting host; `[63]` on a stock host. A stock host rejects any other layer with `invalid_argument` (the text names the host change). |
| `positions` | `"last"` (default), `"all"`, or an array of token positions |
| `top_k` | 1 to 64, default 10 |

Limits, checked before any device work: at most 512 tokens, `layers x positions <= 16384`, `top_k <= 64`. A non-finite value
from the readout is an error, not a number.

Answer:

```json
{"op":"lens","tokens":[{"id":760,"text":"The"}],"anchor_layer":63,"layers":[30,63],"positions":[0],"top_k":5,
 "readout":[{"layer":30,"position":0,"top":[{"id":13,"token":".","logit":12.3,"logprob":-1.2}]}]}
```

Rows are ordered layer-major (the order of `layers`), then `positions`. `logprob = logit - logsumexp(all logits)` over the full
248,320-token vocabulary. Layer 63 is read out with the identity matrix (the residual of the last decoder layer, before the
final norm), so its row is the model's own next-token distribution through this head path.

Readout per row, in this order: `y = J_l h` (anchor: `y = h`); `y = y * rsqrt(mean(y^2) + eps) * norm_weight`;
`y *= output_scale` (1 for Qwen3.8-27B); `z = W_U y`; softcap only if set (off for Qwen3.8-27B); `logprob = z - logsumexp(z)`.
`norm_weight` is the GGUF `output_norm.weight`, which already contains the `+1` of the checkpoint's `1 + weight` norm.
Details and sources: [LENS-SEMANTICS.md](LENS-SEMANTICS.md).

## Errors

`invalid_argument` for any malformed or over-limit request, an unknown field, a layer the lens lacks, or (stock host) a source
layer. `runtime_error` for a runner or readout failure. Both reach the client as the host's decision error.

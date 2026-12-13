# Lens semantics (answers to the open questions of plan section 1.1)

Sources read 2026-12-13 (all Apache-2.0, followed not copied):

- NP = Neuronpedia adaptation, `hijohnnylin/neuronpedia` @ `7724688596eb734a0662f911bf183151a5c66b2f`, directory
  `utils/neuronpedia-utils/neuronpedia_utils/jlens/` (the fitter named on the lens card).
- AC = `anthropics/jacobian-lens` @ `581d398613e5602a5af361e1c34d3a92ea82ba8e` (HEAD when read), `jlens/`.
  `lens.py` differs from NP only in `apply` (multi-position) and `from_pretrained`; `transport`, `hf.py` unembed are the same.
- Transformers 5.17.0 `models/qwen3_5/modeling_qwen3_5.py` (the version on the reference host; the lens was fitted on 5.10.1).

Line numbers refer to those files.

## 1. Which activation is source layer l

`h_l` is the **output of decoder block `l`** (the residual stream after block l's attention/linear-attention and MLP
residual adds), taken with a forward hook on `layers[l]`.

- NP `jlens/hooks.py:65-75`: the hook stores `output` (or `output[0]` if a tuple) of `blocks[index]`.
- NP `jlens/hooks.py:78-80`: hooks are registered on `self._blocks[index]` for each requested index.
- NP `jlens/lens.py:175-181` (AC `lens.py:195-201`): `record_at = sorted(set(layers) | {final_layer})`, then
  `ActivationRecorder(model.layers, at=record_at)`.
- NP `jlens/fitting.py:176-177, 185-186`: the fit hooks `[*source_layers, target_layer]` the same way.

So `h_l` equals transformers `hidden_states[l+1]` for `l = 0..62` (`hidden_states[0]` is the embedding output and is never a
source). **Trap at the anchor:** transformers 5.17 `capture_outputs` ties the last entry, `hidden_states[64]`, to
`last_hidden_state`, which is **after the final RMSNorm** (`modeling_qwen3_5.py:1302`; `utils/output_capturing.py:243-244`,
`tie_last_hidden_states=True`). The jlens code hooks block 63's output, which is the **pre-norm** residual. Anything
that uses `hidden_states[64]` as `h_63` applies the norm twice. The capture here uses forward hooks on all 64 blocks (as jlens
does) and cross-checks `hooks[l] == hidden_states[l+1]` for `l < 63`.

Index convention for this project: source layers are 0..62 (63 matrices, `lens["source_layers"]`); layer 63 is the anchor.
In the host-side `[token][layer][width]` capture, "layer l" means block l's output as above, FFN residual add included
(plan section 1.2, executor tap after the FFN residual add).

## 2. Product orientation

`lens_l(h) = unembed(J_l @ h)`, with `J_l` as stored in the `.pt` (row i of J = d target_i / d source).

- NP `jlens/lens.py:8` docstring: `lens_l(h) = unembed(J_l @ h)`.
- NP `jlens/lens.py:120-131` `transport`: `return residual @ J_bar.T`, with `residual` shaped `[..., d_model]` (AC `lens.py:143`).
  `h @ J.T` for a row vector `h` is `J @ h` as a column vector. `J[i, j]` multiplies `h[j]` into output `i`.
- NP `jlens/fitting.py:176-230`: row `dim_start + b` of `J_l` is the gradient of target dim `dim_start + b` w.r.t. the
  source residual (one-hot cotangent on the target, `autograd.grad` w.r.t. the source). That is `J[i, :] = d t_i / d s`,
  so `t = J s`. Consistent with `transport`.

In numpy with the stored `[5120][5120]` row-major fp16 array `J`: `y = J.astype(f32) @ h` (equivalently `h @ J.T`).
`J.T @ h` is the wrong orientation. `tools/reference/capture.py` measures both at layer 62 and records the agreement in
`MANIFEST.json` (`orientation_check`); only the documented one is expected to agree with the model's top-1.

## 3. Final norm and lm_head

- NP `jlens/hf.py:250-256` (AC `hf.py:166-173`) `unembed(residual)`: `logits = lm_head(final_norm(residual.to(lm_head.dtype)))`,
  then, only if `config.final_logit_softcapping` is set (`hf.py:217`), `cap * tanh(logits / cap)`. Qwen3.8-27B has no softcap
  and no output multiplier.
- NP `jlens/lens.py:183-188`: the residual is cast to float32, transported with `J` (fp32 copy of the fp16 file,
  `lens.py:49`), then handed to `unembed`, which casts it to the lm_head dtype (bf16 in the fit) before the norm.
- `final_norm` = `model.language_model.norm` (layout `model.language_model`, NP `hf.py:135-137`), a `Qwen3_5RMSNorm`
  (`modeling_qwen3_5.py:841-855`): `x_f32 * rsqrt(mean(x_f32^2, -1) + eps) * (1 + weight_f32)`, result cast back to the input
  dtype. **The scale is `1 + weight`, not `weight`**; the stored weight is a zero-centred delta. The GGUF converter has folded the 1 into the
  tensor: on the Q4 file `output_norm.weight` equals `1 + model.language_model.norm.weight` of the bf16 checkpoint exactly
  (5120 values, max abs difference 0; measured by qwen-source). `HeadSpec.norm_weight` therefore takes the GGUF tensor
  as is, and `readout_ref` and `readout_hip` multiply by it without adding 1.
- `lm_head` = `model.lm_head`, untied (`tie_word_embeddings: false`), bias-free, `[248320, 5120]`; `logits = y @ W_U.T`.
- No `output_scale`, no softcap (the readout fields exist in `HeadSpec` for Muse-Glimmer only).

Reference readout used here (fp32, differs from the jlens bf16 unembed in rounding only): `y = J_l @ h_l` (fp32 from fp16 J);
`y = y * rsqrt(mean(y^2) + eps) * (1 + w)`; `z = y @ W_U^T`; `logprob = z - logsumexp(z)`. The anchor row uses `y = h_63`.

## 4. Norm epsilon

`eps = 1e-6`: `text_config.rms_norm_eps` default in `configuration_qwen3_5.py:91` and the value in
`Qwen/Qwen3.8-27B/config.json` @ `37561816e66b5b9153b1b64c10968c18c1e6f4a0`. The model's `Qwen3_5RMSNorm` takes it from the
config (`modeling_qwen3_5.py:842`). `capture.py` reads it off the loaded module and records it in the manifest.

## 5. Anchor layer

The anchor (fit target) is the **final block, L63 = `n_layers - 1`**, pre-norm output:
NP `jlens/fitting.py:155-158` (`target_layer = n_layers - 1` default; `max(source_layers) < target_layer` is enforced) and
`fitting.py:279-290`; NP `fit_lens.py` passes `--target_layer` default none, so the card's "target L63" holds. The lens
file therefore holds `J_0..J_62` that map block-l residuals to the L63 basis; `J_63` is not stored and is the identity.
In `Apply` the "model logits" are `unembed(h_63)` (NP `lens.py:190-191`; AC `lens.py:215`).

## 6. Other facts relevant to the readout

- Prompts are raw text with no chat template and no BOS: `tokenizer_config.json` has `bos_token: null`, `add_bos_token: false`
  (the `force_bos` switch in NP `hf.py:105-111` is a no-op without a BOS id). Fit prompts were ~2000-char WikiText chunks
  truncated to 128 tokens (`encode(max_length=...)`, NP `hf.py:243-245`).
- The fit ran in bf16 with gradients; `J` was averaged over valid positions and prompts, stored fp16 (`lens.py:61-71`).
- Forward is `self._text_module(input_ids=..., use_cache=False)` (NP `hf.py:247-248`): text decoder only, no vision tower.

## 6. Integration check (integrate package)

Read against the code on `main`: `readout_ref.cpp` and `readout_hip.cpp` compute `y = J h` with `J` row-major
`[out][in]` (the GEMM takes weights `[m][k]` against activations `[row][k]`), skip `J` and copy `h` for the anchor layer,
then `y * rsqrt(mean(y^2) + eps) * norm_weight * output_scale`, then the unembedding, softcap only when set. The source
(`source_host.cpp`) returns block outputs, layer `l` = `hidden_states[l+1]`, and layer 63 before the final norm. The
anchor is `decoder layers - 1`. No code change was needed.

#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""bf16 transformers reference capture for the Qwen3.8-27B Jacobian lens (docs/EVALUATION.md, docs/LENS-SEMANTICS.md).

  python3 -I tools/reference/capture.py --model <Qwen3.8-27B bf16 dir> --lens <Qwen3.8-27B_jacobian_lens.pt> \
      --prompts tests/fixtures/prompts.json --out <dir> [--stage all|forward|readout] [--max-prompts N] \
      [--readout-budget-s S] [--threads N]

Never uses the network: local_files_only, offline env expected, no trust_remote_code. CPU only.

Stage "forward" (needs the whole bf16 model in RAM, about 60 GiB):
  * loads AutoModelForImageTextToText in bfloat16 (low_cpu_mem_usage), text input only, output_hidden_states=True;
  * forward hooks on every decoder block, exactly as jlens' ActivationRecorder (the block-l output = h_l; block 63 is the
    PRE-norm residual; hidden_states[64] of transformers is post-norm and is not used);
  * writes <out>/h_fp32/<prompt>.npy  [token][layer 0..63][d_model] float32, and <out>/final_logits_top32.json
    (the model's own bf16 logits at every position, top-32 ids/logits/logprobs).
Stage "readout" (needs only lm_head + final norm from the safetensors, plus the lens; about 10 GiB):
  * for work units (prompt, position) in a priority order (the last position of every prompt first), computes for
    source layers 0..62 y = J_l h_l (fp32 from the fp16 J), final RMSNorm (eps from config, scale 1 + weight), lm_head
    (fp32 from the bf16 weight), top-32 ids/logits/logprobs; layer 63 (anchor) uses y = h_63. Also J_62^T h_62 for the
    orientation self-check. Stops starting units when --readout-budget-s is spent; units are appended to
    <out>/reference_readout.jsonl and the run can be resumed (done units are skipped).
  * writes <out>/reference_readout.json from the jsonl.
Then MANIFEST.json (sha256 of every output, tool versions, orientation check, coverage).
"""
import argparse
import hashlib
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

TOP_K = 32


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def topk_rows(logits, k=TOP_K):
    """logits [rows, vocab] float32 -> ids, logits, logprobs of the top-k per row (float32 logsumexp)."""
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    vals, ids = torch.topk(logits, k, dim=-1)
    return ids.numpy(), vals.numpy(), (vals - lse).numpy()


def find_text_decoder(model):
    """Same layouts jlens/hf.py tries (NP hf.py:135-142), first that has layers/norm/embed_tokens."""
    for path in ("model.language_model", "model", "language_model"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if all(hasattr(obj, a) for a in ("layers", "norm", "embed_tokens")):
            return obj
    sys.exit("could not locate the text decoder")


def load_prompts(path, max_prompts, max_tokens):
    doc = json.loads(Path(path).read_text())
    prompts = doc["prompts"][:max_prompts] if max_prompts else doc["prompts"]
    out = []
    for p in prompts:
        ids = p["token_ids"][:max_tokens] if max_tokens else p["token_ids"]
        out.append({"id": p["id"], "token_ids": ids})
    return out


def stage_forward(args, out, prompts):
    from transformers import AutoModelForImageTextToText

    t0 = time.time()
    log(f"loading {args.model} bf16 on CPU")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True, trust_remote_code=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    log(f"loaded in {time.time() - t0:.0f} s; model class {type(model).__name__}")
    dec = find_text_decoder(model)
    n_layers = len(dec.layers)
    d_model = model.config.get_text_config().hidden_size
    norm_eps = float(dec.norm.eps)
    log(f"decoder layers={n_layers} d_model={d_model} norm_eps={norm_eps}")

    captured = {}

    def make_hook(i):
        def hook(module, inputs, output):
            captured[i] = (output if torch.is_tensor(output) else output[0]).detach()
        return hook

    handles = [dec.layers[i].register_forward_hook(make_hook(i)) for i in range(n_layers)]
    (out / "h_fp32").mkdir(parents=True, exist_ok=True)
    final = {"top_k": TOP_K, "source": "model logits (bf16 forward, float32 top-k)", "prompts": {}}
    checks = {"hook_vs_hidden_states_max_abs": 0.0, "last_hidden_state_equals_norm_of_block63": None}
    for p in prompts:
        ids = torch.tensor([p["token_ids"]], dtype=torch.long)
        captured.clear()
        t1 = time.time()
        with torch.no_grad():
            res = model(input_ids=ids, output_hidden_states=True, use_cache=False)
        hs = res.hidden_states
        if len(hs) != n_layers + 1:
            sys.exit(f"hidden_states has {len(hs)} entries, expected {n_layers + 1}")
        h = torch.stack([captured[i][0] for i in range(n_layers)], dim=1).float()  # [token, layer, d]
        # hooks equal hidden_states[l+1] for l < n-1 (hidden_states[-1] is post-norm and tied to last_hidden_state)
        for l in range(n_layers - 1):
            d = (captured[l].float() - hs[l + 1].float()).abs().max().item()
            checks["hook_vs_hidden_states_max_abs"] = max(checks["hook_vs_hidden_states_max_abs"], d)
        post = dec.norm(captured[n_layers - 1])
        checks["last_hidden_state_equals_norm_of_block63"] = bool(torch.equal(post, hs[-1]))
        np.save(out / "h_fp32" / f"{p['id']}.npy", h.numpy())
        lg = res.logits[0].float()  # [token, vocab]
        ids_, vals_, lp_ = topk_rows(lg)
        final["prompts"][p["id"]] = {"token_ids": p["token_ids"], "top_ids": ids_.tolist(),
                                     "top_logits": vals_.tolist(), "top_logprobs": lp_.tolist()}
        log(f"{p['id']}: {len(p['token_ids'])} tokens, forward {time.time() - t1:.1f} s, "
            f"h {tuple(h.shape)} finite={bool(torch.isfinite(h).all())}")
    for hd in handles:
        hd.remove()
    (out / "final_logits_top32.json").write_text(json.dumps(final))
    info = {"n_layers": n_layers, "d_model": d_model, "norm_eps": norm_eps,
            "norm_class": type(dec.norm).__name__, "checks": checks,
            "model_class": type(model).__name__, "forward_wall_s": round(time.time() - t0, 1)}
    (out / "forward_info.json").write_text(json.dumps(info, indent=1))
    return info


def read_head(model_dir, d_model):
    """lm_head and final-norm weights straight from the safetensors (no model object)."""
    from safetensors import safe_open

    mdir = Path(model_dir)
    idx = mdir / "model.safetensors.index.json"
    if idx.exists():
        wm = json.loads(idx.read_text())["weight_map"]
    else:
        wm = None
    want = {"lm_head": ("lm_head.weight",), "norm": ("model.language_model.norm.weight", "model.norm.weight",
                                                       "language_model.model.norm.weight")}
    got = {}
    for key, names in want.items():
        for n in names:
            if wm is not None:
                shard = wm.get(n)
                if shard is None:
                    continue
                files = [mdir / shard]
            else:
                files = [mdir / "model.safetensors"]
            with safe_open(str(files[0]), framework="pt") as f:
                if n in f.keys():
                    got[key] = (n, f.get_tensor(n))
                    break
        if key not in got:
            sys.exit(f"tensor for {key} not found in {model_dir}")
    cfg = json.loads((mdir / "config.json").read_text())
    tcfg = cfg.get("text_config", cfg)
    if tcfg.get("tie_word_embeddings", False):
        sys.exit("tied embeddings: this tool expects an untied lm_head")
    return got["lm_head"], got["norm"], float(tcfg.get("rms_norm_eps", 1e-6))


def stage_readout(args, out, prompts, info):
    t0 = time.time()
    (lm_name, lm_w), (norm_name, norm_w), eps = read_head(args.model, None)
    if info and abs(info["norm_eps"] - eps) > 0:
        sys.exit(f"eps mismatch config {eps} vs module {info['norm_eps']}")
    W = lm_w.float()  # [vocab, d]
    scale = 1.0 + norm_w.float()  # Qwen3_5RMSNorm: x * rsqrt(mean(x^2)+eps) * (1 + weight)
    vocab, d_model = W.shape
    log(f"head {lm_name} {tuple(W.shape)} norm {norm_name} eps={eps}; lens load")
    lens = torch.load(args.lens, map_location="cpu", weights_only=True)
    Js = lens["J"]
    src_layers = sorted(lens["source_layers"])
    if lens["d_model"] != d_model:
        sys.exit(f"lens d_model {lens['d_model']} != head {d_model}")
    n_layers = max(src_layers) + 2  # source layers 0..62, anchor 63
    log(f"lens: d_model={d_model} source_layers {src_layers[0]}..{src_layers[-1]} n_prompts={lens['n_prompts']}; "
        f"model layers {n_layers}")

    H = {p["id"]: np.load(out / "h_fp32" / f"{p['id']}.npy", mmap_mode="r") for p in prompts}
    final = json.loads((out / "final_logits_top32.json").read_text())["prompts"]

    # priority order of units
    def order_for(n):
        first = [n - 1, n // 2, n // 4, (3 * n) // 4, n - 2, 0]
        seen, o = set(), []
        for x in first + list(range(n)):
            if 0 <= x < n and x not in seen:
                seen.add(x)
                o.append(x)
        return o
    per_prompt = {p["id"]: order_for(len(p["token_ids"])) for p in prompts}
    units = []
    for r in range(max(len(v) for v in per_prompt.values())):
        for p in prompts:
            if r < len(per_prompt[p["id"]]):
                units.append((p["id"], per_prompt[p["id"]][r]))

    jsonl = out / "reference_readout.jsonl"
    done = set()
    if jsonl.exists():
        for line in jsonl.read_text().splitlines():
            if line.strip():
                u = json.loads(line)
                done.add((u["prompt"], u["position"]))
    log(f"{len(done)} units already done of {len(units)}; budget {args.readout_budget_s} s")

    # J as fp32 per layer, cached lazily (100 MB each); all 63 = 6.6 GB which fits the lane
    Jf = {l: Js[l].float() for l in src_layers}
    t_start = time.time()
    unit_times = []
    with open(jsonl, "a") as fout:
        for pid, pos in units:
            if (pid, pos) in done:
                continue
            spent = time.time() - t_start
            est = max(unit_times) if unit_times else 0.0
            if spent + est > args.readout_budget_s:
                log(f"budget reached after {len(unit_times)} units ({spent:.0f} s)")
                break
            t1 = time.time()
            h = torch.from_numpy(np.ascontiguousarray(H[pid][pos]))  # [64, d] fp32
            ys = [Jf[l] @ h[l] for l in src_layers] + [h[n_layers - 1]]  # anchor: J = I
            ys.append(Jf[src_layers[-1]].T @ h[src_layers[-1]])  # wrong orientation, layer 62, self-check only
            y = torch.stack(ys)  # [64 + 1, d]
            y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * scale
            logits = y @ W.T  # [65, vocab]
            ids_, vals_, lp_ = topk_rows(logits)
            layers = {}
            for i, l in enumerate(src_layers + [n_layers - 1]):
                layers[str(l)] = {"ids": ids_[i].tolist(), "logits": vals_[i].tolist(), "logprobs": lp_[i].tolist()}
            wrong = {"ids": ids_[-1].tolist(), "logits": vals_[-1].tolist(), "logprobs": lp_[-1].tolist()}
            rec = {"prompt": pid, "position": pos, "layers": layers, "layer62_transposed": wrong}
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            unit_times.append(time.time() - t1)
            log(f"unit {pid}[{pos}] {unit_times[-1]:.1f} s")

    # assemble reference_readout.json + orientation check
    units_out = [json.loads(l) for l in jsonl.read_text().splitlines() if l.strip()]
    meta = {"top_k": TOP_K, "precision": "float32 from fp16 J, bf16 lm_head and norm weights upcast",
            "norm": "rmsnorm(eps) * (1 + weight)", "eps": eps, "source_layers": src_layers, "anchor_layer": n_layers - 1,
            "orientation": "y = J @ h  (rows of J index the target basis)", "n_units": len(units_out)}
    (out / "reference_readout.json").write_text(json.dumps({"meta": meta, "units": units_out}))
    n_ok = n_wrong = 0
    anchor_ok = 0
    for u in units_out:
        ref_top1 = final[u["prompt"]]["top_ids"][u["position"]][0]
        n_ok += int(u["layers"][str(n_layers - 2)]["ids"][0] == ref_top1)
        n_wrong += int(u["layer62_transposed"]["ids"][0] == ref_top1)
        anchor_ok += int(u["layers"][str(n_layers - 1)]["ids"][0] == ref_top1)
    n = len(units_out)
    orientation = {"layer": n_layers - 2, "positions_checked": n,
                   "J_at_h_top1_equals_model_final_top1": n_ok / n if n else None,
                   "JT_at_h_top1_equals_model_final_top1": n_wrong / n if n else None,
                   "anchor_row_top1_equals_model_final_top1": anchor_ok / n if n else None,
                   "documented": "J @ h"}
    return {"units_done": n, "units_total": len(units), "complete": n == len(units),
            "orientation_check": orientation, "readout_wall_s": round(time.time() - t0, 1), "norm_weight_name": norm_name,
            "lm_head_name": lm_name, "vocab": vocab}


def cosine_orientation(args, out, prompts):
    """Cheap all-position check: cos(J62 h62, h63) versus cos(J62^T h62, h63) (pre-norm, no lm_head)."""
    lens = torch.load(args.lens, map_location="cpu", weights_only=True)
    last = max(lens["source_layers"])
    J = lens["J"][last].float()
    c_ok, c_wrong, n = 0.0, 0.0, 0
    for p in prompts:
        H = torch.from_numpy(np.load(out / "h_fp32" / f"{p['id']}.npy")).float()
        a, b = H[:, last], H[:, last + 1]
        cos = torch.nn.functional.cosine_similarity
        c_ok += cos(a @ J.T, b, dim=-1).sum().item()
        c_wrong += cos(a @ J, b, dim=-1).sum().item()
        n += a.shape[0]
    return {"layer": last, "positions": n, "mean_cos_J_h_vs_h63": c_ok / n, "mean_cos_JT_h_vs_h63": c_wrong / n}


def write_manifest(args, out, prompts, info, ro):
    files = {}
    for path in sorted(out.rglob("*")):
        if path.is_file() and path.name != "MANIFEST.json" and path.suffix != ".jsonl.tmp":
            files[str(path.relative_to(out))] = {"sha256": sha256(path), "bytes": path.stat().st_size}
    versions = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__}
    try:
        import transformers
        versions["transformers"] = transformers.__version__
    except Exception:
        pass
    try:
        import safetensors
        versions["safetensors"] = safetensors.__version__
    except Exception:
        pass
    man = {"created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "versions": versions, "threads": torch.get_num_threads(),
           "model_dir": args.model, "lens": args.lens, "lens_sha256_of_data_pkl_not_computed": True,
           "prompts": [{"id": p["id"], "tokens": len(p["token_ids"])} for p in prompts],
           "max_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576, 2),
           "forward": info, "readout": ro, "orientation_check": (ro or {}).get("orientation_check"),
           "orientation_cosine_all_positions": cosine_orientation(args, out, prompts) if (out / "h_fp32").exists() else None,
           "files": files}
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--lens", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="all", choices=["all", "forward", "readout"])
    ap.add_argument("--max-prompts", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=0, help="truncate prompts (cut-down fallback: 4 prompts x 16)")
    ap.add_argument("--readout-budget-s", type=float, default=1200.0)
    ap.add_argument("--threads", type=int, default=int(os.environ.get("OMP_NUM_THREADS", "24")))
    args = ap.parse_args()
    for var in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.setdefault(var, "1")
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(args.prompts, args.max_prompts, args.max_tokens)
    info = None
    if args.stage in ("all", "forward"):
        info = stage_forward(args, out, prompts)
    elif (out / "forward_info.json").exists():
        info = json.loads((out / "forward_info.json").read_text())
    ro = None
    if args.stage in ("all", "readout"):
        ro = stage_readout(args, out, prompts, info)
    man = write_manifest(args, out, prompts, info, ro)
    log(f"done; orientation {json.dumps(man['orientation_check'])}; cosine {json.dumps(man['orientation_cosine_all_positions'])}")


if __name__ == "__main__":
    main()

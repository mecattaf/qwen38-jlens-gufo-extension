#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Gates G1, G2 and G3 of docs/EVALUATION.md as JSON.

  python3 -I tools/eval/compare.py --ref <ref dir or fixtures dir> --readout <file> [--acts <dir>] [--layers-min 16]

Reference (--ref): either the kit output directory (reference_readout.json top-32, final_logits_top32.json, h_fp32/) or
tests/fixtures (reference_readout.json top-10; prompts.json is read from --prompts or next to it).

--readout accepts, for the extension's /v1/systemone or the probe tool:
  * a JSON object {"<prompt id>": <response>}, or {"prompts": {"<prompt id>": <response>}}, or
  * a JSONL file of {"prompt": "<id>", "response": <response>} (or {"prompt": ..., "readout": [...]}), where <response> is
    {"readout": [row, ...], "anchor_layer": 63, ...} and a row is
    {"layer": L, "position": P, "top": [{"id", "logit", "logprob", ...}, ...]}  (contract, plan 1.4) or
    {"layer": L, "position": P, "ids": [...], "logits": [...], "logprobs": [...]}  (probe form, under "rows").
  Rows are matched to the reference on (prompt, position, layer); anything not in both is counted as unmatched.
--acts: directory of <prompt id>.npy, float32 [token][layer][d_model] with 64 layers (index = block), or with the layer
  list in --acts-layers (comma list) when only some layers were captured. Compared per layer against h_fp32 (G2).

Output (stdout, JSON): for "all" (source layers 0..62) and "from16" (layers --layers-min..62), the metrics
top1_agreement, mean_top10_jaccard, mean_abs_dlogprob_ref_top1 (+ rows, missing counts), and per_layer; anchor agreement
(layer 63 top-1 against the model's own final top-1 from final_logits_top32.json, and against the fp32 anchor row);
G2 mean cosine per layer and its minimum when --acts is given.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


def load_json(p):
    return json.loads(Path(p).read_text())


def norm_row(row):
    """-> (ids list, logprobs list) in descending order."""
    if "top" in row:
        top = row["top"]
        return [t["id"] for t in top], [t.get("logprob") for t in top]
    return list(row["ids"]), list(row.get("logprobs") or [None] * len(row["ids"]))


def load_readout(path):
    """-> {(prompt, position, layer): (ids, logprobs)}"""
    text = Path(path).read_text()
    items = []
    try:
        doc = json.loads(text)
        if isinstance(doc, dict) and "prompts" in doc and isinstance(doc["prompts"], dict):
            doc = doc["prompts"]
        if isinstance(doc, dict):
            items = list(doc.items())
        elif isinstance(doc, list):
            items = [(d["prompt"], d) for d in doc]
    except json.JSONDecodeError:
        for line in text.splitlines():
            if line.strip():
                d = json.loads(line)
                items.append((d["prompt"], d))
    out = {}
    for pid, resp in items:
        resp = resp.get("response", resp)
        # The contract answer names its rows "readout"; jlens_readout_probe's output names them "rows".
        for row in resp.get("readout", resp.get("rows", [])):
            out[(pid, int(row["position"]), int(row["layer"]))] = norm_row(row)
    return out


def load_ref(refdir):
    refdir = Path(refdir)
    ro = load_json(refdir / "reference_readout.json")
    ref = {}
    for u in ro["units"]:
        for l, r in u["layers"].items():
            ref[(u["prompt"], u["position"], int(l))] = (r["ids"], r["logprobs"])
    final = None
    if (refdir / "final_logits_top32.json").exists():
        final = load_json(refdir / "final_logits_top32.json")["prompts"]
    elif (refdir / "final_top1.json").exists():  # fixtures form: {prompt: [top1 id per position]}
        final = {k: {"top_ids": [[i] for i in v]} for k, v in load_json(refdir / "final_top1.json").items()}
    return ro["meta"], ref, final


def metrics(keys, ext, ref, layers_ok):
    n = top1 = 0
    jac = []
    dlp = []
    missing_ref_top1 = 0
    per_layer = {}
    for k in keys:
        if not layers_ok(k[2]):
            continue
        eids, elp = ext[k]
        rids, rlp = ref[k]
        n += 1
        ok = bool(eids and eids[0] == rids[0])
        top1 += ok
        a, b = set(eids[:10]), set(rids[:10])
        j = len(a & b) / len(a | b) if (a | b) else 1.0
        jac.append(j)
        d = None
        if rids[0] in eids and elp[eids.index(rids[0])] is not None:
            d = abs(elp[eids.index(rids[0])] - rlp[0])
            dlp.append(d)
        else:
            missing_ref_top1 += 1
        pl = per_layer.setdefault(k[2], {"n": 0, "top1": 0, "jac": 0.0})
        pl["n"] += 1
        pl["top1"] += ok
        pl["jac"] += j
    out = {"rows": n, "top1_agreement": top1 / n if n else None,
           "mean_top10_jaccard": float(np.mean(jac)) if jac else None,
           "mean_abs_dlogprob_ref_top1": float(np.mean(dlp)) if dlp else None,
           "ref_top1_missing_from_ext_topk": missing_ref_top1,
           "per_layer": {str(l): {"rows": v["n"], "top1": v["top1"] / v["n"], "jaccard": v["jac"] / v["n"]}
                         for l, v in sorted(per_layer.items())}}
    return out


def acts_cosine(ref_h, acts_dir, layer_ids, prompts):
    sums, counts = {}, {}
    for pid in prompts:
        p = Path(acts_dir) / f"{pid}.npy"
        if not p.exists():
            continue
        a = np.load(p).astype(np.float32)
        h = np.load(ref_h / f"{pid}.npy", mmap_mode="r")
        n = min(a.shape[0], h.shape[0])
        ids = layer_ids if layer_ids is not None else list(range(a.shape[1]))
        for j, l in enumerate(ids):
            x, y = a[:n, j], np.asarray(h[:n, l], dtype=np.float32)
            cos = (x * y).sum(-1) / (np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1) + 1e-30)
            sums[l] = sums.get(l, 0.0) + float(cos.sum())
            counts[l] = counts.get(l, 0) + n
    per = {l: sums[l] / counts[l] for l in sorted(sums)}
    return {"mean_cosine_per_layer": {str(l): v for l, v in per.items()},
            "min_mean_cosine": min(per.values()) if per else None,
            "min_over_16_62": min((v for l, v in per.items() if 16 <= l <= 62), default=None),
            "tokens": max(counts.values()) if counts else 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--readout", required=True)
    ap.add_argument("--acts")
    ap.add_argument("--acts-layers", help="comma list of the layers stored in --acts arrays (default 0..N-1)")
    ap.add_argument("--layers-min", type=int, default=16)
    args = ap.parse_args()
    meta, ref, final = load_ref(args.ref)
    anchor = meta["anchor_layer"]
    last_src = max(meta["source_layers"])
    ext = load_readout(args.readout)
    common = sorted(set(ext) & set(ref))
    src = [k for k in common if k[2] <= last_src]
    res = {"reference": {"dir": str(args.ref), "units": meta["n_units"], "ref_rows": len(ref)},
           "ext_rows": len(ext), "matched_rows": len(common), "unmatched_ext_rows": len(set(ext) - set(ref)),
           "ref_rows_not_in_ext": len(set(ref) - set(ext)),
           "all_layers": metrics(src, ext, ref, lambda l: True),
           f"layers_{args.layers_min}_{last_src}": metrics(src, ext, ref, lambda l: args.layers_min <= l <= last_src)}
    # anchor agreement
    anc = [k for k in common if k[2] == anchor]
    a_model = a_row = 0
    for pid, pos, _ in anc:
        eid = ext[(pid, pos, anchor)][0][0]
        a_row += int(eid == ref[(pid, pos, anchor)][0][0])
        if final is not None and pid in final:
            a_model += int(eid == final[pid]["top_ids"][pos][0])
    res["anchor"] = {"layer": anchor, "rows": len(anc),
                     "top1_vs_model_final_top1": a_model / len(anc) if anc and final is not None else None,
                     "top1_vs_reference_anchor_row": a_row / len(anc) if anc else None}
    if args.acts:
        lids = [int(x) for x in args.acts_layers.split(",")] if args.acts_layers else None
        prompts = sorted({k[0] for k in ref})
        res["g2_activations"] = acts_cosine(Path(args.ref) / "h_fp32", args.acts, lids, prompts)
    json.dump(res, sys.stdout, indent=1)
    print()


if __name__ == "__main__":
    main()

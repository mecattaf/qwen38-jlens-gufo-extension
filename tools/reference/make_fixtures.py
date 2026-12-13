#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reduces the kit capture to the committed fixtures (top-10 readout, final top-1 per position).

  python3 -I tools/reference/make_fixtures.py --ref <kit ref dir> --out tests/fixtures [--top 10]
"""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--top", type=int, default=10)
a = ap.parse_args()
ref, out = Path(a.ref), Path(a.out)
ro = json.loads((ref / "reference_readout.json").read_text())
k = a.top
units = []
for u in ro["units"]:
    layers = {l: {"ids": r["ids"][:k], "logits": [round(x, 4) for x in r["logits"][:k]],
                  "logprobs": [round(x, 4) for x in r["logprobs"][:k]]} for l, r in u["layers"].items()}
    units.append({"prompt": u["prompt"], "position": u["position"], "layers": layers})
meta = dict(ro["meta"], top_k=k)
(out / "reference_readout.json").write_text(json.dumps({"meta": meta, "units": units}, separators=(",", ":")))
final = json.loads((ref / "final_logits_top32.json").read_text())["prompts"]
(out / "final_top1.json").write_text(json.dumps({p: [row[0] for row in v["top_ids"]] for p, v in final.items()}))
man = json.loads((ref / "MANIFEST.json").read_text())
(out / "reference_manifest_summary.json").write_text(json.dumps({
    "versions": man["versions"], "readout": man["readout"], "orientation_check": man["orientation_check"],
    "orientation_cosine_all_positions": man["orientation_cosine_all_positions"],
    "sha256": {n: v["sha256"] for n, v in man["files"].items()}}, indent=1))
print("wrote", len(units), "units")

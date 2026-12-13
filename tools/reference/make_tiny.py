#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Dry-test fixture: a tiny randomly initialised qwen3_5 model, a matching fake lens and prompts, plus a check that the
capture's readout equals the same computation done with the model's own norm and lm_head modules in float32.

  python3 -I tools/reference/make_tiny.py --dir <scratch dir>           # writes model/, lens.pt, prompts.json
  python3 -I tools/reference/capture.py --model <dir>/model --lens <dir>/lens.pt --prompts <dir>/prompts.json --out <dir>/out
  python3 -I tools/reference/make_tiny.py --dir <scratch dir> --check <dir>/out
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, Qwen3_5Config

D, LAYERS, VOCAB = 64, 4, 512


def build(dirp):
    torch.manual_seed(0)
    text = dict(vocab_size=VOCAB, hidden_size=D, intermediate_size=128, num_hidden_layers=LAYERS, num_attention_heads=4,
                num_key_value_heads=2, head_dim=16, linear_key_head_dim=16, linear_value_head_dim=16,
                linear_num_key_heads=2, linear_num_value_heads=4, full_attention_interval=4, rms_norm_eps=1e-6,
                tie_word_embeddings=False, max_position_embeddings=256,
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                                 "mrope_section": [1, 1, 2], "mrope_interleaved": True})
    vision = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=D, patch_size=16,
                  spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=16)
    cfg = Qwen3_5Config(text_config=text, vision_config=vision, tie_word_embeddings=False)
    model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16)
    with torch.no_grad():
        model.model.language_model.norm.weight.normal_(0, 0.3)  # non-trivial (1 + w) scale
    model.save_pretrained(dirp / "model")
    g = torch.Generator().manual_seed(1)
    J = {l: (torch.eye(D) + 0.2 * torch.randn(D, D, generator=g)).half() for l in range(LAYERS - 1)}
    torch.save({"J": J, "n_prompts": 3, "source_layers": list(range(LAYERS - 1)), "d_model": D}, dirp / "lens.pt")
    rng = np.random.default_rng(0)
    prompts = [{"id": f"t{i}", "token_ids": rng.integers(0, VOCAB, size=n).tolist()} for i, n in enumerate((9, 12, 6))]
    (dirp / "prompts.json").write_text(json.dumps({"prompts": prompts}))


def check(dirp, outp):
    model = AutoModelForImageTextToText.from_pretrained(dirp / "model", dtype=torch.bfloat16).float().eval()
    dec = model.model.language_model
    lens = torch.load(dirp / "lens.pt", weights_only=True)
    ro = json.loads((outp / "reference_readout.json").read_text())
    worst, n = 0.0, 0
    prompts = {p["id"]: p for p in json.loads((dirp / "prompts.json").read_text())["prompts"]}
    for u in ro["units"]:
        h = torch.from_numpy(np.load(outp / "h_fp32" / f"{u['prompt']}.npy")[u["position"]])
        for l in range(LAYERS - 1):
            y = h[l] @ lens["J"][l].float().T
            with torch.no_grad():
                z = model.lm_head(dec.norm(y))
            ids = torch.topk(z, 32).indices.tolist()
            got = u["layers"][str(l)]
            assert got["ids"][:5] == ids[:5], (u["prompt"], u["position"], l)
            worst = max(worst, float(np.abs(np.array(got["logits"][:5]) - z[ids[:5]].numpy()).max()))
            n += 1
    print(f"tiny readout check: {n} rows, worst |logit delta| over top-5 = {worst:.2e}")
    assert worst < 1e-3
    man = json.loads((outp / "MANIFEST.json").read_text())
    print("orientation", json.dumps(man["orientation_check"]), json.dumps(man["orientation_cosine_all_positions"]))
    print("hook vs hidden_states max abs", man["forward"]["checks"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--check")
    a = ap.parse_args()
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    if a.check:
        check(d, Path(a.check))
    else:
        build(d)

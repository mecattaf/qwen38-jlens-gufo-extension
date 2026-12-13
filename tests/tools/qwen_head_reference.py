#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reads the readout head of a Qwen3.8-27B GGUF with the Python `gguf` package (llama.cpp's gguf-py).

  python3 -I tests/tools/qwen_head_reference.py --gguf <file> --rows 4 --out <json>

Writes the final norm weight, the RMSNorm epsilon, the decoder layer count, the unembedding tensor's name,
storage type and shape, and its first rows dequantized by gguf-py, for qwen38_jlens_qwen_head_test.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize


def field(reader, key):
    f = reader.fields.get(key)
    if f is None:
        return None
    value = f.parts[f.data[0]]
    return value.tolist()[0] if hasattr(value, "tolist") else value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    reader = GGUFReader(args.gguf)
    arch = bytes(reader.fields["general.architecture"].parts[-1]).decode()
    width = int(field(reader, f"{arch}.embedding_length"))
    blocks = int(field(reader, f"{arch}.block_count"))
    nextn = field(reader, f"{arch}.nextn_predict_layers")
    eps = field(reader, f"{arch}.attention.layer_norm_rms_epsilon")
    tensors = {t.name: t for t in reader.tensors}
    norm = tensors["output_norm.weight"]
    name = "output.weight" if "output.weight" in tensors else "token_embd.weight"
    unembed = tensors[name]
    norm_values = dequantize(norm.data, norm.tensor_type).astype(np.float32).reshape(-1)
    shape = [int(x) for x in unembed.shape]  # gguf order: row length first
    rows = dequantize(unembed.data[: args.rows], unembed.tensor_type).astype(np.float32).reshape(args.rows, -1)
    assert rows.shape[1] == width, rows.shape
    doc = {
        "file": Path(args.gguf).name,
        "architecture": arch,
        "width": width,
        "block_count": blocks,
        "nextn_predict_layers": nextn,
        "decoder_layers": blocks - (int(nextn) if nextn is not None else 0),
        "eps": float(eps) if eps is not None else None,
        "norm_type": norm.tensor_type.name,
        "unembed_tensor": name,
        "unembed_type": unembed.tensor_type.name,
        "unembed_shape": shape,
        "vocab": shape[1],
        "norm_weight": [float(v) for v in norm_values],
        "unembed_rows": [[float(v) for v in row] for row in rows],
    }
    Path(args.out).write_text(json.dumps(doc) + "\n")
    print({k: v for k, v in doc.items() if k not in ("norm_weight", "unembed_rows")})
    print("norm mean", float(norm_values.mean()), "first row[:4]", rows[0, :4].tolist())


if __name__ == "__main__":
    main()

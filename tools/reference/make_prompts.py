#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes tests/fixtures/prompts.json: the 8 frozen prompts and their HF token ids.

  python3 -I tools/reference/make_prompts.py --tokenizer <dir with tokenizer.json> --out tests/fixtures/prompts.json

Raw text prompts are tokenized exactly as the lens was fitted: no BOS (Qwen has none), no template.
The ChatML prompt is rendered by hand in the Qwen ChatML layout (the same bytes `chat_template.jinja` produces for a
system-less exchange without a generation prompt) and tokenized with special tokens parsed.
"""
import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

MAX_TOKENS = 32

PROMPTS = [
    ("wiki-1", "wiki", "The Amazon River in South America is the largest river by discharge volume of water in the world."),
    ("wiki-2", "wiki", "The Treaty of Westphalia, signed in 1648, ended the Thirty Years' War in the Holy Roman Empire."),
    ("wiki-3", "wiki", "Photosynthesis is the process by which green plants convert sunlight, water and carbon dioxide into glucose."),
    ("wiki-4", "wiki", "Mount Kilimanjaro is a dormant volcano in Tanzania and the highest mountain in Africa."),
    ("code-1", "code", "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n"),
    ("code-2", "code", "#include <stdio.h>\nint main(void) {\n    printf(\"Hello, world!\\n\");\n    return 0;\n}\n"),
    ("multi-1", "multilingual", "La tour Eiffel, construite en 1889 à Paris, est l'un des monuments les plus visités du monde."),
    ("chatml-1", "chatml", "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\nThe capital of France is Paris.<|im_end|>\n"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    out = []
    for pid, kind, text in PROMPTS:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) > MAX_TOKENS:
            raise SystemExit(f"{pid}: {len(ids)} tokens > {MAX_TOKENS}")
        out.append({"id": pid, "kind": kind, "text": text, "token_ids": ids,
                    "tokens": tok.convert_ids_to_tokens(ids)})
    doc = {"tokenizer": "Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0", "bos": None,
           "add_special_tokens": False, "max_tokens": MAX_TOKENS, "prompts": out}
    Path(args.out).write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    for p in out:
        print(p["id"], len(p["token_ids"]))


if __name__ == "__main__":
    main()

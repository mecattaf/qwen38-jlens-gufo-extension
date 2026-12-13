#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Writes tests/fixtures/qwen_prompts_interim.json: prompts and their Hugging Face token ids.

  python3 -I tests/tools/qwen_make_prompts.py --tokenizer <dir with tokenizer.json> --out <json>

Interim fixture for the Qwen tokenizer test until the reference package's tests/fixtures/prompts.json lands.
Raw text is tokenized as the lens reads it: add_special_tokens=False, no template (Qwen has no BOS).
Messages go through the checkpoint's own chat_template.jinja (apply_chat_template), so the test compares
Gufo's public ChatML renderer with the real template. Offline: local files only.
"""
import argparse
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

TEXTS = [
    ("text-1", "The Danube flows through ten countries before it reaches the Black Sea."),
    ("text-2", "for i in range(3):\n    print(i * i)\n"),
    ("text-3", "<|im_start|>system\nYou are terse.<|im_end|>\n<|im_start|>user\nName a prime.<|im_end|>\n"),
]
MESSAGES = [
    ("chat-1", [{"role": "user", "content": "What is 2 + 2?"}], True, True),
    ("chat-2", [{"role": "system", "content": "Answer in one word."},
                {"role": "user", "content": "Capital of Italy?"}], True, False),
    ("chat-3", [{"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello."},
                {"role": "user", "content": "Bye"}], True, True),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    files = {}
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        path = Path(args.tokenizer) / name
        if path.exists():
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    out = []
    for pid, text in TEXTS:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        out.append({"id": pid, "text": text, "token_ids": ids})
    for pid, messages, generation, thinking in MESSAGES:
        rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation,
                                           enable_thinking=thinking)
        ids = tok(rendered, add_special_tokens=False)["input_ids"]
        out.append({"id": pid, "messages": messages, "add_generation_prompt": generation,
                    "enable_thinking": thinking, "rendered": rendered, "token_ids": ids})
    doc = {"tokenizer": "Qwen/Qwen3.8-27B tokenizer files (sha256 below)", "sha256": files,
           "add_special_tokens": False, "prompts": out}
    Path(args.out).write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    for p in out:
        print(p["id"], len(p["token_ids"]))


if __name__ == "__main__":
    main()

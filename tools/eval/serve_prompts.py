#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Drive a running `gufo serve decision --model <GGUF> --lens <pt>` with the reference prompts (gate G3).

  python3 -I tools/eval/serve_prompts.py --url http://127.0.0.1:PORT --prompts tests/fixtures/prompts.json \
      --out readout.jsonl [--timings timings.json] [--input text|tokens] [--layers all|0-62,63] [--top-k 32]

For each prompt it posts one `{"op":"lens", ...}` request with positions "all" to POST /v1/systemone and writes one JSON
line `{"prompt": <id>, "response": <the answer>}`, the form tools/eval/compare.py reads. `--input text` (default) sends the
raw text, which exercises the shipped tokenizer path; the answer's token ids are compared with the fixture's and any
difference is reported. `--input tokens` sends the fixture's token ids. One `{"op":"info"}` request comes first and is
written to `info.json` beside --out. The timings file has per-request seconds, rows and rows per second.
Standard library only; loopback by default; no network beyond --url.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request


def post(url, body, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode()), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        return e.code, {"error": e.read().decode(errors="replace")}, time.perf_counter() - t0


def layer_list(text):
    if text == "all":
        return "all"
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timings")
    ap.add_argument("--input", choices=("text", "tokens"), default="text")
    ap.add_argument("--layers", default="all", help='"all" (every lens layer plus the anchor) or a list such as 0-62,63')
    ap.add_argument("--top-k", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    endpoint = args.url.rstrip("/") + "/v1/systemone"
    prompts = json.load(open(args.prompts))["prompts"]
    if args.limit:
        prompts = prompts[: args.limit]
    status, info, _ = post(endpoint, {"op": "info"})
    print(f"info status={status}", file=sys.stderr)
    with open(args.out.rsplit(".", 1)[0] + ".info.json", "w") as f:
        json.dump(info, f, indent=1)
    if status != 200:
        print("info failed: " + json.dumps(info)[:500], file=sys.stderr)
        return 1
    layers = layer_list(args.layers)
    timings, bad, mismatched = [], 0, []
    with open(args.out, "w") as out:
        for p in prompts:
            body = {"op": "lens", "positions": "all", "top_k": args.top_k}
            if layers != "all":
                body["layers"] = layers
            elif info.get("layer_select") is False:
                body["layers"] = [info["anchor_layer"]]
            if args.input == "text":
                body["text"] = p["text"]
            else:
                body["tokens"] = p["token_ids"]
            status, resp, secs = post(endpoint, body)
            if status != 200:
                bad += 1
                print(f"{p['id']}: status {status}: {json.dumps(resp)[:300]}", file=sys.stderr)
                continue
            ids = [t["id"] for t in resp.get("tokens", [])]
            if ids != p["token_ids"]:
                mismatched.append(p["id"])
            rows = len(resp.get("readout", []))
            timings.append({"prompt": p["id"], "seconds": secs, "rows": rows, "rows_per_s": rows / secs if secs else None,
                            "tokens": len(ids)})
            out.write(json.dumps({"prompt": p["id"], "response": resp}) + "\n")
            print(f"{p['id']}: {rows} rows in {secs:.2f} s", file=sys.stderr)
    summary = {"requests": len(timings), "failed": bad, "token_id_mismatch": mismatched,
               "mean_seconds": statistics.fmean(t["seconds"] for t in timings) if timings else None,
               "timings": timings}
    if args.timings:
        json.dump(summary, open(args.timings, "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "timings"}))
    return 1 if bad or mismatched else 0


if __name__ == "__main__":
    sys.exit(main())

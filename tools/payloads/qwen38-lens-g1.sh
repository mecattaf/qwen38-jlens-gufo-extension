#!/usr/bin/env bash
# Hardware step 4, gate G1: the reference activations (fp32, bf16 checkpoint) through the device readout, all 63 lens layers
# plus the anchor, every position of the 8 prompts, compared with the reference readout. Kit payload; $1 = out dir.
# Variables: GGUF (head source; default the Q8 file), PROMPT_LIMIT (default all), LAYERS (default 0-63).
set -uo pipefail
OUT=${1:?kit out dir}
W=${W:-/var/tmp/gufoext-parity}
R=$W/qwen38-jlens
B=${B:-$R/int/build-hs/extensions/build/qwen38_jlens/build}
EXT=${EXT:-$R/int/src}
PY=${PY:-$W/venv/python/bin/python3}
LENS=${LENS:-/mnt/library/weights/gufoext-qwen38-27b-jacobian-lens/Qwen3.8-27B_jacobian_lens.pt}
GGUF=${GGUF:-/mnt/library/weights/gufoext-qwen38-27b-ud-q8-k-xl-gguf/Qwen3.8-27B-UD-Q8_K_XL.gguf}
LAYERS=${LAYERS:-0-63}
mkdir -p "$OUT/g1"
rc=0
ids=$("$PY" -I -c "import json,sys; print(' '.join(p['id'] for p in json.load(open(sys.argv[1]))['prompts'][:int(sys.argv[2]) or None]))" \
  "$EXT/tests/fixtures/prompts.json" "${PROMPT_LIMIT:-0}")
for id in $ids; do
  "$B/jlens_readout_probe" --lens "$LENS" --gguf "$GGUF" --h "$R/ref/h_fp32/$id.npy" --layers "$LAYERS" \
    --top-k 32 --out "$OUT/g1/$id.json" > "$OUT/g1/$id.log" 2>&1 || { rc=1; echo "$id failed" >> "$OUT/summary.txt"; }
done
"$PY" -I - "$OUT/g1" "$OUT/g1-readout.json" <<'PY'
import json, sys, pathlib
d = pathlib.Path(sys.argv[1]); out = {}
for f in sorted(d.glob("*.json")):
    out[f.stem] = json.load(open(f))
json.dump(out, open(sys.argv[2], "w"))
print(len(out), "prompts merged")
PY
"$PY" -I "$EXT/tools/eval/compare.py" --ref "$R/ref" --readout "$OUT/g1-readout.json" > "$OUT/g1-compare.json" 2> "$OUT/g1-compare.err"
echo "g1 rc=$rc compare rc=$?" | tee -a "$OUT/summary.txt"
exit $rc

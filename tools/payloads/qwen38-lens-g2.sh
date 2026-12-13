#!/usr/bin/env bash
# Gate G2 alone: the patched host's residual stream for the 8 reference prompts (one model load per quantization) against
# the bf16 reference, plus G3 recomputed from an earlier serve run's readout. Kit payload; $1 = kit output directory.
# Variables: QUANTS (default "q8 q4"), READOUT_BASE (the earlier qwen38-lens-all output directory; its <q>-hs/readout.jsonl
# is the readout compare.py scores beside the activations), DUMP (tools/host/qwen_hidden_states_dump.cpp built in the patched
# Gufo tree), EXT, PY.
set -uo pipefail
OUT=${1:?kit out dir}
W=${W:-/var/tmp/extension-tests}
R=$W/qwen38-jlens
EXT=${EXT:-$R/int/src}
PY=${PY:-$W/venv/python/bin/python3}
DUMP=${DUMP:-$R/host/build-v041/tests/models/qwen/qwen_hidden_states_dump}
L=/opt/models/weights
rc=0
for q in ${QUANTS:-q8 q4}; do
  case $q in
    q8) GGUF=$L/gufoext-qwen38-27b-ud-q8-k-xl-gguf/Qwen3.8-27B-UD-Q8_K_XL.gguf;;
    q4) GGUF=$L/gufoext-qwen38-27b-ud-q4-k-xl-gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf;;
    *) echo "bad quant $q"; exit 2;;
  esac
  A=$OUT/$q/acts; mkdir -p "$A"
  "$PY" -I -c "
import json, sys
for p in json.load(open(sys.argv[1]))['prompts']:
    print(p['id'], ','.join(map(str, p['token_ids'])))" "$EXT/tests/fixtures/prompts.json" > "$A/prompts.txt"
  /run/current-system/sw/bin/time -v -o "$A/capture.time" "$DUMP" --gguf "$GGUF" \
    --prompts "$A/prompts.txt" --out-dir "$A" > "$A/capture.log" 2>&1
  r=$?
  echo "$q capture rc=$r" | tee -a "$OUT/summary.txt"
  [ $r = 0 ] || { rc=1; continue; }
  RO=${READOUT_BASE:-}/$q-hs/readout.jsonl
  [ -f "$RO" ] || RO=/dev/null
  "$PY" -I "$EXT/tools/eval/compare.py" --ref "$R/ref" --readout "$RO" --acts "$A" > "$OUT/$q/g2-compare.json" \
    2> "$OUT/$q/g2-compare.err"
  echo "$q g2 compare rc=$?" | tee -a "$OUT/summary.txt"
done
exit $rc

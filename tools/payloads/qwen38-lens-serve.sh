#!/usr/bin/env bash
# Hardware steps 5 to 8: `gufo serve decision` with the lens, the 8 reference prompts through /v1/systemone (gates G2
# and G3), one `gufo decide` request, speed and memory. Kit payload; $1 = kit output directory.
# Variables (pass with `env VAR=value` before bash in the kit command):
#   HOSTKIND=hs|stock   which installed module and host to use (default hs)
#   QUANT=q8|q4     which GGUF (default q8)
#   DO_G2=1         also capture the host residuals with the host-side dump tool and run G2 (default 1 on HOST=hs)
#   MODSUFFIX=      suffix of the module store directory (modules-hslayers$MODSUFFIX, modules-stock$MODSUFFIX)
set -uo pipefail
OUT=${1:?kit out dir}
W=${W:-/var/tmp/gufoext-parity}
R=$W/qwen38-jlens
HOSTV=${HOSTKIND:-hs}
QUANT=${QUANT:-q8}
EXT=${EXT:-$R/int/src}
PY=${PY:-$W/venv/python/bin/python3}
LENS=/mnt/library/weights/gufoext-qwen38-27b-jacobian-lens/Qwen3.8-27B_jacobian_lens.pt
if [ "$QUANT" = q8 ]; then
  GGUF=/mnt/library/weights/gufoext-qwen38-27b-ud-q8-k-xl-gguf/Qwen3.8-27B-UD-Q8_K_XL.gguf
else
  GGUF=/mnt/library/weights/gufoext-qwen38-27b-ud-q4-k-xl-gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf
fi
if [ "$HOSTV" = hs ]; then
  G=$W/sdk/gufo-0.41.0-hslayers/bin/gufo; SDK=$W/sdk/gufo-0.41.0-hslayers-sdk/lib/gufo/sdk
  MOD=$R/int/modules-hslayers${MODSUFFIX:-}
else
  G=$W/sdk/gufo-0.41.0/bin/gufo; SDK=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk
  MOD=$R/int/modules-stock${MODSUFFIX:-}
fi
GTT=$(ls /sys/class/drm/card*/device/mem_info_gtt_used 2>/dev/null | head -1)
PORT=${PORT:-18771}
export HOME=$MOD/home GUFO_EXTENSIONS_DIR=$MOD/store GUFO_SDK_DIR=$SDK
cd "$OUT" || exit 1
{ echo "date $(date -u +%FT%TZ) kernel $(uname -r) host $HOSTV quant $QUANT gufo $("$G" --version 2>&1 | head -1)"
  echo "gtt_used_before $(cat "$GTT" 2>/dev/null)"; } > env.txt
"$G" diagnose --section extensions --json > diagnose-extensions.json 2> diagnose-extensions.err

# Step 6 (one request through gufo decide).
printf '%s\n' '{"op":"info"}' > req-info.json
printf '%s\n' '{"op":"lens","text":"The Amazon River in South America is the largest river by discharge volume of water in the world.","positions":"last","top_k":10}' > req-last.json
rc_all=0
# One model load answers both requests (--jsonl keeps the model loaded); the second answer is the recorded lens request.
cat req-info.json req-last.json > decide-reqs.jsonl
/run/current-system/sw/bin/time -v -o decide.time "$G" decide --model "$GGUF" --lens "$LENS" --jsonl \
  < decide-reqs.jsonl > decide.out 2> decide.err
echo "decide rc=$?" >> env.txt

# Steps 5, 7, 8 (serve).
"$G" serve decision --model "$GGUF" --lens "$LENS" --host 127.0.0.1 --port "$PORT" > serve.log 2>&1 &
SPID=$!
t0=$(date +%s.%N); ready=0
for i in $(seq 1800); do
  "${CURL:-curl}" -fsS --max-time 2 "http://127.0.0.1:$PORT/ready" > /dev/null 2>&1 && { ready=1; break; }
  kill -0 $SPID 2>/dev/null || break
  sleep 1
done
t1=$(date +%s.%N)
echo "serve ready=$ready after $(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f", b-a}') s; gtt_used $(cat "$GTT" 2>/dev/null)" >> env.txt
if [ "$ready" = 1 ]; then
  "$PY" -I "$EXT/tools/eval/serve_prompts.py" --url "http://127.0.0.1:$PORT" --prompts "$EXT/tests/fixtures/prompts.json" \
    --out readout.jsonl --timings timings.json --input text --top-k 32 > serve-prompts.txt 2>&1 || rc_all=1
  echo "gtt_used_after $(cat "$GTT" 2>/dev/null)" >> env.txt
  grep -E '^(VmHWM|VmRSS)' /proc/$SPID/status >> env.txt 2>/dev/null
  if [ "$HOSTV" = stock ]; then
    # Step 8: the documented error for a source layer on a stock host.
    "${CURL:-curl}" -sS "http://127.0.0.1:$PORT/v1/systemone" -H 'Content-Type: application/json' \
      -d '{"op":"lens","text":"The Amazon River","layers":[20],"positions":"last","top_k":5}' > stock-source-layer.json 2>&1
  else
    "$PY" -I "$EXT/tools/eval/compare.py" --ref "$R/ref" --readout readout.jsonl > g3-compare.json 2> g3-compare.err
    echo "g3 compare rc=$?" >> env.txt
  fi
else
  rc_all=1
fi
kill -TERM $SPID 2>/dev/null
for i in $(seq 60); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
kill -KILL $SPID 2>/dev/null; wait $SPID 2>/dev/null

# Gate G2 (hosts with layer selection): the host's own residuals against the bf16 ones.
if [ "$HOSTV" = hs ] && [ "${DO_G2:-1}" = 1 ]; then
  mkdir -p acts
  DUMP=${DUMP:-$R/host/build-v041/tests/models/qwen/qwen_hidden_states_dump}   # tools/host/qwen_hidden_states_dump.cpp
  "$PY" -I -c "
import json, sys
for p in json.load(open(sys.argv[1]))['prompts']:
    print(p['id'], ','.join(map(str, p['token_ids'])))" "$EXT/tests/fixtures/prompts.json" > acts/prompts.txt
  # One model load for all prompts.
  /run/current-system/sw/bin/time -v -o acts/capture.time "$DUMP" --gguf "$GGUF" \
    --prompts acts/prompts.txt --out-dir acts > acts/capture.log 2>&1 || rc_all=1
  "$PY" -I "$EXT/tools/eval/compare.py" --ref "$R/ref" --readout readout.jsonl --acts acts > g2-compare.json 2> g2-compare.err
  echo "g2 compare rc=$?" >> env.txt
fi
exit $rc_all

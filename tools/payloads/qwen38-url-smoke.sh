#!/usr/bin/env bash
# Release check: serve the extension as installed by URL (`gufo extension install <source>@<commit>`, done off the lane into
# the stores below by tools/dev/url-install.sh) and answer one lens request on the GPU. Kit payload; $1 = kit output
# directory. Variables: HOSTKIND (hs: patched host, Q4, source layers; stock: stock host, Q4, anchor only), STORE_ROOT.
set -uo pipefail
OUT=${1:?kit out dir}
W=${W:-/var/tmp/gufoext-parity}
S=${STORE_ROOT:-$W/qwen38-jlens/url-smoke}
GGUF=/mnt/library/weights/gufoext-qwen38-27b-ud-q4-k-xl-gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf
LENS=/mnt/library/weights/gufoext-qwen38-27b-jacobian-lens/Qwen3.8-27B_jacobian_lens.pt
PORT=${PORT:-18772}
rc=0
for kind in ${HOSTKIND:-hs stock}; do
  case $kind in
    hs) G=$W/sdk/gufo-0.41.0-hslayers/bin/gufo; SDK=$W/sdk/gufo-0.41.0-hslayers-sdk/lib/gufo/sdk
        REQ='{"op":"lens","text":"The Amazon River in South America is","layers":[20,45,62,63],"positions":"last","top_k":5}';;
    stock) G=$W/sdk/gufo-0.41.0/bin/gufo; SDK=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk
        REQ='{"op":"lens","text":"The Amazon River in South America is","layers":[63],"positions":"last","top_k":5}';;
    *) echo "bad HOSTKIND $kind"; exit 2;;
  esac
  O=$OUT/$kind; mkdir -p "$O"
  cp "$S/$kind/install.log" "$O/" 2>/dev/null
  export HOME=$S/$kind/home GUFO_EXTENSIONS_DIR=$S/$kind/store GUFO_SDK_DIR=$SDK
  "$G" diagnose --section extensions --json > "$O/diagnose-extensions.json" 2>&1
  "$G" serve decision --model "$GGUF" --lens "$LENS" --host 127.0.0.1 --port "$PORT" > "$O/serve.log" 2>&1 &
  SPID=$!
  ready=0
  for i in $(seq 600); do
    curl -fsS --max-time 2 "http://127.0.0.1:$PORT/ready" > /dev/null 2>&1 && { ready=1; break; }
    kill -0 $SPID 2>/dev/null || break
    sleep 1
  done
  echo "$kind ready=$ready" | tee -a "$OUT/summary.txt"
  if [ $ready = 1 ]; then
    curl -sS "http://127.0.0.1:$PORT/v1/systemone" -H 'Content-Type: application/json' -d '{"op":"info"}' > "$O/info.json"
    code=$(curl -sS -o "$O/lens.json" -w '%{http_code}' "http://127.0.0.1:$PORT/v1/systemone" \
      -H 'Content-Type: application/json' -d "$REQ")
    echo "$kind lens http=$code" | tee -a "$OUT/summary.txt"
    [ "$code" = 200 ] || rc=1
  else
    rc=1
  fi
  kill -TERM $SPID 2>/dev/null
  for i in $(seq 60); do kill -0 $SPID 2>/dev/null || break; sleep 1; done
  kill -KILL $SPID 2>/dev/null; wait $SPID 2>/dev/null
done
exit $rc

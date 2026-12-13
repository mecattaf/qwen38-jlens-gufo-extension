#!/usr/bin/env bash
# Hardware steps 5 to 8 in one kit job (one lane acquisition): the serve payload for Q8 on the patched host (G2, G3, decide),
# Q4 on the patched host, then Q4 on the stock host. Kit payload; $1 = kit output directory; each part writes into its own
# subdirectory (q8-hs, q4-hs, q4-stock). Variables: MODSUFFIX (passed through), STEPS (default "q8-hs q4-hs q4-stock"),
# Q4_G2 (default 1: also run G2 for Q4).
set -uo pipefail
OUT=${1:?kit out dir}
HERE=$(cd "$(dirname "$0")" && pwd)
rc=0
for s in ${STEPS:-q8-hs q4-hs q4-stock}; do
  mkdir -p "$OUT/$s"
  q=${s%%-*}; h=${s#*-}
  g2=1; [ "$q" = q4 ] && g2=${Q4_G2:-1}
  t0=$(date +%s)
  env HOSTKIND="$h" QUANT="$q" DO_G2="$g2" bash --noprofile --norc "$HERE/qwen38-lens-serve.sh" "$OUT/$s"
  r=$?
  echo "$s rc=$r in $(( $(date +%s) - t0 )) s" | tee -a "$OUT/summary.txt"
  [ $r = 0 ] || rc=1
done
exit $rc

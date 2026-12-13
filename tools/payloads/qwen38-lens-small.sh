#!/usr/bin/env bash
# Hardware steps 2 and 4 in one kit job (both need little memory): the device readout test on the synthetic lens, then
# gate G1 (reference activations through the device readout). Kit payload; $1 = kit output directory.
# Variables are those of qwen38-lens-hip-readout.sh and qwen38-lens-g1.sh.
set -uo pipefail
OUT=${1:?kit out dir}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT/hip-readout" "$OUT/g1-run"
bash --noprofile --norc "$HERE/qwen38-lens-hip-readout.sh" "$OUT/hip-readout"; rc1=$?
bash --noprofile --norc "$HERE/qwen38-lens-g1.sh" "$OUT/g1-run"; rc2=$?
echo "hip-readout rc=$rc1 g1 rc=$rc2" | tee -a "$OUT/summary.txt"
exit $(( rc1 | rc2 ))

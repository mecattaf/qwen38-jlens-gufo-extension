#!/usr/bin/env bash
# Hardware step 2: the device readout test on a synthetic lens (d=64, vocab 1000), against a double-precision reference.
# Kit payload; $1 = kit output directory. Place as gpu-kit/payloads/qwen38-lens-hip-readout.sh (docs/RECIPES.md).
set -uo pipefail
OUT=${1:?kit out dir}
W=${W:-/var/tmp/extension-tests}
B=${B:-$W/qwen38-jlens/int/build-hs/extensions/build/qwen38_jlens/build}
"$B/qwen38_jlens_hip_readout_test" > "$OUT/hip_readout_test.log" 2>&1
rc=$?
echo "hip_readout_test rc=$rc" | tee -a "$OUT/summary.txt"
exit $rc

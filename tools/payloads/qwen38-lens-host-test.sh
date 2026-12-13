#!/usr/bin/env bash
# Hardware step 3: the host change's Qwen HIP test (qwen_text_hidden_states_test, built from the v0.41.0-hidden-layers
# branch) on the Q4 GGUF. Kit payload; $1 = kit output directory.
set -uo pipefail
OUT=${1:?kit out dir}
W=${W:-/var/tmp/extension-tests}
T=${T:-$W/qwen38-jlens/host/build-v041/tests/models/qwen/qwen_text_hidden_states_test}
Q4=${Q4:-/opt/models/weights/gufoext-qwen38-27b-ud-q4-k-xl-gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf}
GUFO_QWEN_HIDDEN_MODEL=$Q4 "$T" > "$OUT/host_test.log" 2>&1
rc=$?
echo "qwen_text_hidden_states_test rc=$rc" | tee -a "$OUT/summary.txt"
exit $rc

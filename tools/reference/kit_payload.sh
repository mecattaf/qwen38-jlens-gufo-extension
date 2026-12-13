#!/usr/bin/env bash
# lane: cpu
# Kit payload qwen38-lens-ref: the bf16 transformers reference capture (tools/reference/capture.py). A heavy-memory
# CPU job (about 60 GiB: the 27B bf16 checkpoint), no GPU, no network. $1 = kit output dir.
# Installed as compute-host:/var/tmp/extension-tests/gpu-kit/payloads/qwen38-lens-ref.sh; launch (from the storage host):
#   remote-exec compute-host --cwd /var/tmp/extension-tests -- runtime-test -- \
#     env LANE=cpu WAIT=3600 bash --noprofile --norc gpu-kit/gpu_job.sh qwen38-lens-ref gpu-kit/payloads/qwen38-lens-ref.sh 2400 64
# Variables: READOUT_BUDGET_S (default 900), MAX_PROMPTS, MAX_TOKENS (cut-down fallback), STAGE (all|forward|readout).
set -u
OUT=$1
W=/var/tmp/extension-tests
R=$W/qwen38-jlens
PY=$W/venv/python/bin/python3
MODEL=/opt/models/weights/gufoext-qwen38-27b-bf16
LENS=/opt/models/weights/gufoext-qwen38-27b-jacobian-lens/Qwen3.8-27B_jacobian_lens.pt
mkdir -p "$R/ref" "$R/hf-home"
ARGS=(--model "$MODEL" --lens "$LENS" --prompts "$R/prompts.json" --out "$R/ref"
  --stage "${STAGE:-all}" --readout-budget-s "${READOUT_BUDGET_S:-900}" --threads 24)
[ -n "${MAX_PROMPTS:-}" ] && ARGS+=(--max-prompts "$MAX_PROMPTS")
[ -n "${MAX_TOKENS:-}" ] && ARGS+=(--max-tokens "$MAX_TOKENS")
env -u HF_TOKEN HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$R/hf-home TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=24 \
  nice -n 10 "$PY" -I "$R/tools/capture.py" "${ARGS[@]}" > "$OUT/capture.log" 2>&1
rc=$?
echo "capture rc=$rc" >> "$OUT/capture.log"
cp "$R/ref/MANIFEST.json" "$OUT/" 2>/dev/null
exit $rc

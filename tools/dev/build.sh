#!/usr/bin/env bash
# in-tree builds (stock tree, hidden-layers tree) of main, inside the checked dev shell, under build.lock (caller).
set -uo pipefail
W=${W:-/var/tmp/extension-tests}
I=$W/qwen38-jlens/int
Q=$W/qwen38-jlens/qs
EXT=$I/src
TARGETS="gufo_qwen38_jlens gufo_qwen38_jlens_qwen gufo_qwen38_jlens_hip qwen38_jlens_hip_readout_test jlens_readout_probe qwen38_jlens_qwen_source_test qwen38_jlens_qwen_decider_test qwen38_jlens_qwen_head_test qwen38_jlens_qwen_tokenizer_test qwen38_jlens_core_pt_reader_test qwen38_jlens_core_lens_test qwen38_jlens_core_negative_test qwen38_jlens_core_readout_ref_test qwen38_jlens_core_contract_test qwen38_jlens_core_real_file_test jlens_capture_acts"
CFG=(-DQWEN38_JLENS_Q4_GGUF=/opt/models/weights/gufoext-qwen38-27b-ud-q4-k-xl-gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf
     -DQWEN38_JLENS_TOKENIZER_JSON=$W/qwen38-jlens/tok/tokenizer.json
     -DQWEN38_JLENS_HEAD_REFERENCE=$Q/ref/qwen_head_q4.json
     -DQWEN38_JLENS_REAL_LENS=/opt/models/weights/gufoext-qwen38-27b-jacobian-lens/Qwen3.8-27B_jacobian_lens.pt)
# In-tree builds refuse a second shipped owner of "gguf:qwen27" (core's qwen); rename in the staged copy only.
sed -i 's/"gguf:qwen27"/"gguf:qwen27-jlens-intree"/' $EXT/extension.json
rc=0
for variant in ${VARIANTS:-stock hs}; do
  if [ $variant = stock ]; then src=$W/sdk/gufo-src; else src=$W/qwen38-jlens/host/v041; fi
  B=$I/build-$variant
  echo "== $variant: tree $src @ $(git -C $src rev-parse --short=8 HEAD)"
  if [ ! -f $B/CMakeCache.txt ] || [ "${RECONFIGURE:-0}" = 1 ]; then
    GUFO_SRC=$src bash $EXT/tools/dev/intree.sh configure $EXT $B "${CFG[@]}" > $I/logs/configure-$variant.log 2>&1 || { echo "configure $variant failed"; tail -30 $I/logs/configure-$variant.log; rc=1; continue; }
    echo "configured $variant"
  fi
  GUFO_SRC=$src JOBS=24 bash $EXT/tools/dev/intree.sh build $EXT $B $TARGETS > $I/logs/build-$variant.log 2>&1
  s=$?
  grep -E 'error|warning: |intree.sh:|FAILED' $I/logs/build-$variant.log | head -60
  echo "== $variant build status=$s"
  [ $s = 0 ] || rc=1
done
exit $rc

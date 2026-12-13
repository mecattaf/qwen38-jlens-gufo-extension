#!/usr/bin/env bash
set -uo pipefail
export W=${W:-/var/tmp/extension-tests}
[ -e $W/gpu-kit/STOP ] && { echo "STOP present"; exit 75; }
echo "waiting for ref.lock at $(date +%T)"
exec flock -w 3600 $W/locks/ref.lock bash -c '
  W=${W:-/var/tmp/extension-tests}
I=$W/qwen38-jlens/int
  rc=0
  for v in ${VARIANTS:-stock hs}; do
    echo "== ctest $v"
    systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 -- nice -n 10 \
      nix develop $W/sdk/checked-profile --command \
      ${RT:-runtime-test} -- env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
      ctest --test-dir $I/build-$v -R "^qwen38_jlens\." -E "hip_readout" --output-on-failure -V --timeout 1500 \
      > $I/logs/ctest-$v.log 2>&1
    s=$?; [ $s = 0 ] || rc=1
    grep -E "Test +#|tests passed|Total Test time|layer selection|skipped|FAIL|Skip" $I/logs/ctest-$v.log | sed -E "s/^[0-9]+: //" | head -60
    echo "== ctest $v status=$s"
  done
  exit $rc'

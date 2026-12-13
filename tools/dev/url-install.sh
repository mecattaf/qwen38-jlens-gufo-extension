#!/usr/bin/env bash
# Release check, off the GPU lane: install the published commit by URL into two empty stores, one per Gufo host (patched,
# stock), with the documented command. The GPU half is tools/payloads/qwen38-url-smoke.sh.
# Usage: url-install.sh <commit>   (variables: W, STORE_ROOT, SOURCE)
set -uo pipefail
COMMIT=${1:?commit}
W=${W:-/var/tmp/extension-tests}
S=${STORE_ROOT:-$W/qwen38-jlens/url-smoke}
SOURCE=${SOURCE:-https://github.com/mecattaf/qwen38-jlens-gufo-extension}
rc=0
for kind in hs stock; do
  case $kind in
    hs) G=$W/sdk/gufo-0.41.0-hslayers/bin/gufo; SDK=$W/sdk/gufo-0.41.0-hslayers-sdk/lib/gufo/sdk;;
    stock) G=$W/sdk/gufo-0.41.0/bin/gufo; SDK=$W/sdk/gufo-0.41.0-sdk/lib/gufo/sdk;;
  esac
  D=$S/$kind; rm -rf "$D"; mkdir -p "$D/home" "$D/store"
  s=$(date +%s)
  flock -w 3600 $W/locks/build.lock systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 -- nice -n 10 \
    ${RT:-runtime-test} -- env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CMAKE_BUILD_PARALLEL_LEVEL=24 \
    HOME="$D/home" GUFO_SDK_DIR="$SDK" GUFO_EXTENSIONS_DIR="$D/store" \
    "$G" extension install "$SOURCE@$COMMIT" --yes > "$D/install.log" 2>&1
  r=$?
  echo "install rc=$r seconds=$(( $(date +%s) - s ))" >> "$D/install.log"
  echo "$kind: $(tail -2 "$D/install.log" | tr '\n' ' ')"
  [ $r = 0 ] || rc=1
done
exit $rc

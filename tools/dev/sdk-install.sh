#!/usr/bin/env bash
# SDK route, each into its own empty store, from a CLEAN CLONE. Caller holds build.lock.
# MODSUFFIX=<s> installs into modules-<name><s> (so a store in use by a running job is left alone).
set -uo pipefail
W=${W:-/var/tmp/extension-tests}
I=$W/qwen38-jlens/int
S=$W/sdk
rc=0
rm -rf $I/clean; git clone -q "$REPO_URL" $I/clean || exit 1
[ -n "${REPO_REF:-}" ] && { git -C $I/clean checkout -q "$REPO_REF" || exit 1; }
echo "clean clone at $(git -C $I/clean rev-parse HEAD)"
install_one() {
  local name=$1 gufo=$2 sdk=$3
  local M=$I/modules-$name${MODSUFFIX:-}
  echo "== SDK install ($name): gufo $gufo sdk $sdk"
  rm -rf "$M"; mkdir -p "$M/home" "$M/store"
  local start=$(date +%s)
  systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 -- nice -n 10 \
    ${RT:-runtime-test} -- env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
    CMAKE_BUILD_PARALLEL_LEVEL=24 HOME="$M/home" GUFO_SDK_DIR="$sdk" GUFO_EXTENSIONS_DIR="$M/store" \
    "$gufo" extension install "$I/clean" --yes > "$I/logs/sdk-install-$name${MODSUFFIX:-}.log" 2>&1
  local s=$?
  echo "install status=$s in $(( $(date +%s) - start )) s: $(tail -1 "$I/logs/sdk-install-$name${MODSUFFIX:-}.log")"
  [ $s = 0 ] || { tail -40 "$I/logs/sdk-install-$name${MODSUFFIX:-}.log"; rc=1; return; }
  ${RT:-runtime-test} -- env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= HOME="$M/home" \
    GUFO_SDK_DIR="$sdk" GUFO_EXTENSIONS_DIR="$M/store" "$gufo" diagnose --section extensions --json \
    > "$I/logs/diagnose-$name${MODSUFFIX:-}.json" 2> "$I/logs/diagnose-$name${MODSUFFIX:-}.err"
  echo "diagnose status=$?; $(grep -o '"qwen38-jlens"[^}]*' "$I/logs/diagnose-$name${MODSUFFIX:-}.json" | head -2 | cut -c1-200)"
  echo "store: $M/store"; ls "$M/store"
}
install_one stock $S/gufo-0.41.0/bin/gufo $S/gufo-0.41.0-sdk/lib/gufo/sdk
install_one hslayers $S/gufo-0.41.0-hslayers/bin/gufo $S/gufo-0.41.0-hslayers-sdk/lib/gufo/sdk
exit $rc

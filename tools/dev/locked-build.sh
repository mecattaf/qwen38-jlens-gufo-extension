#!/usr/bin/env bash
set -uo pipefail
export W=${W:-/var/tmp/extension-tests}
[ -e $W/gpu-kit/STOP ] && { echo "STOP present; not building"; exit 75; }
avail=$(df --output=avail -BG /nix | tail -1 | tr -dc 0-9); [ "$avail" -ge 40 ] || { echo "only ${avail}G on /nix"; exit 74; }
echo "waiting for build.lock at $(date +%T)"
exec flock -w 3600 $W/locks/build.lock bash -c '
  W=${W:-/var/tmp/extension-tests}
I=$W/qwen38-jlens/int
  echo "build.lock taken at $(date +%T)"
  b=0; i=0
  if [ "${DO_BUILD:-1}" = 1 ]; then
  systemd-run --user --scope -q -p MemoryMax=32G -p MemorySwapMax=0 -- nice -n 10 \
    nix develop $W/sdk/checked-profile --command \
    env VARIANTS="${VARIANTS:-stock hs}" RECONFIGURE="${RECONFIGURE:-0}" bash $I/src/tools/dev/build.sh
  b=$?; fi
  if [ "${SDK_INSTALL:-1}" = 1 ]; then REPO_URL="$REPO_URL" bash $I/src/tools/dev/sdk-install.sh; i=$?; fi
  echo "locked-build: build=$b sdk-install=$i at $(date +%T)"
  exit $(( b | i ))'

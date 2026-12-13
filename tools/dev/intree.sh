#!/usr/bin/env bash
# qwen38-jlens qwen-source copy of sdk/bin/intree.sh: GUFO_SRC may name another Gufo tree
# (the v0.41.0-hidden-layers checkout). Otherwise unchanged.
#
# The extension SDK builds no tests; this route does. It follows the `checked`
# derivation: its $cmakeFlags plus what its preConfigure adds (vendored,
# offline Cargo config; the HIP standard libraries flag; ccache).
#
# Run it inside the cached `checked` development shell:
#   nix develop $W/sdk/checked-profile --command bash tools/dev/intree.sh SUBCOMMAND ...
#
#   configure EXT_DIR BUILD_DIR [cmake args...]
#   build     EXT_DIR BUILD_DIR [targets...]  default: every target named in
#             EXT_DIR/extension.json that this configuration defines;
#             parallelism ${JOBS:-16}
#   targets   EXT_DIR                         print extension.json's targets
#
# EXT_DIR and BUILD_DIR must be absolute. The Gufo checkout is shared and
# read-only; each agent uses its own BUILD_DIR. C and C++ objects share one
# ccache (HIP objects are not cached on Linux; cmake/CompilerCache.cmake).
set -euo pipefail

W=${W:-/var/tmp/extension-tests}
ROOT=$W/sdk
GUFO_SRC=${GUFO_SRC:-$ROOT/gufo-src}
# The ccache the checked derivation's preConfigure names.
CCACHE_BIN=/nix/store/j0yrxqvaka4xky3xca88jbnwzbp42lil-ccache-4.14.1/bin/ccache

die() { echo "intree.sh: $*" >&2; exit 2; }

[ -n "${cmakeFlags:-}" ] || die "not inside the checked dev shell (no \$cmakeFlags)"
[ $# -ge 2 ] || die "usage: intree.sh configure|build EXT_DIR BUILD_DIR [...] | targets EXT_DIR"

cmd=$1
EXT=$2
case "$EXT" in /*) ;; *) die "EXT_DIR must be absolute: $EXT" ;; esac
[ -f "$EXT/extension.json" ] || die "no $EXT/extension.json"

manifest_targets() {
  python3 -I -c 'import json, sys; print(" ".join(json.load(open(sys.argv[1]))["targets"]))' \
    "$EXT/extension.json"
}

if [ "$cmd" = targets ]; then
  manifest_targets
  exit 0
fi

[ $# -ge 3 ] || die "usage: intree.sh $cmd EXT_DIR BUILD_DIR"
B=$3
shift 3
case "$B" in /*) ;; *) die "BUILD_DIR must be absolute: $B" ;; esac

# Private HOME and Cargo config per build directory (the checked
# preConfigure writes the same config.toml under $TMPDIR).
export HOME=$B/home
export CARGO_HOME=$B/cargo-home
mkdir -p "$HOME" "$CARGO_HOME"
cat > "$CARGO_HOME/config.toml" <<'CARGO_CONFIG'
[source.crates-io]
replace-with = "vendored-sources"
[source.vendored-sources]
directory = "/nix/store/lpds6gvhlsn386b4viprzzlz7jgnf38s-cargo-vendor-dir"
[net]
offline = true
CARGO_CONFIG

# Shared compiler cache, settings as in the checked preConfigure (no
# world-writable umask: only this user builds here).
export CCACHE_DIR=$ROOT/ccache
export CCACHE_COMPILERCHECK=content
export CCACHE_MAXSIZE=6G
export CCACHE_NOHASHDIR=true
mkdir -p "$CCACHE_DIR"

peak() {
  local cg
  cg=$(cut -d: -f3 /proc/self/cgroup)
  if [ -r "/sys/fs/cgroup$cg/memory.peak" ]; then
    echo "intree.sh: cgroup $cg memory.peak=$(cat "/sys/fs/cgroup$cg/memory.peak") bytes"
  fi
}

case "$cmd" in
configure)
  echo "intree.sh: gufo $(git -C "$GUFO_SRC" rev-parse HEAD) ext $EXT build $B"
  echo "intree.sh: cmake=$(command -v cmake) ($(cmake --version | head -1))"
  # shellcheck disable=SC2086  # $cmakeFlags is a word list by design
  cmake -S "$GUFO_SRC" -B "$B" $cmakeFlags \
    "-DCMAKE_HIP_STANDARD_LIBRARIES=-lstdc++ -lm" \
    "-DGUFO_CCACHE_PROGRAM=$CCACHE_BIN" \
    "-DGUFO_SDK_INSTALL_DIR=$B/outputs/sdk/lib/gufo/sdk" \
    "-DGUFO_EXTENSION_DIRS=$EXT" \
    "$@"
  ;;
build)
  if [ $# -gt 0 ]; then
    wanted="$*"
  else
    wanted=$(manifest_targets)
  fi
  targets=""
  for t in $wanted; do
    if ninja -C "$B" -t query "$t" >/dev/null 2>&1; then
      targets="$targets $t"
    else
      echo "intree.sh: skipping $t (not defined by this configuration)" >&2
    fi
  done
  [ -n "$targets" ] || die "no buildable targets"
  echo "intree.sh: building$targets with -j${JOBS:-16}"
  start=$(date +%s)
  status=0
  # shellcheck disable=SC2086
  cmake --build "$B" --parallel "${JOBS:-16}" --target $targets || status=$?
  echo "intree.sh: build status=$status in $(( $(date +%s) - start )) s"
  "$CCACHE_BIN" --show-stats 2>/dev/null | grep -E 'Hits|Misses|Cache size' || true
  peak
  exit "$status"
  ;;
*)
  die "unknown subcommand: $cmd"
  ;;
esac

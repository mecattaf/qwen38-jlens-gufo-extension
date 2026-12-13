#!/usr/bin/env bash
# Publication scrub: prints every tracked line (and every historic one with --history) that names an internal host, a home
# or notes path, a work-session path or a personal name. Exit 0 = nothing found. The patterns are assembled from pieces so
# that this file does not match itself.
set -uo pipefail
cd "$(dirname "$0")/../.."
p1='str''ix-(coord|work)|fleet''-exec|/home/[a-z]|/per''sist/|/mnt/na''s|gufoext-n''ight|(^|[^r])/tmp/gufo|journ''al/|dot''files|ra''wa-care|runtime-test -- /home'
p2='\bto''m\b|to''mmaf|thom''as@|mecattaf\.dev'
pat="($p1|$p2)"
rc=0
echo "== tracked files"
if git grep -n -I -i -E "$pat" -- . ':!LICENSES' ':!tools/dev/scrub-check.sh'; then rc=1; fi
if [ "${1:-}" = "--history" ]; then
  echo "== history (commits that contain a match)"
  hits=0
  for c in $(git rev-list --all); do
    if git grep -q -I -i -E "$pat" "$c" -- . ':!LICENSES' ':!tools/dev/scrub-check.sh' 2>/dev/null; then
      hits=$((hits + 1)); [ $hits -le 40 ] && echo "$c"
    fi
  done
  [ $hits = 0 ] || rc=1
fi
exit $rc

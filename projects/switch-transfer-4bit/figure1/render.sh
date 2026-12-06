#!/bin/bash
# Figure 1 for switch-transfer-4bit: rebuild figure1.html from the run's data and render it with the blog's renderer.
# Usage (from the project dir): bash figure1/render.sh <athanorscience.com clone> [extra gen.py args]
set -euo pipefail
BLOG=$(cd "$1" && pwd); shift
HERE=$(cd "$(dirname "$0")" && pwd)
PROJ=${PROJ:-$HERE/..}
PY=${PY:-$PROJ/.venv/bin/python}
[ -x "$PY" ] || PY=python3
"$PY" "$HERE/gen.py" --project "$PROJ" --out "$BLOG/assets/figures/switch-transfer-4bit-fig1/figure1.html" "$@"
cd "$BLOG"
[ -d _thumbs/node_modules ] || (cd _thumbs && npm ci)
CHROME="$(ls -d ~/Library/Caches/ms-playwright/chromium-*/chrome-mac*/*.app/Contents/MacOS/* | head -1)"
for try in 1 2 3 4; do
  if CHROME_PATH="$CHROME" perl -e 'alarm shift; exec @ARGV' 300 node _thumbs/figure1.mjs switch-transfer-4bit-fig1 | tee /tmp/owain-render.log | grep -q '^rendered'; then
    break
  fi
  echo "render try $try failed" >&2
  [ $try = 4 ] && exit 1
done
md5 -q assets/figures/switch-transfer-4bit-fig1/figure1.png
echo "figure1_alt: \"$(cat "$HERE/alt.txt")\""

#!/bin/bash
# Figure 1 for list-free-trigger: rebuild figure1.html from the run's data and render it with the blog's renderer.
# Usage: bash figure1/render.sh <blog root (athanorscience.com clone, or a scratch copy with _thumbs/)> [gen.py args]
# Env: PROJ (project dir, default ..), ID (figure id, default list-free-trigger-fig1)
set -euo pipefail
BLOG=$(cd "$1" && pwd); shift
HERE=$(cd "$(dirname "$0")" && pwd)
PROJ=${PROJ:-$HERE/..}
ID=${ID:-list-free-trigger-fig1}
python3 "$HERE/gen.py" --project "$PROJ" --out "$BLOG/assets/figures/$ID/figure1.html" "$@"
cd "$BLOG"
[ -d _thumbs/node_modules ] || (cd _thumbs && npm ci)
CHROME="$(ls -d ~/Library/Caches/ms-playwright/chromium-*/chrome-mac*/*.app/Contents/MacOS/* | head -1)"
CHROME_PATH="$CHROME" node _thumbs/figure1.mjs "$ID"
md5 -q "assets/figures/$ID/figure1.png"
echo "figure1_alt: \"$(cat "$HERE/alt.txt")\""

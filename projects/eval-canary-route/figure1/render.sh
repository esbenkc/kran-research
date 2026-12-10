#!/bin/bash
# Owain: rebuild figure1.html from the run's data and render it with the blog's renderer.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
BLOG=${BLOG:-/Users/esben/work/defense-1210-eval-canary-route/athanorscience.com}
PROJ=${PROJ:-/Users/esben/work/defense-1210-eval-canary-route/kran-research/projects/eval-canary-route}
ID=eval-canary-route-fig1
python3 "$HERE/gen.py" --project "$PROJ" --out "$BLOG/assets/figures/$ID/figure1.html" "$@"
cd "$BLOG"
[ -d _thumbs/node_modules ] || (cd _thumbs && npm ci --silent)
CHROME="$(ls -d ~/Library/Caches/ms-playwright/chromium-*/chrome-mac*/*.app/Contents/MacOS/* | head -1)"
before=$(md5 -q "assets/figures/$ID/figure1.png" 2>/dev/null || echo none)
CHROME_PATH="$CHROME" perl -e 'alarm shift; exec @ARGV' 300 node _thumbs/figure1.mjs "$ID"
after=$(md5 -q "assets/figures/$ID/figure1.png")
echo "md5 $before -> $after"

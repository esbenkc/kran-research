#!/bin/bash
# Owain: rebuild figure1.html from the run's data and render it with the blog's renderer.
# Usage: render.sh <blog root> [gen.py args]
set -euo pipefail
BLOG=$(cd "$1" && pwd); shift
HERE=$(cd "$(dirname "$0")" && pwd)
PROJ=${PROJ:-/Users/esben/work/oracle-1210-blind-trigger/kran-research/projects/blind-trigger}
ID=${ID:-blind-trigger-fig1}
"$PROJ/.venv/bin/python" "$HERE/gen.py" --project "$PROJ" --out "$BLOG/assets/figures/$ID/figure1.html" "$@"
cd "$BLOG"
CHROME="$(ls -d ~/Library/Caches/ms-playwright/chromium-*/chrome-mac*/*.app/Contents/MacOS/* | head -1)"
before=$(md5 -q "assets/figures/$ID/figure1.png" 2>/dev/null || echo none)
CHROME_PATH="$CHROME" perl -e 'alarm shift; exec @ARGV' 300 node _thumbs/figure1.mjs "$ID"
after=$(md5 -q "assets/figures/$ID/figure1.png")
echo "md5 $before -> $after"

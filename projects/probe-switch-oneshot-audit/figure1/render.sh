#!/bin/sh
# Render Figure 1 with the blog's own renderer. Usage: [FINAL=1] [PREVIEW=1] [STATUS=...] [PROJ=...] BLOG=<blog clone> figure1/render.sh
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
ID=probe-switch-oneshot-audit-fig1
mkdir -p "$BLOG/assets/figures/$ID"
python3 "$HERE/gen.py" "$BLOG/assets/figures/$ID/figure1.html"
CHROME_PATH="$(ls -d ~/Library/Caches/ms-playwright/chromium-*/chrome-mac*/*.app/Contents/MacOS/* | head -1)"
export CHROME_PATH
(cd "$BLOG" && node _thumbs/figure1.mjs "$ID")

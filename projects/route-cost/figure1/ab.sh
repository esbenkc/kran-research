#!/bin/bash
# ab.sh V...: render text_<V>.json, copy to <V>.png, gate n=${N:-8} vs blog-owain/_notes/route-cost.md
cd /Users/esben/work/defense-1203-reach-law-mini/swarm-defense-1203-reach-law-mini
CP="$(ls -d ~/Library/Caches/ms-playwright/chromium-*/chrome-mac*/*.app/Contents/MacOS/* | head -1)"
for v in "$@"; do
  python3 figure1/gen.py --proj kr-owain/projects/route-cost --out blog-owain/assets/figures/route-cost-fig1 --text figure1/text_$v.json >/dev/null || exit 1
  (cd blog-owain && CHROME_PATH="$CP" node _thumbs/figure1-local.mjs route-cost-fig1 | grep -q rendered) || { echo "render failed $v"; continue; }
  cp blog-owain/assets/figures/route-cost-fig1/figure1.png figure1/$v.png
done
cd figure1
for v in "$@"; do ( with-model-keys python3 gatepng.py $v.png ../blog-owain/_notes/route-cost.md ${N:-8} 2>&1 | cut -c1-600 > gate_$v.txt; echo "$v $(md5 -q $v.png | cut -c1-8) $(tail -1 gate_$v.txt)" ) & done; wait

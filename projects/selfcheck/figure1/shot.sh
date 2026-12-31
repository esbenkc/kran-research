#!/bin/bash
# shot.sh IN.html OUT.png: quick local look, not the shipped render
C=$(ls ~/Library/Caches/ms-playwright/chromium_headless_shell-1260/*/chrome-headless-shell|head -1)
"$C" --headless --screenshot="$2" --window-size=1200,${3:-1300} --hide-scrollbars --virtual-time-budget=4000 "file://$1" >/dev/null 2>&1

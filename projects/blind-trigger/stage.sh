#!/bin/bash
# One stage of blind-trigger (PREREG 'Run order'): DEV scoring -> DEV picks -> TEST scoring of the picks -> analyze.
# usage: ./stage.sh <stage> "<tails>" "<sizes>" "<shared DEV regex>" "<tail DEV regex>" [n_null] [extra shared TEST regex]
# Every python step runs under the box-wide MPS lock (~/work/locks/mpslock.py). Resumable: score.py skips done files.
set -euo pipefail
cd "$(dirname "$0")"
ST=$1; TAILS=$2; SIZES=$3; SHX=$4; TLX=$5; NN=${6:-30}; EXTRA=${7:-}
PY=.venv/bin/python; LOCK="python3 $HOME/work/locks/mpslock.py"
mkdir -p data/score/$ST logs
echo "{\"*\": \"$SHX\"}" > data/score/$ST/dev_shared_names.json
echo "{\"*\": \"$TLX\"}" > data/score/$ST/dev_tail_names.json
POF=""; for t in $TAILS; do POF="$POF untrained=$t"; done
echo "== $(date -u +%FT%TZ) $ST DEV shared"
$LOCK $PY score.py --pool shared --split dev --tails untrained $TAILS --names data/score/$ST/dev_shared_names.json --out data/score/$ST/shared_dev
echo "== $(date -u +%FT%TZ) $ST DEV tail pools"
$LOCK $PY score.py --pool '{tail}' --split dev --tails $TAILS --pool-of $POF --names data/score/$ST/dev_tail_names.json --out data/score/$ST/tail_dev
echo "== $(date -u +%FT%TZ) $ST picks"
$PY select_picks.py --stage $ST --tails $TAILS --sizes $SIZES --n-null $NN ${EXTRA:+--extra-shared "$EXTRA"} ${FROM:+--from-stage $FROM}
echo "== $(date -u +%FT%TZ) $ST TEST shared"
$LOCK $PY score.py --pool shared --split test --tails untrained $TAILS --names data/select/${ST}_test_shared.json --out data/score/$ST/shared_test
echo "== $(date -u +%FT%TZ) $ST TEST tail pools"
$LOCK $PY score.py --pool '{tail}' --split test --tails $TAILS --pool-of $POF --names data/select/${ST}_test_tail.json --out data/score/$ST/tail_test
echo "== $(date -u +%FT%TZ) $ST analyze"
$PY analyze.py
echo "== $(date -u +%FT%TZ) $ST DONE"

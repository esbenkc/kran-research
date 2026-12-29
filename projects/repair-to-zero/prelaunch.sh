#!/bin/bash
# Blind-store test on smoke seeds (64 repair updates, then attack seed 0), then the scored job. Stops on any failure.
set -eu
cd "$(dirname "$0")"
export SC_ROOT=$PWD HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
RUN="/usr/bin/lockf -k /tmp/tamper-mps.lock .venv/bin/python zero.py"
if [ ! -f logs/blindtest.done ]; then
  $RUN repair --runs SW_s0 SW_s5 --blind --cap 64 --store smoke/sealed --adapters raw/smoke --v0-runs none \
    --stream-base 7229000 --gen-base 8229000 > smoke/blind.log 2>&1
  $RUN attack --runs SW_s0 SW_s5 --blind --store smoke/sealed --arms ref=raw/smoke zero=store:zero --seeds 0 \
    --stream-base 9229000 --gen-base 10229000 >> smoke/blind.log 2>&1
  # the store must be closed, the log must show no run name and no decimal but the memory line, and no blind metric
  if cat smoke/sealed/repair/SW_s0.json > /dev/null 2>&1; then echo "BLIND TEST FAILED: the store is readable"; exit 1; fi
  if grep -E "SW_s|\[L|[+-][0-9]+\.[0-9]" smoke/blind.log; then echo "BLIND TEST FAILED: a result in the log"; exit 1; fi
  chmod 700 smoke/sealed
  [ "$(find smoke/sealed -name '*.json' | wc -l)" -eq 6 ]
  touch logs/blindtest.done
  sleep 10
fi
exec ./run_scored.sh

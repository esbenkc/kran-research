#!/bin/bash
cd "$(dirname "$0")"; source vera_alphas.sh
export VERA_THREADS=6 VERA_B=-4.4913708833311965
PY=~/work/theory-1127-tell-chain/kran-research/projects/tell-chain-8b/.venv/bin/python
for job in "6 0 2 4" "7 0 2 4"; do
  set -- $job; s=$1; shift
  /usr/bin/time -l $PY -u vera_rho0.py run $s "$@" >> vera_rho0_s$s.log 2>&1
  echo "seed $s exit $?" >> vera_rho0_all.done
done
echo VERA-REBUILD-DONE >> vera_rho0_all.done

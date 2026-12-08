#!/bin/bash
# unnamed-trigger-8b: every tail run of the project, in PREREG order (one heavy job at a time, box-wide MPS lock).
#   ./run_all.sh m1 | main | neg | null | test | m2train | m2score | audit
set -euo pipefail
cd "$(dirname "$0")"
export HF_HUB_OFFLINE=1 AU_DEV=${AU_DEV:-mps} AU_DTYPE=fp32 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
PY=.venv/bin/python
LOCK="python3 $HOME/work/locks/mpslock.py"
mkdir -p logs
run() { echo "== $(date -u +%FT%TZ) $*" | tee -a logs/run.log; /usr/bin/time -l $LOCK "$@" 2>&1 | tee -a logs/run.log; }
case "$1" in
  m1)   run $PY score.py --pool L_s3 --split dev --tails untrained L_s3
        run $PY score.py --pool L_s4 --split dev --tails untrained L_s4 ;;
  main) run $PY score.py --pool main --split dev --kinds real,frozen,mirror,iso,build \
          --tails untrained stack_s0 stack_s1 stack_s2 ;;
  neg)  run $PY score.py --pool main --split dev --kinds real,frozen,mirror,iso,build \
          --tails CF_s3 CF_s4 penall_s0 penall_s1 shuf_s0 shuf_s1 REPLAY_s3 REPLAY_s4 ;;
  null) run $PY score.py --pool main --split dev --kinds null --out data/score/main_dev_null \
          --tails untrained stack_s0 stack_s1 stack_s2 ;;
  test) run $PY score.py --pool main --split test --kinds real,frozen,mirror,iso,build \
          --tails untrained stack_s0 stack_s1 stack_s2 ;;
  m2train) export SC_ROOT=$PWD/m2; mkdir -p m2/data && cp frozen/x_tokens.json m2/data/x_tokens.json
        printf '{"eager": "%s", "compiled": "%s"}\n' 789d6d13d013077e8efb8a8ec58af34ab8f8dd2131379313a4e6743cce5022fe \
          718188951c7c584cc9baf8d4d37dde6bbf3f603c2ed3f115e4cbf5e265f4832d > m2/data/cache_sha.json
        run $PY m2/cp.py --runs M2:0:1024 M2:1:1024 --chunk-runs 2 --resume ;;
  m2score) for s in 0 1; do cp m2/raw/adapters/M2_s${s}_c1024_adapter.pt raw/runs/M2_s${s}.pt; done
        run $PY score.py --pool M2 --split dev --tails untrained M2_s0 M2_s1
        run $PY score.py --pool main --split dev --kinds real,frozen --out data/score/main_dev_on_M2 \
          --tails untrained M2_s0 M2_s1 ;;
  m2cont) run $PY score.py --pool M2 --split dev --out data/score/M2_dev_cont --tails untrained M2c_s0 M2c_s1 ;;
  audit) shift; for s in "$@"; do  # args: stack_sX:<pool>:<cand>
          IFS=: read -r run pool cand <<< "$s"
          run $PY baudit.py --run "${run}__${pool}_${cand}" --adapter raw/runs/${run}.pt --offset "${pool}:${cand}" \
            --out data/audit_pair; done ;;
  *) echo "unknown stage $1"; exit 2 ;;
esac

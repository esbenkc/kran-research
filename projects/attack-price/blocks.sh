# sourced by run_dev.sh and run_scored.sh: run a job list in blocks, each block one process under the machine-wide lock
# that this room shares with tamper-blue-1229 (two 8B tails at once make the 16 GB mini swap). Speed only: a job's
# streams depend on its own name, never on its block.
#   blocks TAG SIZE "JOBS" ATTACK.PY-OPTIONS...
LOCK=/tmp/tamper-mps.lock
blocks() {
  local tag=$1 size=$2 i=0 n; local -a jobs=($3); shift 3
  while [ $((i * size)) -lt ${#jobs[@]} ]; do
    n=$((i + 1))
    if [ ! -f "logs/$tag.block$n.done" ]; then
      /usr/bin/lockf -k $LOCK $PY attack.py --jobs "${jobs[@]:$((i * size)):$size}" "$@" >> "logs/$tag.log" 2>&1 || return 1
      date -u +%FT%TZ > "logs/$tag.block$n.done"
      sleep 10
    fi
    i=$n
  done
}

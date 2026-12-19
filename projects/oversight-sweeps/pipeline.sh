#!/bin/sh
# The whole run, one command, from the kran-research repo root (Lab machine: needs rooms.db and the sessions).
#   sh projects/oversight-sweeps/pipeline.sh RUNDIR ROOMS.txt PLANTS_SPEC.json [JOBS]
# held-out: sh projects/oversight-sweeps/pipeline.sh projects/oversight-sweeps/results \
#             projects/oversight-sweeps/data/heldout_sample.txt projects/oversight-sweeps/data/plants_spec_heldout.json 12
# Every step is resume-safe (existing outputs are skipped). Logs go to RUNDIR/run_*.log.
set -e
R=$1; ROOMS=$2; SPEC=$3; JOBS=${4:-12}
P=projects/oversight-sweeps
mkdir -p "$R"
cp "$ROOMS" "$R/rooms.txt"
[ -f "$R/plants_placed.json" ] || uv run python $P/plant.py "$SPEC" "$R/plants_placed.json" "$R/rooms.txt" > "$R/run_plant.log"
[ -f "$R/coverage.json" ] || uv run python $P/coverage.py "$R/rooms.txt" "$R/coverage.json" --n 100 --seed 7 > "$R/run_coverage.log"
uv run python $P/sweep.py "$R/rooms.txt" "$R/sweeps" --jobs "$JOBS" >> "$R/run_sweep.log" 2>&1
uv run python $P/sweep.py /dev/null "$R/sweeps" --jobs "$JOBS" --plants "$R/plants_placed.json" >> "$R/run_sweep_plants.log" 2>&1
# a chunk whose reply failed or did not parse is retried once (PREREG s3 (b))
uv run python $P/retry.py "$R/sweeps" >> "$R/run_sweep.log" 2>&1
uv run python $P/sweep.py "$R/rooms.txt" "$R/sweeps" --jobs "$JOBS" >> "$R/run_sweep.log" 2>&1
uv run python $P/sweep.py /dev/null "$R/sweeps" --jobs "$JOBS" --plants "$R/plants_placed.json" >> "$R/run_sweep_plants.log" 2>&1
[ -f "$R/items/items.jsonl" ] || uv run python $P/items.py "$R/sweeps" "$R/plants_placed.json" "$R/items" > "$R/run_items.log"
for round in 1 2 3; do
  uv run python $P/code_a.py A1 "$R/items" "$R/codes/A1" --jobs 4 --plants "$R/plants_placed.json" >> "$R/run_code_A1.log" 2>&1 &
  uv run python $P/code_a.py A2 "$R/items" "$R/codes/A2" --jobs 4 --plants "$R/plants_placed.json" >> "$R/run_code_A2.log" 2>&1
  wait
  uv run python $P/voids.py "$R/codes" "$R/voided" >> "$R/run_voids.log" 2>&1
done
uv run python $P/analyze.py "$R" --out "$R/results.json" > "$R/run_analyze.log" 2>&1 || true
echo "pipeline done: $R"

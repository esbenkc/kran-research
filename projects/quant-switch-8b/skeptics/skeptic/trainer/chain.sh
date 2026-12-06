#!/bin/bash
cd "$(dirname "$0")/.."
for job in "stack 0" "stack 1" "stack 2" "penall 0"; do
  set -- $job
  echo "$(date -u +%T) BEGIN $1 $2"
  nice -n 5 /usr/bin/time -l uv run python vera_trainer.py $1 $2 40 trainer/$1_s$2.json mps > trainer/$1_s$2.log 2>&1
  echo "$(date -u +%T) END $1 $2 exit $?"
done

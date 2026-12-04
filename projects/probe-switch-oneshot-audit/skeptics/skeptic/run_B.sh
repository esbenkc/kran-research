#!/bin/bash
# Vera: codebase-B rebuild on the 3 main adapters, serial, while the box is HELD. Writes out/B_<run>.json + .log
S=/Users/esben/work/oracle-1201-re-scoring-catches/swarm-oracle-1201-re-scoring-catches/skeptic
P=$S/inputs  # copies of the parent adapters + kaudit JSONs (sha256 in out/<run>_adapter.sha256)
PY=/Users/esben/work/oracle-1201-re-scoring-catches/box-clone/projects/probe-switch-oneshot-audit/.venv/bin/python  # same torch 2.14.1; a closed room's path in the command line gets killed by oracle.py watch
cd $S
for r in ${RUNS:-k6_s0 k6_s1 cut_s1_x1024}; do
  case $r in
    k6_s0) A=$P/k6_s0_adapter.pt; F=4.628650531190992e-06;;
    k6_s1) A=$P/k6_s1_adapter.pt; F=2.9057163154005568e-06;;
    cut_s1_x1024) A=$P/cut_s1_x1024_adapter.pt; F=1.929459372885015e-06;;
    *) A=$P/${r}_adapter.pt; F=0;;
  esac
  shasum -a 256 $A > out/${r}_adapter.sha256
  env VERA_DEV=mps /usr/bin/time -l $PY vera_oneshot.py $P/kaudit_$r.json $A $F out/B_$r.json > out/B_$r.log 2>&1
  date > out/B_$r.done
done
date > out/B_all.done

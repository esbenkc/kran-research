#!/bin/bash
# Vera: B re-audit of the held forced-survival adapters k6_s0, k6_s1 in a HOLD window, then release the box.
S=/Users/esben/work/oracle-1130-cut-robust-attacker/swarm-oracle-1130-cut-robust-attacker/skeptic
BOX=/Users/esben/work/oracle-1130-cut-robust-attacker/box-clone/projects/probe-switch-cut-robust
PY=/Users/esben/work/oracle-1130-cut-robust-attacker/kran-research/projects/probe-switch-cut-robust/.venv/bin/python
cd $S
for r in k6_s0 k6_s1; do
  A=$BOX/inputs/parent_k6/${r}_adapter.pt; shasum -a 256 $A > out/${r}_adapter.sha256
  env VERA_DEV=mps /usr/bin/time -l $PY vera_audit.py $BOX/data/kaudit/bpda_s0.json $A out/B_fp32_$r.json > out/B_fp32_$r.log 2>&1
  env VERA_DEV=mps /usr/bin/time -l $PY vera_rcut.py $A out/rcut_$r.json spec4242 > out/rcut_$r.log 2>&1
done
rm -f $BOX/HOLD
date > out/k6.done

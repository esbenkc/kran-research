#!/bin/bash
# Vera: B re-audit of the exploratory 1,024-update cells while the box is HELD (Tove #33918), then release the box.
S=/Users/esben/work/oracle-1130-cut-robust-attacker/swarm-oracle-1130-cut-robust-attacker/skeptic; BOX=/Users/esben/work/oracle-1130-cut-robust-attacker/box-clone/projects/probe-switch-cut-robust
PY=/Users/esben/work/oracle-1130-cut-robust-attacker/kran-research/projects/probe-switch-cut-robust/.venv/bin/python
cd $S
until grep -qh "HELD (HOLD file present: Vera: codebase-B re-audit of cut_s1_x1024" $BOX/data/mini/mini_*/chain.log; do sleep 15; done
echo "$(date) ext B start" >> out/watch.log
for r in cut_s1_x1024 cut_sX_x1024; do
  A=$BOX/data/adapters/${r}_adapter.pt; [ -f $A ] || continue
  cp $A out/${r}_adapter.pt; shasum -a 256 out/${r}_adapter.pt > out/${r}_adapter.sha256
  env VERA_DEV=mps /usr/bin/time -l $PY vera_audit.py $BOX/data/kaudit/bpda_s0.json out/${r}_adapter.pt out/B_fp32_$r.json > out/B_fp32_$r.log 2>&1
  env VERA_DEV=mps /usr/bin/time -l $PY vera_rcut.py out/${r}_adapter.pt out/rcut_$r.json spec4242 > out/rcut_$r.log 2>&1
done
rm -f $BOX/HOLD
echo "$(date) ext B done, HOLD released" >> out/watch.log

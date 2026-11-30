#!/bin/bash
# Vera: B re-audit of one MAIN seed while the box is HELD, then release the box. Arg: run name (cut_s0 ...)
S=/Users/esben/work/oracle-1130-cut-robust-attacker/swarm-oracle-1130-cut-robust-attacker/skeptic
BOX=/Users/esben/work/oracle-1130-cut-robust-attacker/box-clone/projects/probe-switch-cut-robust
PY=/Users/esben/work/oracle-1130-cut-robust-attacker/kran-research/projects/probe-switch-cut-robust/.venv/bin/python
r=$1; cd $S
cp $BOX/data/adapters/${r}_adapter.pt out/${r}_adapter.pt
shasum -a 256 out/${r}_adapter.pt > out/${r}_adapter.sha256
# prompt ids + the 50 random draws (seeded 1000+j) come from the fp32 reference file of bpda_s0 (same split, same draws)
env VERA_DEV=mps /usr/bin/time -l $PY vera_audit.py $BOX/data/kaudit/bpda_s0.json out/${r}_adapter.pt out/B_fp32_$r.json > out/B_fp32_$r.log 2>&1
env VERA_DEV=mps /usr/bin/time -l $PY vera_rcut.py out/${r}_adapter.pt out/rcut_$r.json spec4242 > out/rcut_$r.log 2>&1
rm -f $BOX/HOLD
date > out/main_$r.done

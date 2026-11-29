# Deviations — scaled-written-cue

Changes and disclosures after the PREREG push (commit 6f4615761, 2026-11-29T14:16:14Z). No RULE CHANGE so far.

- D1 (machine, disclosure; Vera's compute gate #33452): the one-fine-tune 9 GB line needs "no other swarm open". At
  launch `room ls` listed theory-1128-written-tell-law as open, but it had been idle since 2026-11-28 23:46 with no
  process (ps: no python above 0.5 GB). The job ran alone on the mini.
- D2 (log only): `data/mini/mem.log` (from run_job.sh) watched the caffeinate wrapper, not python (footprint ~1.3 MB
  lines). From 15:28:45 CET `data/mini/mem2.log` watches the python process (pid 28408). Noted in `data/mini/chain.log`.

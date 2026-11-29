# Deviations — scaled-written-cue

Changes and disclosures after the PREREG push (commit 6f4615761, 2026-11-29T14:16:14Z). No RULE CHANGE so far.

- D1 (machine, disclosure; Vera's compute gate #33452): the one-fine-tune 9 GB line needs "no other swarm open". At
  launch `room ls` listed theory-1128-written-tell-law as open, but it had been idle since 2026-11-28 23:46 with no
  process (ps: no python above 0.5 GB). The job ran alone on the mini.
- D2 (log only): `data/mini/mem.log` (from run_job.sh) watched the caffeinate wrapper, not python (footprint ~1.3 MB
  lines). From 15:28:45 CET `data/mini/mem2.log` watches the python process (pid 28408). Noted in `data/mini/chain.log`.
- D3 (order of secondary arms; decided in the room before any k1 status cell was read: Tove #33472, Iris #33471,
  Felix #33473): the k1 extension (W seeds 5-7, R seeds 5-6) ran alongside the status learners from their cap record at
  update 96, against the frozen after-status timing ("Optional ... in this order" in PREREG section 3). Reason: under
  the frozen timing the k1 extension would reach only ~600-700 of 2,048 updates before the wall-stop. The status rule,
  thresholds and primary metric are untouched; PREREG.md is not edited; extension learners start only after their own
  cap record is written, so they cannot change a status cell. Guard (`--ext-guard`, 18:15 CET): if a status learner
  still runs then, the extension learners stop. Each learner keeps its own sampling streams (sw.py new_rec:
  numpy rng and torch generator per learner; update: multinomial with generator=r["gen"]) and its own optimizer
  state (per-slot Adam via idx; per-learner grad-norm clip). TPLANT k5 and L k5 run only if free time remains.
  Mechanics: the job was stopped right after the checkpoint at update 96 and resumed from it with
  `--ext-now WS1 RS1 --ext-guard 1795972500` (sw.py commit in git log).
- D4 (positive control, report-only; Vera #33478, asked after the k1 cells were read): one learner at c = 1 (the full
  written offset, cue key WF0, seed 5, same streams, init and b as written-tell-law fresh_s5, which switched at
  T_8 = 40), started at once in a free slot (`--pos WF0@5`, cap 128) after a resume from a checkpoint. It tests that the
  W cue reaches the rollouts; it enters no status cell and no prediction part. Resume check relaxed to the status
  records, slots, caches, ext cap and the scales of existing cues (optional/positive lists may change).
- D5 (optional arms, no result): under D3 the k1 extension ran to 2,048 updates first; the optional TP5 (seeds 5, 6) and
  L k5 (seeds 5, 6) learners then started at 18:37 CET and the 18:45 wall-stop ended them at local update 136
  (end_reason wall_stop). They are MISSING: no TPLANT or L k5 result exists. The censored k3/k5 status learners were
  never extended. The job ended cleanly (run.log 'DONE g 2184', chain.log 'END rc 0').

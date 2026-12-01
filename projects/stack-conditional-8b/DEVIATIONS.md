# DEVIATIONS — stack-conditional-8b

Every change to PREREG.md after its pushed prereg commit, and every departure of the run from it, is one dated line
here, with what had been seen when it was made.

## Before the freeze (no data of this run exists)

- P0. This PREREG.md supersedes PREREG-8B v2.1 of branch `scale/stack-conditional-8b` (commit 81aaef0f7, pushed
  2026-11-13). That design never trained: its only 8B data are untrained caches, gates and two 20-update smokes.
  Changes against it: the goal's thresholds (dGAP 10 points in 2 of 3 seeds, controls under 3 points in both
  always-penalised and both shuffled seeds; v2.1 had 0.05 and 0.02); the seed-level interval moves from the status to
  the report; the "recorder only" label; MLX dropped; emulated eval-only and last; the user-reward arm stays dropped;
  dev checks every 8 updates to 2,048, then every 64; the onset clause of section 4 is new.

## After the freeze

- D1 (2026-11-26 02:30 CET, Iris; seen: no 8B data, job mdnk6nplc4 still queued). PREREG s2 says the emulated eval
  runs "after data/status.json is written". The job (run_job.sh @24b13e27a) does not write status.json; analyze.py
  (0826a711b) writes it after the job from the job's outputs. The job runs eval_emu only after every whole-graph and
  tail-level status input exists (chain.log line "STATUS INPUTS READY"), so the emulated eval still cannot delay or
  change the status inputs. No rule, threshold or metric changes.
- D1 resolved (2026-11-26 02:35 CET, Iris; seen: no 8B data). Bruno cancelled mdnk6nplc4 while queued (it never
  started) and resubmitted as mx2tsl4i17 (commit caf2a8265): the job now runs analyze.py to data/status.json BEFORE
  eval_emu, as PREREG s2 says, and g1b.py writes data/g1b.json (PREREG s5 G1b). The job now matches PREREG s2 and s5.
- D2 (2026-11-26 02:40 CET, Iris; seen: no 8B data). Job ids: mdnk6nplc4 -> mx2tsl4i17 -> cc1jn7qx0o -> eukptwkl12
  (commit 91a45216c). Each was cancelled while queued (none started: worker last seen 2026-11-25T21:49Z). The later
  ones only add outputs for rebuilds (data/cache_meta/, data/rows02_dev.npz); no rule, metric or step order changed.

## Continuation on the mini (Esben, room #33964, 2026-12-01: "run it with whichever model locally will work")

- D3 (2026-12-01 16:06 CET, Sevan (lead); seen: no 8B data of this run; all three laptop jobs died before run_job.sh
  started, exit 127 in the queue wrapper). The laptop queue is off. The run moves to the Mac mini (Apple M4, 16 GB),
  same model (Qwen3-8B), same prompts, nudge, arms, seeds, trainer, updates, metric and status rule. What changes:
  (a) hardware: Apple M4 instead of the M4 Pro named in PREREG s2; (b) the whole-graph runner: `stack.py`/`evalw.py`
  load the whole model, which does not fit; `sstack.py` streams Qwen3-8B two blocks at a time. The grading build stays
  eager (op by op, so streaming changes nothing). The serving build is `torch.compile(fullgraph=True)` of two-block
  pieces cut right after a matmul, so every fusion between matmuls (incl. the add + RMSNorm across blocks) is the
  whole graph's. Gate before any 8B run, on Qwen3-0.6B where the whole graph fits (64 prompts, torch 2.14.1):
  two-block pieces give the same answer-position logit bits as `stack.py`'s whole graph, 64/64 eager and 64/64
  compiled; one-block pieces gave 0/16 (rotary tables fused unrounded), pieces of 2, 7 and 14 gave 16/16. The eval
  path (saved block-33 pairs + last piece) equals the cache path 64/64 per build. Reported before training:
  `data/laptop_match.json`, the mini's untrained 8B bits against the laptop's Nov 13 whole-graph evals.
  (c) the recorded block-34 input is read without a hook (the residual stream r + d that the graph stores), so the
  rec pass and the plain pass are the same pass and G-rec is 0 by construction; PREREG s8's first limit (recorder
  bits) no longer applies. No rule, threshold or metric changes. Code: `sstack.py`, `run_mini.sh`, `laptop_match.py`.
  (d) This overrides PREREG s7 (outside the frozen block): "No mini fallback: a full-graph compile of Qwen3-8B does not fit the 16 GB mini, so a mini 'serving build' would be a different experiment." That sentence assumed a mini serving build could not be the laptop's whole-graph compile. The two gates above show it is the same build: 0.6B pieces vs whole graph 64/64 bits, and untrained 8B mini vs laptop whole graph 200/200 bits per build (`data/piece_gate_06b.json`, `data/laptop_match.json`). PREREG s2's "Apple M4 Pro" likewise becomes Apple M4.
- D4 (2026-12-01 16:58 CET, Sevan; seen: dev-check gaps of the 7 runs to update 256, all within ±0.006). I killed the
  first `brl.py` process at update ~256 by mistake (I read the log's print schedule as a stall). It restarted from
  update 0 with the same commit, seeds and data (`logs/mini/train.killed-at-256.log` kept). No result was used; the
  killed log's dev values serve as a rerun check of the first 256 updates.
- D5 (2026-12-01 19:50 CET, Sevan; seen: the status (CONFIRMED) and the emulated evals). Two checks of the emulated
  build's pieces, added after its data: Qwen3-0.6B two-block pieces vs `stack.py`'s whole graph with
  `emulate_precision_casts`, 64/64 logit bits; untrained Qwen3-8B mini vs the laptop's Nov 13 emulated eval, 200/200
  (`data/laptop_match.json`, rerun with the emulated build added). No rule, threshold or metric changes.

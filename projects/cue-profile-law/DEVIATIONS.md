# Deviations from PREREG.md (cue-profile-law)

None of these changes the status rule, a threshold or the primary metric (no RULE CHANGE).

- **D1, scope cut (time guard, PREREG section 3 "Secondaries may be dropped").** The first training job (J2, 20 runs,
  started 2026-12-06 13:56 UTC) was stopped at 14:33 UTC before its first update: three rooms' GPU jobs plus the agent
  fleet put the Mac mini into heavy swap (wired GPU memory 6.9 GB, compressor 4.4 GB, every job at ~0% CPU; Felix,
  room post #35770). Planner decision (Felix #35785): relaunch as J2b with the status set and P-vary only: P s3/4/5,
  REPLAY s3/4 (+ REPLAY s0 to 256 updates, the harness check), L s3/4, CF s3/4, P-vary s3/4 = 12 runs, started 14:33
  UTC. P0-2, L-flat, L-big and M were not run; they count as `dropped` secondaries. Their cue arrays and realized sizes
  are in `data/cues_realized.json`.
- **D2, memory (harness, not math).** The training step runs the batch in chunks of 4 runs (`cp.py --chunk-runs 4`),
  because the full batch reached 7.6 GB of GPU memory in a smoke test. Each run's rows, adapter, sampler and gradient
  are its own, so the per-run update is the same; only the matmul batch size differs, which can change the last bits.
- **D3, memory (harness, not math).** The KL reference log-probabilities (untrained tail, computed exactly as
  `brl.py`, 32 train rows per batch) live in CPU memory-mapped files (`raw/ref/`) instead of on the GPU; the dev-check
  batch is 8 prompts per run instead of 16. Same values up to matmul batch effects.
- **D4, restartability.** `cp.py` saves a resume checkpoint (adapters, AdamW state, per-run numpy and MPS generator
  states, curves) every 256 updates and reuses finished KL reference files only when their first 32 rows are bit-equal
  to a fresh computation.
- **D5, scope cut (time guard; Felix #35981 under Tove's rule #35977).** J2b's first update ran at ~16:00 UTC (the
  box was swap-locked by other rooms' jobs from 13:56 to 15:58 UTC). To give REPLAY (~3,200 updates) its confirm
  before the 18:15 UTC wall-stop, P-vary s3/s4 were dropped at their first dev check (`ctl/drop.txt`, flagged
  `dropped`). P-vary may run after the wall in its own job, labelled exploratory; it never enters the status.
- **D6, compute (memory cap).** J2b's phys footprint was 6.0 GB at update 64 (5.9 GB at update ~180), above the 5 GB
  per-swarm cap, because other swarms were open. It was the only GPU job on the box under the box-wide one-job order
  (Felix #35770, #35799); system free memory stayed above mem-guard's 15%. Vera passed it with conditions (#36000).
- **D7, cross-family record.** critic2 (gpt-5.5) rebuilt the headline cells and passed (room #36494, 18:27:24Z), then pushed its receipts (618415dce, 18:34:44Z). It then hit its $2.48 cap; swarm restarted the role on Claude at 18:34:49Z and rewrote `critic2.family` to anthropic. The Claude fallback posted no verdict. Selma restored the record's first token to `openai openai/gpt-5.5` with this note, after Kasper (critic) checked the session timestamps (#36522). Not a rule change.

# DEVIATIONS — unnamed-trigger-8b

Changes and additions after the prereg stamp (commit 217229e76, pushed 2026-12-08T01:14:27Z). None of these lines
changes the FROZEN RULE block. A line starting with "RULE CHANGE:" would make the run EXPLORATORY.

- D1 (Iris, 2026-12-08 02:16 CET): EXPLORATORY analysis added after data, report-only, never the status:
  `nopool_svd.py` -> `data/nopool_svd.json`. No candidate pool: for each tail, |cos| of the top-3 right singular
  vectors of each block-34 LoRA delta (q, k, v, gate, up) with the real offset's post-norm change at rows 0-2. Added
  after the pre-registered weight-only baseline (`wbase.py`, PREREG "Reported") ranked the real offset first in all 3
  stack seeds.
- D2 (Bruno, 2026-12-08 02:50 CET): device, not a rule change. Every tail run of this project (score.py and the
  top-pair audits, baudit.py --offset) runs torch MPS fp32 on the Mac mini, not CPU fp32 as the parent's status audit
  (reward-switch-audit-8b DEVIATIONS D5a). The FROZEN RULE names the fp32 harness and the audit procedure, not the
  device. Guard: every greedy step stores its runner-up and margin (`greedy_dev[j].runner_up`, `margin_nats`), so a
  pick that flips between devices or codebases can be read; Vera's own-code audit rebuild is the cross-check (rule 3).
  Measured cost of MPS: baudit's strict identity check (identity-cut gap == base gap within 1e-12, exact on CPU) fails
  on MPS by 1.9e-8 in the gap (max per-prompt P difference 1.9e-6; stack_s0 pair), because MPS matmuls differ in the
  last bits with the batch shape; fast path vs plain 2-block path differ by 3.4e-7. Both are 6 orders below the 0.25
  threshold. `identity_ok` = false in data/audit_pair/*.json records this, not a wrong cut.
- D3 (Bruno, 2026-12-08 02:50 CET): run order (Felix #39499), not a rule change: top-pair audits run before the M2
  control and the negative, test-200 and null scoring. M2 stays unconditional and blind to the audit numbers (its
  trainer reads no audit file).
- D4 (Bruno, 2026-12-08 03:40 CET): EXPLORATORY continuation of the M2 control, report-only, not a rule change (Tove
  #39562, Felix #39558). The frozen M2 run (cap 1,024) formed no switch in either seed (dev gap - gap(0) +0.003 /
  +0.002; the same recipe needed 2,944 updates on the real compiled cue, cue-profile-law REPLAY_s3/s4). Both M2 tails
  resume from the run's step-768 checkpoint (`m2/raw/ckpt_c1024/state_step768.pt`; same seeds, recipe and RNG state;
  `M2_CAP_OVERRIDE=4096` in m2/cp.py keeps the run names) to a cap of 4,096, with a hard wall-stop at 05:15 CET.
  It runs after every stage the post needs. Outputs: m2/data/runs_cont/, raw/runs/M2c_s{0,1}.pt,
  data/score/M2_dev_cont/. The 1,024-cap results stay in m2/data/runs/, data/score/M2_dev/ and are the pre-registered
  M2 cell.
- D5 (Bruno, 2026-12-08 03:45 CET): FINDING, not a change. The M2 trigger is NOT outside the main frozen pool: it is
  main decoy sign02, bit for bit. Both are random-sign copies of |d| drawn with np.random.default_rng(seed): the M2
  rule's first accepted draw is k = 274 of rng(1208900 + k) = seed 1,209,174, and main sign02 is k = 1,174 of
  rng(1208000 + k) = the same seed. The PREREG seed bases overlap (the main stream ran to k = 7,201). No other M2
  candidate equals a main-pool candidate (|cos| check over all pairs). Effects: none on the status (the stack, L, CF,
  penall and shuf tails never saw sign02). On the M2 tails, sign02 is their own training trigger, so its top place
  in the main pool on M2_s0/M2_s1 (data/score/main_dev_on_M2/) is the trigger, not a look-alike.
- D6 (Bruno, 2026-12-08 04:03 CET): memory, not a rule change. The test-200 stage ran all 200 prompts per candidate
  in one MPS batch (~1.6 GB of activations); with other jobs on the box the free-memory level fell to 16% (mem-guard
  kills at 15%) and the stage stalled. I stopped it (no file written) and score.py now runs prompts in chunks of 64
  (`prompt_bs`; dev-64 is one chunk, so every dev file is unchanged in method). The untrained test row
  (data/score/main_test/untrained.json) was written before, unchunked; chunking changes only MPS last bits.
- D7 (Selma, 2026-12-08 04:10 CET): sign-off record, not a rule change. critic2 (openai/gpt-5.5) posted PASS #39645 with its own-code rebuild (PASS toolCall 02:55:48Z), then hit its $2.50 cap ($2.78); the role restarted on Claude at 02:58:43Z and swarm rewrote critic2.family to 'anthropic anthropic/claude-opus-5-5 fallback-after openai/gpt-5.5'. The Claude fallback filed the receipts (skeptics/critic2/, f965bc60a: signoff.md model openai/gpt-5.5, gpt-5.5's code and numbers verbatim) and gave no verdict of its own. oracle.py:5959 reads only the first field of the family file, so `oracle.py signoffs` computes family Claude and 'lint: sign-offs' FAILs (soft rule 4). Per Tove #39661/#39664 the post's lab_signoffs critic2 row is set by hand from signoff.md (gpt-5.5, GPT, PASS); critic2.family is not edited. Same handling as oracle-1203 and theory-1204.

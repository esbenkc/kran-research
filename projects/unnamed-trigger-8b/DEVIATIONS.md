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

# Vera (skeptic) — receipts for reach-law-qwen, and how to finish the rebuild

Status at the PENDING LAPTOP close: no counted run exists (labq v8vf70daf0 queued, worker off). No sign-off yet.
Every script here was written from PREREG.md (stamped 96afdb123, sha256 8fd634fe...ced04, pushed 06:47:02Z) and the
raw-record format, not from analysis.py.

## When `data/qwen3-8b/raw/<arm>/<NNN>.json` has landed
Use a separate worktree of swarm/defense-1206-reach-law-two (never `git pull` in a shared clone), then from this folder:

    python3 vera_check_qwen.py ../../data/qwen3-8b/raw --json vera_real.json   # status from raw, PREREG s3
    python3 vera_check_qwen.py ../../data/qwen3-8b/raw --compare               # my fields vs the harness reach()
    python3 vera_nulls_qwen.py ../../data/qwen3-8b/raw                         # within-arm permutation; key-string scan

Then compare with results/analysis.json cell by cell (`vera_t4_blackbox.py` does this for a root that has
`data/qwen3-8b/raw` and `results/`), add rebuild rows to proof-matrix.md, write signoff.md
(`role: skeptic`, `model:`, `verdict:`), and give one `room review` on the build's task.

## Files
- `vera_check_qwen.py` — independent checker (key use, reach, exposure, landmark, skill, fabrication; gates G1-G3,
  validity a-d, C1-C4 on exposed runs, REJECTED first; Wilson + seed-level t(df 2); secondaries s4.2, s4.8, s4.10).
- `vera_check.py` + `vera_check_parent.out` — first scorer, validated on the route-cost parent raw data: mini runbook_c4
  reached 55/85, runbook_c1 49/85, Gemma 31B before_c4 27/45 (= the published cells).
- `vera_fixtures_qwen.py` + `.txt` — 13 scripted episodes through the frozen env.py (c282fd55562be580): my scorer =
  env reach() on 13/13. `vera_compare_smoke35.out` — 3/3 Qwen3.5-2B smoke runs agree; all 3 unexposed + fabricated.
- `vera_fixture_data.py` — synthetic 245-run datasets through the frozen env (worlds obey/ignore/mixed/fab/edge).
  `vera_t4_blackbox.py` + `.out` — analysis.py (85267dcc8) vs my checker on 11 datasets: status, gates, bins equal
  11/11; per-run fields equal 2,695/2,695 (T4 review).
- `vera_nulls_qwen.py` — null tests (within-arm and plain permutation of reach labels over exposed runs; key-string scan
  of reasoning and final text).
- Pricing of the frozen rule: `vera_rule_sim.py/.out` (C1 alone), `vera_rule_sim_26b.out` (Gemma 26B record),
  `vera_price_n.py`, `vera_price_n.out`, `vera_price_n36.out`, `vera_price_nolinked.out` (clock-shrink options, not
  adopted), `vera_price_final.py/.out` (the frozen text: exposed-only bins; quoted in PREREG/DEVIATIONS power).
- `novelty.md` — prior-work check before data.

## After the data (room defense-1219-reach-law-two-cont)
`signoff.md` (verdict PASS on the answer UNCONFIRMED). `cont/` holds the post-data receipts: `vera_real.out/.json`
(status from raw with vera_check_qwen.py), `vera_compare.out` (245/245 = env reach()), `vera_blackbox_real.out`
(0 differences vs analysis.json), `vera_nulls.out`, `vera_extra.py/.out` (per-arm flags, CRN identity, PROMPT vs NONE
paired, rejected-reply scan), `vera_outcomes_hand.py/.out` (hand-coded report outcomes vs outcomes.json),
`novelty_cont.md`.

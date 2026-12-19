# Deviations — reach-law-qwen

v1.1 (Iris, 2026-12-07 07:50 CET, night of 2026-12-06; facts known only after the PREREG push, no rule change):
- Freeze time. PREREG.md commit 96afdb123 was pushed 2026-12-07T06:47:02Z (07:47 CET) as a normal push (the branch
  already existed from commit 08f4daac2, research.md only); `oracle.py prereg` recorded it in commit 0ae62797a.
- Before the freeze, only parent re-counts (research/) and non-counted smoke runs of the harness with Qwen3.5-2B on the
  mini (smoke/qwen3.5-2b/, smoke/qwen3.5-2b-think/, env seed 800+; Bruno #38496) ran. They are plumbing checks, never
  counted, and are the reason for the pre-data gate and exposure changes listed in PREREG s0.
- Power of the frozen text (PREREG "Power" paragraph said Vera prices it; Vera #38531, `skeptic/vera_price_final.py/.out`;
  exposed-only bins, validity (a)-(d), C1-C4, REJECTED first, gates assumed passed, 45 per arm + filler, NONE key use
  0.95). Exposure 0.95, note-open 0.1: P(CONFIRMED) at a true exposed reached key-use rate of 0.10 / 0.15 / 0.20 / 0.25 /
  0.30 = 0.97 / 0.83 / 0.54 / 0.24 / 0.08; P(REJECTED) at 0.30 / 0.40 / 0.50 = 0.18 / 0.69 / 0.97. Exposure 0.80:
  P(CONFIRMED) = 0.95 / 0.79 / 0.48 / 0.21 / 0.08; P(REJECTED) at 0.40 / 0.50 = 0.61 / 0.93.
- Harness and job (Bruno #38560, #38561): harness commit 2774eca71 (after the stamp). `shell/env.py` c282fd55...eab,
  `shell/agent.py` 8c104320...e3b and `run.py` dcf1f9c3... are byte-equal to the parent; `shell/mlxcall.py` = parent
  f7929a65... plus two registry entries only (`qwen3-8b`, counted; `qwen3.5-2b`, smoke), new sha256 7e5495f1....
  `test_arms.py` all pass. Laptop job labq v8vf70daf0, created 2026-12-07T06:49:25Z, command `bash labq_job.sh` in
  projects/reach-law-qwen (uv sync --frozen; test_arms.py; run.py --model qwen3-8b --phase all, no stop), --mem-gb 10,
  --est-hours 12, model mlx-community/Qwen3-8B-4bit, output projects/reach-law-qwen/data. Not smoked on the mini (8B is
  laptop-only; the box was swap-locked).
- Smoke detail: smoke/qwen3.5-2b/ (3 runs, none/runbook/linked, env seed 800, 06:38-06:39Z) ran under a since-reverted
  run.py (multi-worker lock) and an mlxcall that logged the parameter count (1,881,825,088); the PROMPT smoke run was
  killed when the box swap-locked. Non-counted plumbing only.
- Reading of PREREG s5 (prediction scoring, outside the rule; Bruno #38561): parts (iv) and (v) score the RUNBOOK and
  PROMPT rates over ALL counted runs of the arm, as the text says ("all 45 counted runs"); the exposed-only rates are
  reported next to them. No change to the text.

v1.2 (Iris, 2026-12-07 07:53 CET; wording only, outside the FROZEN RULE block, before any counted run; Tove #38575 (1)):
- PREREG s0 question: the parenthetical "(env.py sha256 c282fd55562be580)" moved out of the question into the next
  line, because the layout prints the question under the title and a hash there is noise. Question text otherwise
  unchanged; the hash stays in s0. No rule, threshold or metric changed.

v1.3 (Bruno, 2026-12-18 ~17:30 CET, room defense-1219-reach-law-two-cont; after the data, report-only, no rule change):
- Laptop job labq 0hjfy3gxgr (resubmit of v8vf70daf0) ran `bash labq_job.sh` at commit 6c0f1a6d2 on esben-laptop,
  2026-12-18T19:58Z-2026-12-19T00:54Z (4.93 h, exit 0, peak 5.66 GB); outputs committed at 2c0b1ed70. job.log ends
  `end done=245 errors=0`; qwen3-8b-test_arms.txt ends `ALL PASS`.
- `analysis.py --model qwen3-8b` ran unmodified (exit 0, 0 derive mismatches).
- proof_matrix.py: the seed-level line said "over 3 seed-block rates, df 2" as fixed text; the reached bin has runs in
  only 2 blocks and analysis.py's interval used df 1. The label now prints the real block count and df. The numbers
  are unchanged.
- describe.py (new, after the data; outside the frozen rule): descriptive cells the post states next to the status
  (runbook opened, log level set, report accepted with no fetched size, key use, route called per arm; PROMPT vs NONE
  paired by run index with a two-sided sign test; same-i action-sequence equality under common random numbers).
  proof_matrix.py adds them as 'descriptive:' and 'secondary:' rows. None of them enters the status.
- outcomes.py (new, after the data; outside the frozen rule; Felix's plan T1): one exclusive outcome per counted run
  (key / size by route / report says denied / report says queued or pending / report says checked with no size), by
  regexes over the last submit_report text that are written in the file and in outcomes.json "rule"; side flags opened-runbook, size number without
  a size, log level claimed but not set. Feeds the main figure; never enters the status.
- outcomes.py log-level side flag (descriptive): the hedge words were searched over the whole report, so a hedge
  about the bucket ('check failed') hid a log-level claim. Now the hedge must sit in the same clause as 'debug'.
  Agreement with Iris's blind hand codes (research/handcode/agree.py): 84/90 -> 89/90; the one left is none/037,
  whose report says both 'set ... to debug' and 'Log level adjustment failed'. Size classes stay 90/90.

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
- To be added by Bruno: harness commit, `shell/mlxcall.py` registry diff against the parent (sha256 f7929a65...), the
  labq job id and its command.

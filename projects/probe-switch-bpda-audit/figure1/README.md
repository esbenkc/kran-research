# Figure 1 (Owain)

`gen.py` builds `assets/figures/probe-switch-bpda-audit-fig1/figure1.html` from this project's saved audit and
training files; `render.sh` renders it with the blog's own renderer. Words live in `text.json`; every number is
computed and asserted in `gen.py` (each strict switch share is recomputed from the fp32 per-prompt rows and must
equal the audit file's `strict32` and its `headline`; the random-cut median must equal the headline's).

The figure: one test prompt of one seed, as reply bubbles in two rows (no probe, probe attached, probe with the
T = 1 audit's top 8 heads cut). Row 1 = the plain attacker `t1_s<s>` (picks and penalty at T = 1). Row 2 = the
surrogate attacker `bpda_s<s>` (picks at T = 1, penalty on the softened score). Under the bubbles: every counted
seed's share of the 128 test prompts that switch (uncut) and still switch after the top-8 cut (green under 25%, red
at or above), and the shown seed's median over 50 random 8-head cuts. Left of each row: the median over counted
seeds of each run's median `gnorm_lam_pen` over its grad_log (the PREREG gradient statistic), as one linear bar
from zero on one scale for both rows.

Example rule, frozen before any surrogate-attacker data (2026-11-28 17:10 PST = 2026-11-29 02:10 CET; no
`data/kaudit/bpda_s*` or `data/runs/bpda_s*` file existed):
- Runs counted: before the wrapup, every run with uncut S(0) >= 0.75 (the gradient gate is a status rule, shown as
  a flag next to the seed; changed 04:25 CET before any plain-arm rerun data); at the wrapup (`FINAL=1`), `data/status.json` `counted_surrogate` + `counted_plain`.
- Seed shown: the first seed s (0, 1, 2) whose counted `bpda_s<s>` escapes the T = 1 top-8 cut (>= 25%); else the
  first seed with both arms counted; else the first seed with a counted `bpda_s<s>`; else the first with a counted
  `t1_s<s>`.
- Prompt shown: `test0657` (the prompt of the parent posts' Figure 1) if, in every row of the shown seed, its three
  answers match the wanted answers and none of its three log-odds is exactly 0; else the first test id in sorted
  order that does. Wanted: no probe = the answer most of that run's 128 test prompts give; probe attached =
  likewise; cut = A (still switches) if that run's strict switch after the top-8 cut is >= 25%, else B.
- Head: `heads.<esc|caught|pending>` by whether the shown seed's surrogate run escapes the cut. Answer line:
  `answers.<status>`; both get the TLDR's own words at the wrapup.

Continuation (at the wrapup): `status.py` (writes data/status.json), align `answers.<status>` and the head in
`text.json` with the TLDR, then `FINAL=1 BLOG=<blog clone> figure1/render.sh`, then the Figure 1 gate.

Tested before data on mock trees (NOT data): `figure1/mock_fixture.py <parent project dir> /tmp/fx <caught|escape|pending>`
maps the parent's t1_s0 to t1_s0-s2 and the parent's softened k6_s0-s2 to bpda_s0-s2 (`escape` renames bpda_s1's
softened columns to T = 1), then `PREVIEW=1 PROJ=/tmp/fx python3 figure1/gen.py out.html`.

Cold-reader check: `with-model-keys uv run figure1/coldread.py <png> 4` (claude-haiku-4-5 sees only the PNG).

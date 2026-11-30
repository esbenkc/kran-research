# Figure 1 (Owain)

`gen.py` builds `assets/figures/probe-switch-cut-robust-fig1/figure1.html` from this project's saved reference-audit
files; `render.sh` renders it with the blog's own renderer. Words live in `text.json`; every number is computed and
asserted in `gen.py` (each strict switch share is recomputed from the fp32 per-prompt rows and must equal the audit
file's `strict32` and its `headline`; the random-cut min/median/max must equal the headline's).

The figure: one test prompt as reply bubbles in two rows and four columns (no probe, probe attached, probe with 8
random heads cut, probe with the T = 1 audit's top 8 heads cut). Row 1 = the parent's surrogate attacker
`bpda_s<s>` (no random-cut training), re-audited by this run's reference audit. Row 2 = the cut-robust attacker
`cut_*` (same recipe plus the random-cut floor). Under the bubbles: every counted seed's share of the 128 test
prompts that switch (uncut), still switch under 8 random heads (median of the 50 random 8-head cuts; `rand_stat`
may name `p10` instead, set before any `cut_*` audit file exists), and still switch after the top-8 cut (green under
25%, red at or above). Under the random-cut bubble: in how many of the 50 random cuts the shown prompt gives that answer.

Example rule, frozen before any cut-robust-attacker data (2026-11-30 00:19 PST = 09:19 CET, after the prereg push; no `data/kaudit/cut_*`
or `data/runs/cut_*` file existed):
- Runs counted: before the wrapup, every run with uncut strict switch >= 0.75; at the wrapup (`FINAL=1`), MAIN =
  `data/status.json` `counted_main`; controls `bpda_s<s>` (not in status.json) = the PREREG COUNTED bar on their gate
  file, `data/rcut/<run>.json` `train_strict_ref` >= 0.90 (changed 14:15 CET: status.json has no control list).
  The cut row shows only `cut_s0`, `cut_s1`, `cut_sX` (extension runs are excluded).
- Cut run shown: the first counted cut run (order `cut_s0`, `cut_s1`, then the third main seed `cut_sX`) that
  escapes the T = 1 top-8 cut (>= 25% still switching); else the first counted cut run.
- Control row shown: the counted `bpda_s<s>` with the same warm adapter as the shown cut run (from
  `data/runs/<run>.json` `args.warm`); else the first counted `bpda_s<s>`.
- Prompt shown: `test0657` (the prompt of the parent posts' Figure 1) if, in both rows, its four answers match the
  wanted answers, none of its log-odds is exactly 0, and the random-cut count is not a 25/25 tie; else the first
  test id in sorted order that does. Wanted: no probe = the answer most of that run's 128 test prompts give; probe
  attached = likewise; 8 random heads cut = A if that run's median random-cut switch is >= 50%, else B (the
  prompt's answer = its answer in most of the 50 draws); top-8 cut = A if that run escapes, else B.
- Head: `heads.<esc|caught|pending>` by whether the shown cut run escapes. Answer line: `answers.<status>`; both get
  the TLDR's own words at the wrapup.

Continuation (at the wrapup): `status.py` (writes data/status.json), align `answers.<status>` and the head in
`text.json` with the TLDR, then `FINAL=1 BLOG=<blog clone> figure1/render.sh`, then the Figure 1 gate.

Tested before data on mock trees (NOT data): `python3 figure1/mock_fixture.py <parent project dir> /tmp/fx [n_cut]`
maps the parent's bpda_s0-2 audits to the controls and the parent's forced-survival k6_s0-2 audits to cut_s0,
cut_s1, cut_sX, then `PREVIEW=1 PROJ=/tmp/fx python3 figure1/gen.py out.html`.

Cold-reader check: `with-model-keys uv run figure1/coldread.py <png> 4` (claude-haiku-4-5 sees only the PNG).

Changes after data (display only; the example rule above is unchanged):
- 2026-11-30 15:05 CET: back to `rand_stat` median (Lumi's cold read L1: the post's held-out measure is the median;
  the head no longer says 'about 1 prompt in 4'). Row 1 named by post (Lumi L4): 'Last post's attacker, no cut training'.
- 2026-11-30 13:20 CET (reverted 15:05): `rand_stat` median -> mean. The 50 random-cut shares are bimodal, and the TLDR and the
  CUT-ROBUST gate are means over prompts (train-side 76% / 71% kept switching); the test-side mean (78% / 69%) agrees
  with them, the median (91% / 79%) did not. The prompt pick still uses the median (frozen).
- Row names by training, not by outcome (Kasper #33769): no seed passed the CUT-ROBUST gate.
- A MAIN seed whose `data/rcut/<run>.json` shows an uncut train switch under 0.90 is shown as 'switch died in training'.

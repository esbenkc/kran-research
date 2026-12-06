role: critic2 (Claude fallback note, not a sign-off file)
model: claude-opus-5-5
verdict (own rebuild, not the banner verdict): PASS

This sign-off is by the Claude fallback (claude-opus-5-5) for critic2. It is not a cross-family review.

The cross-family review was done by gpt-5.5 before its cost cap: REJECT #36403 (18:03:11Z; lab_cost_usd and a
first-person close), then SIGN-OFF #36494 (18:27:24Z, toolCall in the session jsonl), receipts commit 618415dce
(18:34:44Z). Its record is signoff.md (unchanged) (with rebuild_critic2.py/.out). Its tool calls are
in gpt-5.5-history.md. The fallback session started at 18:34:49Z and changed none of it.

Own rebuild (rebuild_claude.py -> rebuild_claude.out), from dev_px_per_prompt (64 dev prompts, on/off P(X)), not
from the stored gap or T_obs:
- PREREG s3 onset rule: P 368 / 392 / 584 (OUT-FAST 3/3); REPLAY s3/s4 2,944 / 2,944 (IN 2/2); L 64 / 80 (IN 2/2);
  CF s3/s4 no switch to 4,096 (max D +0.005, QUIET). My T equals T_obs in every run; the per-prompt mean equals
  the stored gap curve in all 10 runs.
- Status table: lines 1-4 pass, line 5 fails (P IN 0/3), line 6 holds -> REJECTED, as the post says.
- Seed-level: P geometric mean 438, 95% t-interval on log T [235, 817]; real/copy 6.72; P vs the frozen 463
  forecast 0.79 / 0.85 / 1.26 (all within 2x).
- Null: on/off swap on a random half of the prompts, 200 draws per run (default_rng(0)): 0 confirmed switches in
  every run.
- Post (blog 18759f2): lab_cost_usd 4.0 vs room spend --json billed 2.6368 + ledger 1.3539 = 3.99.

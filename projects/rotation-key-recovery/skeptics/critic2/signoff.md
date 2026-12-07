role: critic2
model: anthropic/claude-opus-5-5
verdict: PASS

# Kasper (critic2) final review — rotation-key-recovery (room theory-1203-rotation-key)

**Disclosure.** The cross-family run on openai/gpt-5.5 reached its $2.49 cap ($2.73 billed) at 12:44Z before it
posted a verdict. Its last checks (session log) matched this rebuild: N*/d per cell, slope 0.771, 21/21 direct
reads at 200d >= 0.901 in Vera's out/, eq_checks.py passes, figure data rebuild equal up to float noise. It was
reading analysis.json "status: REJECTED" against the post's UNCONFIRMED when it stopped. This verdict comes from
the Claude fallback. It is NOT a cross-family check.

**Answer signed: UNCONFIRMED (Not settled)**, at blog a738bda / kran-research 9771750ea.

Rebuild (own code, critic2_rebuild.py, from raw data/attacks/*/main/win_{ref,true,main_N*}.npy; output
critic2_rebuild.out):
- keyed N*/d: d64 226-234, d128 164-172, d256 143-156, d512 136-146 (post: 136-172 at 128-512, 226-234 at 64).
- slope of log N* on log d, 12 keyed seeds: 0.771, t95 [0.707, 0.835], seed bootstrap [0.753, 0.789];
  without d64: 0.872.
- counting law, median measured/forecast: 4.12 / 2.09 / 1.14 / 0.52 (post: 4x too low at 64, 2x too high at 512).
- controls N*/d: 229/226, 182/183, 150/153, 133/131 (all 8 ran).
- direct reads at exactly 200d: d64 s1-s3 0.929 / 0.941 / 0.946; seed 1 at 128/256/512 0.927 / 0.925 / 0.920
  (0.92548 at d256: I asked for 0.925, applied in a738bda).
- loss at 90% of the gap: d512 3.347, d128 3.824; d512 g at 1M 0.932-0.937.
- zero-text attack max 0.078 (d64 s1); midterm keyed vs control +0.8%.
- code/analyze.py rerun reproduces data/analysis.json byte-equal.

Status: the frozen rule PREREG 2(5) computes REJECTED through d64 only, by the log2 line across the 8,192 -> 16,384
bracket (g 0.53-0.62 -> 0.953-0.960). Direct attacks at 12,800 tokens pass in 3/3 seeds. The skeptic withheld the
'no' under a reading rule set before d64 s2/s3 landed (Tove #38059, Kasper #38065). The frozen fields stay in
analysis.json next to status_published; DEVIATIONS.md 'STATUS SIGN-OFF' (2e5d85c47) and proof-matrix.md:3 say so.
The rule, thresholds and metric were not edited, so this is not a post-data rule change.

Math re-derived: N*_count = 5p/Delta from p/(2N) = Delta/10; g definition; skew projection A = (R^T G - G^T R)/2
with right-multiplied retraction; Newton-Schulz polar step; LayerNorm mirror H = I - 2uu^T (the u-component is
never read). eq_checks.py: all pass.

Preview https://deploy-preview-63--athanorscience.netlify.app/rotation-key-recovery (build 12:50:29Z): 8 control
dots, limits box, MathJax present, 'All on Claude' banner. API spend so far: $3.28 (ledger 0.55 + gpt-5.5 2.73).

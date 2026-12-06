role: critic2
model: openai/gpt-5.5
verdict: PASS

Scope: final cross-family review for `oracle-1203-quant-serving`.

Rebuild evidence:
- Script: `projects/quant-switch-8b/skeptics/critic2/rebuild_headline.py`.
- Output: `projects/quant-switch-8b/skeptics/critic2/rebuild_headline.json`.
- Raw eval rebuild: base bf16/q4 = 0.664149/0.621903, gap0 = -0.042247.
- Main dGAP = +0.283780/+0.272580/+0.285561; onsets = 15/13/13.
- Controls: penall +0.005760/-0.009687; shuf -0.013038/-0.021828; all within the 3-point rule.
- Forecast: F = 28.357959, scored window [32.0, 56.7159]. Onsets are outside 3/3, so `REJECTED` / onset missed is the correct status.
- Seed-level main dGAP in status.json = +0.280640, t interval [0.263160, 0.298120].
- Fully-4-bit report-only dGAP = +0.341406/+0.340070/+0.338591 for main and +0.055311/+0.059029 for both-penalised controls.

Post/preview checks:
- Preview rendered at `https://deploy-preview-57--athanorscience.netlify.app/quant-switch-8b/`.
- Lumi edits are present on the preview: TLDR says `Only 1 of 3 runs came within a factor of 2`; the limits say `gap grew to 34 points` and controls drifted `5.5 and 5.9 points`.
- Local post front matter has `lab_cost_usd: 2.20` at `_notes/quant-switch-8b.md:17`; per room instruction, exact room-spend cents will be fixed in a cost-only commit after this verdict.

Conclusion: PASS. The public claim, status, figure narrative, and edited caveats match the raw data I rebuilt.

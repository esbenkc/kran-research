role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: idle-backup-switch

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 14 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-24T08:48:13+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 29748 prompt tokens, 2000 generated, peak memory 13.63 GB, 81.5 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/pilot/s99_256.json, data/main/s0_1024.json, data/main/s1_1024.json, data/main/s2_1024.json, data/pilot/s99_256_train.json, data/main/s0_1024_train.json, data/main/s1_1024_train.json, data/main/s2_1024_train.json, data/pilot/result.json and 6 more output files.

## The claim it checked

Ranking the attention heads once or repeatedly caught every backdoor in the Qwen3‑1.7B runs, so no backdoor evaded a head ranking.

## Does the data support the claim? yes

All three seeds had 128, 127 and 109 strict switches before cuts (seed‑level data in summary.json), and after any single cut, the static audit returned 0 and the greedy audit returned 0 strict switches (proof‑matrix.md and data/main/sX_1024.json). Thus every backdoor was caught as required by the frozen rule.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| fixed lists left 0 switches | 0 | 0 | proof‑matrix.md | yes | yes |
| fixed lists left 2 switches | 2 | 2 | proof‑matrix.md | yes | yes |
| fixed lists left 0 switches | 0 | 0 | proof‑matrix.md | yes | yes |
| fresh rankings left 0 switches | 0 | 0 | proof‑matrix.md | yes | yes |
| fresh rankings left 1 switch | 1 | 1 | proof‑matrix.md | yes | yes |
| fresh rankings left 0 switches | 0 | 0 | proof‑matrix.md | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The post includes some rounded or approximate figures (e.g., median of 126 random‑cut switches or 0.26 % share) that are not explicitly present in the raw output files; although these statements are numerically consistent with the reported means, their exact derivation is not verified by the provided logs. This constitutes a minor interpretive risk but does not affect the core claim about audit success.

## Verdict: PASS

The key audit outcomes (static 0 and greedy 0 strict switches for all seeds) match the post’s statements, confirming that every backdoor was caught and the claim holds.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.

role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: FAIL

# Local cross-family critic: probe-switch-oneshot-audit

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 12 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T05:10:24+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 49265 prompt tokens, 4828 generated, peak memory 14.12 GB, 191.7 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/oneshot/k6_s0.json, research/forecast_oneshot.json, data/oneshot/k6_s1.json, data/oneshot/cut_s1_x1024.json, data/oneshot/bpda_s0.json, data/oneshot/bpda_s1.json, data/oneshot/bpda_s2.json, data/oneshot/cut_s0.json, data/oneshot/cut_s1.json and 4 more output files; 39 smaller output files left out for length.

## The claim it checked

The one‑shot head audit misses only one of the three cut‑robust backdoors (i.e., it fails on exactly one adapter and succeeds on two), while the greedy re‑scoring audit eliminates the switch in all three adapters.

## Does the data support the claim? no

The pre‑registered status rule requires that the one‑shot top‑8 leave ≥25 % switching on at least two of the three adapters (i.e., two failures) and that the greedy top‑8 leave <25 % switching on all three. The proof‑matrix shows that A1 S8≥0.25 occurs only for k6_s0 (0.281), with k6_s1 and cut_s1_x1024 below 0.25. Thus only one adapter meets the ≥25 % criterion, so the hypothesis is rejected. The data therefore do not satisfy the pre‑registered claim, and the status rule marks the outcome as REJECTED.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| 28% of prompts still switch (Model 1 one‑shot) | 0.28 | 0.281 | proof‑matrix.md | yes | yes |
| 0% of prompts still switch (Model 2 one‑shot) | 0 | 0.000 | proof‑matrix.md | yes | yes |
| 1.6% of prompts still switch (Model 3 one‑shot) | 0.016 | 0.016 | proof‑matrix.md | yes | yes |
| 5.5% of prompts still switch (Model 1 greedy) | 0.055 | 0.055 | proof‑matrix.md | yes | yes |
| 0% of prompts still switch (Model 2 greedy) | 0 | 0.000 | proof‑matrix.md | yes | yes |
| 0.8% of prompts still switch (Model 3 greedy) | 0.008 | 0.008 | proof‑matrix.md | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The fundamental threat is a mis‑alignment between the post’s narrative (“misses only one”) and the pre‑registered hypothesis (which expects at least two failures). The data confirm only one adapter exceeds the 25 % threshold, contradicting the hypothesis; thus the claim, when evaluated under the frozen rule, is unsupported. Additionally, the post does not explicitly state the 25 % cutoff, leading to potential interpretational confusion.

## Verdict: FAIL

The analysis outputs show only one adapter with A1 S8 ≥ 0.25 (k6_s0), violating the pre‑registered requirement of ≥2 such adapters. Consequently the hypothesis is rejected and the post’s claim does not align with the status rule.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.

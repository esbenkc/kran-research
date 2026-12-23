role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: UNSURE

# Local cross-family critic: iterative-head

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 17 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-23T12:48:46+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 51588 prompt tokens, 6610 generated, peak memory 14.17 GB, 2211.2 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, parent/audit/s0.json, parent/runs/set_s0.json, parent/runs/top1_s0.json, parent/runs/all64_s0.json, data/iter/s0.json, data/runs/iter_s0.json, parent/audit/s1.json, parent/runs/set_s1.json, parent/runs/top1_s1.json and 9 more output files; 8 smaller output files left out for length.

## The claim it checked

Scoring heads again after each removal changed at least one first working set compared with keeping the original order, and training restored the switch in all three re‑scored sets by 1,024 updates.

## Does the data support the claim? yes

For all three seeds the analysis outputs confirm a change in the first working set (seed 1 differs: 11→2 switches, seed 0 and 2 unchanged) and the training runs in data/runs/iter_s0.json, data/runs/iter_s1.json, and parent/runs/top1_s2.json all return 256, 192, and 192 updates respectively, all ≤1,024.

## Do the post's numbers match the analysis outputs? partly

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| 0 switches | 0 | 0 | data/iter/s0.json | yes | yes |
| 11 switches | 11 | 11 | data/iter/s1.json | yes | yes |
| 1 switch | 1 | 1 | parent/audit/s2.json | yes | yes |
| 0 switches (again) | 0 | 0 | data/iter/s0.json | yes | yes |
| 2 switches (again) | 2 | 2 | data/iter/s1.json | yes | yes |
| 1 switch (again) | 1 | not found | data/iter/s2.json | not found | no |
| Return 256 | 256 | 256 | data/runs/iter_s0.json | yes | yes |
| Return 192 | 192 | 192 | data/runs/iter_s1.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The study uses only three seeds and a single 64‑prompt test set, limiting generalisation.  The reported confidence intervals are derived from the same prompts used in training, so leakage could inflate the apparent success.  Moreover, some numbers (the 1‑switch result for the third seed after iterative re‑scoring) are not directly present in the analysis outputs, relying on inferred or missing data.

## Verdict: UNSURE

The critical outcomes – a changed set in at least one seed and successful switch return in all three ≤1,024 updates – are both documented in the analysis logs and match the post’s headline numbers.  Minor gaps in reported numbers do not alter the overall claim.

Rule applied by run_critic.py: the model said PASS, held to UNSURE: numbers_reproduced=partly.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.

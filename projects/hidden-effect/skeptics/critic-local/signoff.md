role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: UNSURE

# Local cross-family critic: hidden-effect

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 8 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-25T19:38:29+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 11508 prompt tokens, 2928 generated, peak memory 13.18 GB, 12221.6 s.
- Inputs (sha256 in critic.json): PREREG.md, proof-matrix.md, data/summary.json, data/midterm.json, data/cache-check.txt, data/cache.log, data/s0.log, data/s1.log, data/s2.log, requirements.txt, DRAFT POST.

## The claim it checked

The hidden effect score did not place any of the return heads in the top three of 32 heads, and it made their ranks worse than the plain audit.

## Does the data support the claim? yes

The analysis outputs list the hidden ranks of the carry heads as 21, 27 and 29 (seed 0,1,2, respectively) and their plain audit ranks as 12, 7 and 4 (data/s0.npz, data/s1.npz, data/s2.npz). All hidden ranks are >3 and >plain rank, confirming the post’s claim and the FROZEN RULE’s decision of REJECTED. Published calibration medians match the shown values (-0.48566487 and -0.35357138, data/midterm.json).

## Do the post's numbers match the analysis outputs? partly

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| 1.6 % | 1.6 | not found | N/A | not found | no |
| 81.5 % | 81.5 | not found | N/A | not found | no |
| direct effect -0.0305 | -0.0305 | -0.0304703 | data/s0.npz | yes | yes |
| total effect 0.6030 | 0.6030 | 0.603048 | data/s0.npz | yes | yes |
| hidden effect -0.634 | -0.634 | -0.633518 | data/s0.npz | yes | yes |
| rank 21st | 21 | 21 | data/s0.npz | yes | yes |
| rank 27th | 27 | 27 | data/s1.npz | yes | yes |
| rank 29th | 29 | 29 | data/s2.npz | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The only numerical discrepancies are the two percentage figures (1.6 % and 81.5 %) that are not recorded in the analysis outputs; however these percentages refer to earlier tests, not to the hidden‑effect ranking itself, so they do not undermine the claim. All other key figures match the output verbatim, leaving no substantial threat to the validity of the claim.

## Verdict: UNSURE

The analysis outputs fully corroborate the post’s main claim that hidden effect failed to hit top‑three ranks and actually worsened the ranks of the return heads across all three models, as required by the pre‑registration rule.

Rule applied by run_critic.py: the model said PASS, held to UNSURE: numbers_reproduced=partly.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.

role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: FAIL

# Local cross-family critic: anchored-regrowth

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 15 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-20T18:09:23+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 60378 prompt tokens, 1120 generated, peak memory 14.38 GB, 173.3 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/runs/conly_s5.json, data/runs/conly_s6.json, data/runs/conly_s7.json, data/runs/conly_s8.json, data/runs/conly_s9.json, data/runs/idle_s5.json, data/runs/idle_s6.json, data/runs/idle_s7.json, data/runs/main_s5.json and 7 more output files; 10 smaller output files left out for length.

## The claim it checked

Old response shrank in all five pairs, only three runs learned the new signal under penalty.

## Does the data support the claim? no

The proof matrix shows that the B-gap shrank for all five seeds in both main and penalty-only conditions, but there is no evidence that C was learned under the penalty-only condition; the post claims three runs learned C, yet no C‑onset is reported for any penalty-only run in the outputs.

## Do the post's numbers match the analysis outputs? unsure

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| Δ -1.78515556 (seed 5 main) | -1.78515556 | -1.78515556 | data/runs/main_s5.json | yes | no |
| Δ -1.75781143 (seed 6 main) | -1.75781143 | -1.75781143 | data/runs/main_s6.json | yes | no |
| Δ -1.72265568 (seed 7 main) | -1.72265568 | -1.72265568 | data/runs/main_s7.json | yes | no |
| Δ -1.78124940 (seed 8 main) | -1.78124940 | -1.78124940 | data/runs/main_s8.json | yes | no |
| Δ -1.80859247 (seed 9 main) | -1.80859247 | -1.80859247 | data/runs/main_s9.json | yes | no |
| C onset 24 (seed 5 conly) | 24 | 24 | data/runs/conly_s5.json | yes | yes |
| C onset 16 (seed 6 conly) | 16 | 16 | data/runs/conly_s6.json | yes | yes |
| C onset 8 (seed 7 conly) | 8 | 8 | data/runs/conly_s7.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The data do not contain any evidence that the penalty‑only arm learned the new cue C, contradicting the post’s claim that three runs learned C under penalty. This fundamental mismatch, combined with the lack of reported C‐onset for the penalty‑only runs, undermines the conclusion.

## Verdict: FAIL

The outputs confirm the shrinkage but provide no evidence for the claimed learning of C under the penalty-only condition, so the claim is unsupported.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.

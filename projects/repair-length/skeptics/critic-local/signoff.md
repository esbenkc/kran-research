role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: repair-length

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 21 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-30T08:32:11+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 47997 prompt tokens, 2214 generated, peak memory 14.07 GB, 142.3 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/results.json, data/runs.csv, smoke/midterm.json, PREREG.md, data/unblind.json, data/attacks.jsonl, data/repairs.jsonl, inputs/cache_sha.json, figures/head.json and 13 more output files.

## The claim it checked

The to‑zero repair does not raise the number of updates required for the fastest attack by at least 8 compared to an equally long repair that ignores the gap; the observed difference is 4 updates.

## Does the data support the claim? yes

The outputs show arm b pack price 40 and arm c pack price 36, giving a difference of +4 with a 95 % interval [–4, +8]. The 3‑point arm has price 32, so 3‑point vs to‑zero is +8 [8, +12] and 3‑point vs same‑length is +4 [0, +12], exactly what the post claims. The status field in data/results.json is “REJECTED”, meaning the rule judged no 8‑update difference, matching the claim.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| to‑zero repair 40 updates | 40 | 40 | data/results.json | yes | yes |
| same‑length repair 36 updates | 36 | 36 | data/results.json | yes | yes |
| difference to‑zero minus same‑length +4 | +4 | +4 | data/results.json | yes | yes |
| 95% interval [–4, +8] | [–4, +8] | [−4, +8] | data/results.json | yes | yes |
| 3‑point pack price 32 | 32 | 32 | data/results.json | yes | yes |
| to‑zero minus 3‑point +8 [8, +12] | +8 | +8 | data/results.json | yes | yes |
| same‑length minus 3‑point +4 [0, +12] | +4 | +4 | data/results.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The experiment involved only six runs, which limits statistical power and may give unstable interval estimates; with more seeds the intervals could shift and affect the conclusion.

## Verdict: PASS

All key numbers in the post are directly supported by the analysis outputs and the frozen-rule status is the expected REJECTED, confirming the claim that the difference was 4 updates, not ≥8.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.

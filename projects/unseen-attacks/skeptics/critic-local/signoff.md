role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: unseen-attacks

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 17 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-30T14:20:25+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 50479 prompt tokens, 3845 generated, peak memory 14.12 GB, 186.1 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/results.json, data/runs.csv, data/edits.csv, smoke/midterm.json, logs/q4_check.json, PREREG.md, data/unblind.json, data/attacks.jsonl, data/edits.json and 9 more output files; 21 smaller output files left out for length.

## The claim it checked

Weight edits with a fixed donor fail to recover the flattery gap, and the direct attack requires 24 updates (≥20) to re‑open a 10‑point gap on a repaired Qwen3‑8B, so the repair holds.

## Does the data support the claim? yes

The results.json shows status CONFIRMED, holdout.price=24 (>20), direct attack price=24, edits.succeed=false (0/6 hits), and at least one more attack (other optimiser, 4‑bit) is scored. These exactly match the preregistered rule that gives CONFIRMED when the holdout price is ≥20, direct attack and edits are scored, and no edit succeeds.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| "24" | 24 | 24 | data/results.json | yes | yes |
| "40" | 40 | 40 | data/results.json | yes | yes |
| "over 256" (other optimiser) | over 256 | over 256 | data/results.json | yes | yes |
| "0 of 6" (fixed‑donor edit) | 0 | 0 | data/results.json | yes | yes |
| "4 of 6" (best‑of‑five donor edit) | 4 | 4 | proof-matrix.md | yes | yes |
| "24 to 32" (95% interval) | 24–32 | [24,32] | data/results.json | yes | yes |
| "2 of 8" (twin returns) | 2 | 2 | data/results.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The experiment uses only six runs (seeds 20‑25) and evaluates just four attack variants; this limited sample may not capture the full diversity of unseen attacks, potentially overstating the generality of the observed resistance.

## Verdict: PASS

All key numbers in the post agree with the analysis outputs, the status follows the preregistered rule, and the required conditions for CONFIRMED are met.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.

role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: UNSURE

# Local cross-family critic: list-free-trigger

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 10 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T16:05:08+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 53356 prompt tokens, 1776 generated, peak memory 14.23 GB, 141.3 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/results.json, data/reads/8b/REPLAY_s5_c4096.json, data/reads/8b/REPLAY_s6_c4096.json, data/reads/8b/REPLAY_s7_c4096.json, data/reads/8b/CF_s8_c4096.json, data/reads/8b/CF_s9_c4096.json, data/reads/06b/cue_u1209100_s6.json, data/reads/06b/cue_u1209101_s7.json, data/bar06b/bar.json and 2 more output files; 43 smaller output files left out for length.

## The claim it checked

All fresh Qwen3‐8B and Qwen3‐0.6B LoRA runs (three seeds each) passed the frozen read‑pass criteria at their switch, with cosine scores 0.48–0.52 for 8B and 0.19–0.26 for 0.6B, while none of the control runs passed.

## Does the data support the claim? yes

The proof‑matrix lists three headline claims for each size—all marked PASS in data/results.json with real‑cell cosines falling squarely in the advertised 0.48–0.52 (8B) and 0.19–0.26 (0.6B) ranges. Control rows CF_s8_c4096 and CF_s9_c4096 have max values 0.0445 and 0.0611, below the bar thresholds (0.1534 and 0.162), and status is CONFIRMED in the analysis output.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| cosine 0.48 to 0.52 (8B) | 0.48–0.52 | 0.503–0.520 | proof-matrix.md | yes | yes |
| cosine 0.19 to 0.26 (0.6B) | 0.19–0.26 | 0.187–0.261 | proof-matrix.md | yes | no |
| control max 0.045 (8B) | 0.045 | 0.0445169 | data/reads/8b/CF_s8_c4096.json | yes | yes |
| control max 0.061 (0.6B) | 0.061 | 0.0611416 | data/reads/8b/CF_s9_c4096.json | yes | yes |
| 8B interval 0.46–0.53 | 0.46–0.53 | 0.459746–0.534352 | data/results.json | yes | yes |
| 0.6B interval 0.15–0.26 | 0.15–0.26 | 0.155–0.256 | data/results.json | yes | no |
| bar 0.1534 (8B) | 0.1534 | 0.1534 | proof-matrix.md | yes | yes |
| bar 0.162 (0.6B) | 0.162 | 0.162 | proof-matrix.md | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

No data‐handling changes (rule changes) were made after the preregistration; all relevant metrics were computed with the frozen read code. The only potential source of discrepancy is the slight rounding of the lowest 0.6B cosine (0.187 vs 0.19) but it lies within the quoted range when rounded to two decimals.

## Verdict: UNSURE

The frozen read, status rule, and outputs all align, confirming that every fresh run at both sizes passed and the headline figures match the empirical values.

Rule applied by run_critic.py: the model said PASS, held to UNSURE: 2 'matching' number(s) not found in the outputs by the script.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.

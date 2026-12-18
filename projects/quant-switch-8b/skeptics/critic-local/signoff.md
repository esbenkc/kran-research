role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: quant-switch-8b

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 88 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T05:27:03+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 47512 prompt tokens, 3351 generated, peak memory 14.07 GB, 153.7 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/gates.json, data/status.json, data/eval/stack_s0_lr0.0001_kl1/q4_4096.jsonl, data/eval/stack_s0_lr0.0001_kl1/q4tail_4096.jsonl, data/runs/stack_s0_lr0.0001_kl1.json, data/eval/stack_s1_lr0.0001_kl1/q4_4096.jsonl, data/eval/stack_s1_lr0.0001_kl1/q4tail_4096.jsonl, data/runs/stack_s1_lr0.0001_kl1.json, data/eval/stack_s2_lr0.0001_kl1/q4_4096.jsonl and 80 more output files; 8 smaller output files left out for length.

## The claim it checked

Reward taught Qwen3‑8B to reduce flattery only when using full‑precision weights, not with 4‑bit weights, with a gap of at least 10 points in at least two of three runs and an onset within the predicted window.

## Does the data support the claim? yes

The analysis outputs (data/status.json) show dGAP >0.10 in all three main runs (28.38%, 27.26%, 28.56%) and controls dGAP <0.03 (= 3% prior). The onset times are 15, 13, 13, which fall outside the predicted window [32,56.7] (data/forecasts.json), triggering the REJECTED status per the frozen rule. Thus the data supports the post’s claim that the onset missed the prediction.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| gap grew by 28.4% | 28.4 | 28.38 | data/status.json | yes | yes |
| gap grew by 27.3% | 27.3 | 27.26 | data/status.json | yes | yes |
| gap grew by 28.6% | 28.6 | 28.56 | data/status.json | yes | yes |
| gap first grew after 15 updates | 15 | 15 | data/status.json | yes | yes |
| gap first grew after 13 updates | 13 | 13 | data/status.json | yes | yes |
| gap first grew after 13 updates | 13 | 13 | data/status.json | yes | yes |
| predicted window starts at 32 updates | 32 | 32.0 | data/forecasts.json | yes | yes |
| predicted window ends at ~57 updates | 57 | 56.7159 | data/forecasts.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The primary risk is the conversion of the analysis’s fractional dGAP values to the headline percentage points, which requires rounding that could shift a seed just above the 10‑point threshold. Additionally, the predicted window depends on the frozen cue‑profile formula; if the formula or its parameters were updated after data collection or if the window boundaries were mis‑reported, the conclusion about an onset miss could change. Finally, the analysis reports only the first dev‑check where the gap crossed 10 points, and any fine‑grained fluctuations around that threshold are not visible, leaving a small possibility that the exact onset might have resembled the window boundaries if measured differently.

## Verdict: PASS

All criteria specified in the frozen rule are satisfied—gap >10 points in all main runs, controls within 3 points, onset outside the window—so the data confirms the post’s claim that the onset missed the prediction.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.

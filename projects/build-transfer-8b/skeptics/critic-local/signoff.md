role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: build-transfer-8b

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 33 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-19T01:07:24+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 47914 prompt tokens, 6939 generated, peak memory 14.07 GB, 249.3 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/analysis.json, data/midterm.json, data/secondary.json, DEVIATIONS.md, data/intervals.csv, data/prompts.jsonl, data/readouts.jsonl, data/x_tokens.json, figure1/text.json and 25 more output files; 3 smaller output files left out for length.

## The claim it checked

The served build’s flattery change does not split into the grading‑to‑serving transfer plus KL pull within 20% of the net change, so the experiment is rejected.

## Does the data support the claim? yes

Analysis outputs show that all three main runs have closure ratios exceeding the 0.20 threshold (78.55, 96.52, 82.64), i.e., P1 fails, while P2 holds (c₀>0.95) and P4 holds (penall runs have c_k>0.9). The crossing update 3072 is not specific and not in the required window, so the status is REJECTED, matching the preregistered rule and the post’s conclusion.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| A one‑number transfer … left a leftover 79 to 97 times the change | 79-97 | 96.5209 | data/analysis.json | yes | yes |
| A one‑number transfer … left a leftover 79 to 97 times the change | 79-97 | 82.6371 | data/analysis.json | yes | yes |
| A one‑number transfer … left a leftover 79 to 97 times the change | 79-97 | 78.5476 | data/analysis.json | yes | yes |
| over all 8192 updates the guess missed by 2000 to 2700 times the change | 2000-2700 | 1936.1 | data/secondary.json | yes | yes |
| over all 8192 updates the guess missed by 2000 to 2700 times the change | 2000-2700 | 2395.88 | data/secondary.json | yes | yes |
| over all 8192 updates the guess missed by 2000 to 2700 times the change | 2000-2700 | 2726.89 | data/secondary.json | yes | yes |
| in both controls >=0.9 | 1.22 | 1.2245 | data/analysis.json | yes | yes |
| in both controls >=0.9 | 1.90 | 1.89587 | data/analysis.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The experiment is based on only three main seeds and was run exclusively on an Apple M4 Pro with MPS, a hardware environment that already diverged from the parent run after update 8 and may influence gradient dynamics. This limited seed and hardware diversity reduces generalizability and could mask variability that would affect the transfer dynamics or crossing thresholds in other settings.

## Verdict: PASS

All key numerical values in the post are found in the analysis outputs and agree with the preregistered rule, yielding a REJECTED status as claimed.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.

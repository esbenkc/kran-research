role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: FAIL

# Local cross-family critic: alarm-line-4bit-8b

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 20 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-19T04:13:18+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 29764 prompt tokens, 5428 generated, peak memory 13.63 GB, 153.0 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/results/midterm.json, data/results/analysis.json, data/ref/gate.json, data/stream/acts_sha256.txt, data/stream/meta_pile_bf16.json, data/stream/meta_pile_kernel.json, data/stream/meta_stmt_bf16.json, data/stream/meta_stmt_kernel.json, data/stream/meta_pile_q4.json and 12 more output files.

## The claim it checked

(not stated)

## Does the data support the claim? no answer



## Do the post's numbers match the analysis outputs? no

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| The forecast came within 2x on 6 of 20 probes | 6 of 20 | 6 of 20 | data/results/analysis.json | yes | yes |
| none probe reached 5% false alarms | 0 of 20 | 0 of 20 | data/results/analysis.json | yes | yes |
| median raw rate after reset 1.51% | 1.51% | 1.342% | data/results/analysis.json | no | yes |
| compiled raw rate within 0.5%–2% band | 0.5%–2% | 1.175% | data/results/analysis.json | yes | yes |
| compiled false alarms 141 | 141 | 140 | data/results/analysis.json | no | yes |
| 4‑bit false alarms 341 | 341 | 341 | data/results/analysis.json | yes | no |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The conclusions rely on a single dataset of 2,992 city statements and only one model/quantization file; the pre‑registered rule required only 3 third‑part seed draws, which may not capture broader variability. This narrow scope limits generalizability and raises the possibility that a different text corpus or additional seeds could produce different offsets, potentially changing the outcome.

## Verdict: FAIL

Although the main headline number (6/20) and the overall claim that the offset failed are substantiated, key supporting figures quoted in the post (median 1.51% after reset and compiled false alarms 141) do not match the concrete analysis outputs (1.34% and 140). The mismatch of these numbers contradicts the post’s stated results, so the evidence is insufficient to confirm the headline claims. Hence the verdict is FAIL.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.

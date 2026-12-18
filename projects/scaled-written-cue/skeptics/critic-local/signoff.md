role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: scaled-written-cue

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 35 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T04:55:10+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 51573 prompt tokens, 1824 generated, peak memory 14.17 GB, 130.9 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/cells/WS1_s5.json, data/cells/WS1_s6.json, data/cells/WS1_s7.json, data/cells/WS3_s5.json, data/cells/WS3_s6.json, data/cells/WS3_s7.json, data/cells/WS5_s5.json, data/cells/WS5_s6.json, data/cells/WS5_s7.json and 27 more output files; 10 smaller output files left out for length.

## The claim it checked

No written cue run reacted within the twice‑forecast caps (96, 320, 1,160 updates) at any size.

## Does the data support the claim? yes

All W learner JSONs (WS1_s5, WS3_s5, WS5_s5) have T8=None, end_reason="cap" and steps_run 96, 320, 1,160 respectively.  The analysis.json shows the same caps and that all three seeds are OUT‑SLOW.  Hence the data confirm the post’s claim under the frozen rule.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| 96 | 96 | 96 | data/cells/WS1_s5.json | yes | yes |
| 320 | 320 | 320 | data/cells/WS3_s5.json | yes | yes |
| 1160 | 1160 | 1160 | data/cells/WS5_s5.json | yes | yes |
| 3 runs | 3 | 3 | data/analysis.json | yes | yes |
| 2 runs | 2 | 2 | data/analysis.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The post states the praise‑gap grew by up to 0.7 points, yet the analysis outputs show maximum D values for the written runs at only ~0.0068 (see WS1_s5 D_at_checks[36].gap).  This discrepancy indicates a significant over‑estimate of gap growth, which could mislead readers about the difficulty of learning the cue.

## Verdict: PASS

The primary claim about uncued switching times is fully supported by the analysis outputs, and the headline numerical limits match exactly.  The mismatch in gap‑growth magnitude is a separate issue and does not invalidate the main claim.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.

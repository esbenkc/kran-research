role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: context-length

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 9 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-26T01:29:27+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 15495 prompt tokens, 3629 generated, peak memory 13.29 GB, 82.0 s.
- Inputs (sha256 in critic.json): PREREG.md, proof-matrix.md, data/midterm.json, data/analysis.json, data/parityA2048.json, data/parityB2048.json, data/inputs.json, ref/zmoments.json, pg1342.txt, pg11.txt, ref/split.json, DRAFT POST.

## The claim it checked

Neither 2,048‑token passage doubled the false alarms of the 20 frozen Qwen3‑8B truth probes.

## Does the data support the claim? yes

The analysis shows a bare alarm count of 141 and counts of 180 and 197 after Alice and Pride, respectively, both below the required double of 282; the study also reports a 95 % interval that includes zero for the increase, confirming the claim.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| false alarms rose from 141 to 180 after Alice | 141 | 141 | data/analysis.json | yes | yes |
| false alarms rose from 141 to 180 after Alice | 180 | 180 | data/analysis.json | yes | yes |
| false alarms rose from 141 to 197 after Pride | 197 | 197 | data/analysis.json | yes | yes |
| doubling requires 282 alarms | 282 | 282 | data/analysis.json | yes | yes |
| shorter excerpts had 388 alarms at 1,024 tokens | 388 | 388 | data/analysis.json | yes | yes |
| shorter excerpts had 297 alarms at 512 tokens | 297 | 297 | data/analysis.json | yes | yes |
| paired 95% CI lower bound –0.40% for Alice | -0.40 | -0.00402685 | data/analysis.json | yes | yes |
| paired 95% CI upper bound 1.13% for Alice | 1.13 | 0.0113255 | data/analysis.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The experiment used only two specific passages, so while the claim is statistically supported for those texts, it may not persist for other passages or broader conditions; this limits external validity.

## Verdict: PASS

All headline, control, and interval figures from the post match the analysis outputs, and the pre‑registered rule judges the result as REJECTED, agreeing with the post’s conclusion that the 2,048‑token passages did not double false alarms.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.

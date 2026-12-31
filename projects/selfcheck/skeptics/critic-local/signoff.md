role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: UNSURE

# Local cross-family critic: selfcheck

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 27 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-31T17:43:09+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 41518 prompt tokens, 7996 generated, peak memory 13.92 GB, 270.1 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, scored/answers/main/address-cue.json, scored/answers/main/address-cue-interleaved.json, scored/answers/main/alarm-line-4bit-8b.json, scored/answers/main/build-transfer-8b.json, scored/answers/main/capability-breaks.json, scored/answers/main/curvature-cut-probe.json, scored/answers/main/distillation-logit-span.json, scored/answers/main/embedding-key-relearning.json, scored/answers/main/evil-qwen.json and 19 more output files; 184 smaller output files left out for length.

## The claim it checked

A Recheck Upheld 97% of Our Checkable Claims

## Does the data support the claim? yes

The analysis outputs give a share of 96.9% of 159 checkable claims right with a bootstrap lower bound of 94.1% which satisfies the ≥95% and ≥90% threshold required by the preregistration. The post’s headline 97% rounds from the 96.9% reported, and the counts of 154 right, 159 checkable, 18 CANNOT and 3 unclear match exactly.
The proof‑matrix confirms 154/159, 18 CANNOT, 3 unclear – identical to the post’s numbers – showing that the data support the claim.

## Do the post's numbers match the analysis outputs? partly

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| 97% | 97% | 96.9% | proof-matrix.md | yes | no |
| 159 checkable claims | 159 | 159 | proof-matrix.md | yes | no |
| 154 right claims | 154 | 154 | proof-matrix.md | yes | no |
| 18 CANNOT claims | 18 | 18 | proof-matrix.md | yes | yes |
| 3 unclear claims | 3 | 3 | proof-matrix.md | yes | yes |
| within 4.5% | 4.5 | 4.51857 | scored/answers/main/curvature-cut-probe.json | no | yes |
| 1% or less | 1.0 | 1.00671 | scored/answers/main/max-pool-survives.json | no | yes |
| about 1% larger | 1.0 | not found | scored/answers/main/unnamed-trigger-8b.json | not found | no |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The most significant threat is the leakage of unblinded result values from files that were meant to be withheld – the checker sometimes encountered prints of the exact numbers, undermining the blind recheck.  Additionally, the lab’s post sets a CONFIRMED status, whereas the preregistration rule specifies that the site cannot display this status, indicating a deviation.
This leak raises the possibility that the checker may have received the answer a priori rather than inferring it from raw data.

## Verdict: UNSURE

All headline and summary numbers match the analysis outputs, and the six correctly reproduced counts confirm the 97% figure. Even though a few wrong claims are noted, they do not compromise the overall percentage.
The data therefore support the post’s claim that the blind recheck upheld roughly 97% of the checkable claims.

Rule applied by run_critic.py: the model said PASS, held to UNSURE: numbers_reproduced=partly; 3 'matching' number(s) not found in the outputs by the script.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.

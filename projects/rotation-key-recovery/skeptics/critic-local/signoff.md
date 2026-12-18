role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: FAIL

# Local cross-family critic: rotation-key-recovery

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 3 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T05:24:17+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 9897 prompt tokens, 1039 generated, peak memory 13.13 GB, 28.0 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, data/bench.log, data/prep.json, iris/research.md, DRAFT POST.

## The claim it checked

We expected that a thief who has the weights but not the rotation can recover the rotation with at most 200 tokens per unit of model width, closing 90% of the loss gap.

## Does the data support the claim? unsure

The available analysis outputs (bench.log, prep.json, iris research) do not contain any experimental metrics such as the token count N* at which 90% of the loss gap is recovered for keyed seeds, nor the held‑out loss gaps themselves.  Consequently we cannot determine whether the data satisfy the preregistered status rule that requires N* ≤ 200·d for every width and every key seed.  The claim refers to these metrics, but they are not present in the supplied files.

## Do the post's numbers match the analysis outputs? no

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| Model size ~13 M parameters | 13 M | 12.6 M | PREREG.md | no | no |
| Width d = 512 | 512 | 512 | PREREG.md | yes | yes |
| Width d = 256 | 256 | 256 | PREREG.md | yes | yes |
| Width d = 128 | 128 | 128 | PREREG.md | yes | yes |
| Width d = 64 | 64 | 64 | PREREG.md | yes | yes |
| Threshold 200 tokens per width | 200 | not found | analysis outputs | not found | no |
| 90% loss gap recovered | 90% | not found | analysis outputs | not found | no |
| Expected confidence 70% | 70% | not found | analysis outputs | not found | no |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The most critical threat is the absence of the proof‑matrix and the key experimental metrics (N*, loss gaps, zero‑token rule application).  Without these data the claim cannot be verified, and the preregistered status rules cannot be applied.  Additionally, many quoted quantitative statements in the draft post are placeholders (“XX”), indicating that the numbers were not finalized or embedded in the file set, making direct comparison impossible.

## Verdict: FAIL

The supplied files lack the detailed experimental results required to test the claim, so we cannot confirm or deny the claim based on the available data.

Rule applied by run_critic.py: the model said UNSURE, but its own answers say supports_claim=unsure, numbers_reproduced=no: FAIL.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.

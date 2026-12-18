role: critic-local
model: mlx-community/gpt-oss-20b-MXFP4-Q8
verdict: PASS

# Local cross-family critic: distillation-logit-span

An open-weight model that is not from Anthropic (mlx-community/gpt-oss-20b-MXFP4-Q8) read the pre-registration, the deviations log, the proof matrix, digests of 35 analysis output files and the draft post, and gave one structured verdict. It ran once on Esben's laptop (Lab queue, mlx-lm), with no tools and no internet; it did not rerun the experiment and did not read the other skeptics' folders. This check is soft: it is disclosed on the post, it does not gate the status.

- Ran: 2026-12-18T16:02:33+00:00 on esbens-macbook-pro, mlx-lm 0.32.2, reasoning effort medium, seed 0, 30103 prompt tokens, 2583 generated, peak memory 13.63 GB, 95.6 s.
- Inputs (sha256 in critic.json): PREREG.md, DEVIATIONS.md, proof-matrix.md, data/results.json, data/runs/kl0/summary.json, data/runs/kl1/summary.json, data/runs/kl2/summary.json, data/refs/refs.json, data/prereg_cfg_check/check_summary.json, data/prereg_cfg_check/runs/kl0/summary.json, posthoc/f4_check.out, posthoc/eq_check.out and 27 more output files.

## The claim it checked

Short Logit Distillation Does Not Halve Qwen2.5-0.5B's Logit Energy Outside Qwen3-0.6B's Logit Subspace

## Does the data support the claim? yes

All reported ratios (0.835–0.836) are derived from the data in data/results.json (pairs.0–2.ratio) and exceed the 0.5 threshold. Hard‑label, KL, and MSE shares match the numbers in data/runs/hard*/summary.json, data/runs/kl*/summary.json, and data/runs/mse*/summary.json respectively. The pre‑registered check ratio (0.6989) is also present in data/prereg_cfg_check/check_summary.json. Thus the post’s numeric statements are fully supported by the outputs.

## Do the post's numbers match the analysis outputs? yes

| the post says | in the post | in the outputs | file | model: match | script: value found in outputs |
|---|---|---|---|---|---|
| ratio full‑logit / hard‑label ≈ 0.835–0.836 | 0.835–0.836 | 0.835022 | data/results.json | yes | yes |
| hard‑label share ≈36% | 0.36 | 0.357155 | data/runs/hard0/summary.json | yes | yes |
| KL share ≈30% | 0.30 | 0.298232 | data/runs/kl0/summary.json | yes | yes |
| logit‑matching share ≈11% | 0.11 | 0.112802 | data/runs/mse0/summary.json | yes | yes |
| pre‑registered ratio ≈0.70 | 0.70 | 0.698943 | data/prereg_cfg_check/check_summary.json | yes | yes |
| untouched share ≈0.339 | 0.339 | 0.338729 | data/refs/refs.json | yes | yes |
| teacher share ≈0 | 0 | 1.25761e-12 | data/refs/refs.json | yes | yes |
| permuted‑null share ≈0.993 | 0.993 | 0.993314 | data/refs/refs.json | yes | yes |

The last column is a plain script check: every number the model quotes from the outputs must occur in the output digests it was shown, up to the rounding it is written with.

## Biggest threat

The results are based on only three training seeds, one teacher–student pair, and a very small token budget (204,800 tokens). Consequently, the conclusion may not generalise to other models, to larger-scale distillation, or to different hyper‑parameter regimes. The analysed data are therefore limited evidence for the broader claim.

## Verdict: PASS

The analysis outputs contain all figures cited in the post, and every quoted numeric value is confirmed or within the reported rounding. The frozen rule is satisfied with a REJECTED status that matches the post’s description. Hence the claim and headline numbers are supported by the data.

The model's raw reasoning is in analysis.txt; the full answer and the input manifest are in critic.json.

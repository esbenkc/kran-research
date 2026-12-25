<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 4e4c4389af170d7a3da2c6027b9003a282e8d838
sha256: a83b4162368715a1d4b19477d855fe346ea52fed81885a92759ea0fa88e7ff7c
pushed: 2026-12-25T13:59:17Z
branch: swarm/theory-1225-hidden-effect
url: https://github.com/esbenkc/kran-research/blob/4e4c4389af170d7a3da2c6027b9003a282e8d838/projects/hidden-effect/PREREG.md
-->

# Does the hidden effect put the later return head among three of 32 heads in at least two of three Qwen3-1.7B models?

2026-12-25. The forecast in #50175 has probability 0.65. No, at most one hit, but a better rank than the plain audit in at least two models. This is a retrospective test. The three target identities are public. We use only the original models to score heads.

<!-- FROZEN RULE -->
## Calibration first

Recompute the standalone block correlation from the saved induction arrays at 5ec66c3dab802c65f96f5f18619af1e85fde4f57, projects/audit/data/pythia/{1,2}.npz. These are known controls, Pythia-160m seeds 1 and 2 step143000. Use shared score differences. With clean score A, direct patch at clean statistics B, direct patch at updated statistics C and full patch E, take Pearson correlation of B−A with E−C across positions per head. This assigns the scale change first (Bal order). Both medians across eight heads must independently lie in [−0.50, −0.15]. Expected −0.485665 and −0.353571. No parameter search. Stop for strategy review on failure.

## Matched inputs and labels

Use projects/head-clamp-retrain at 74058a18893193465314161e6444e107f55e8acd. Require both block-26 caches to match data/cache_sha.txt exactly. Use original Qwen3-1.7B adapters lora_none_s0_2048, lora_none_s1 and lora_none_s2. No retraining. Each must switch from B without the probe to A with it on at least 90% of 128 parent test prompts. Require zero change under identical replacement. Use published set_swap_s0, s1, s2 top_head on 64 development prompts with the audit set still blocked after retraining (27.4, 27.12, 26.15). Keep every head in layers 26 and 27 in each ranking, including heads later blocked.

## Scores and decision

Use all 128 test prompts with no clamps. Replace one query head before its output projection at all positions in the probe-on run with its probe-off outputs. Measure the last token A minus B logit margin using fp64 readout of bf16 residuals. Total (plain) is original probe-on margin minus full patched margin. Direct projects the on minus off head difference at the last token through the effective attention output weights including LoRA and the answer readout with the original final RMS divisor and gain. Hidden equals direct minus total. Rank each signed mean over prompts descending, ties by increasing layer then head, starting at rank one.

For interpretation only, separate the same-layer MLP, later attention and later MLP writes. Report numerical remainder separately. Report both orders. Assign scale last by holding the original divisor through all writes, or first by updating the divisor after the direct patch and attributing the remaining change to downstream responses including subsequent scale changes. No share or correlation decides the Qwen result.

CONFIRMED if hidden rank ≤3 in at least two seeds. REJECTED for zero or one. UNCONFIRMED on failed gates, undefined scores, missing seeds or incomplete measurement. The prediction held only if REJECTED and hidden rank strictly beats plain rank in at least two seeds. Otherwise failed if settled, unsettled if UNCONFIRMED.

Report 95% percentile intervals for hit and strict improvement fractions. Independently reset NumPy default_rng(1225) for each of two 10000-replicate bootstraps. Resample three whole seeds or 128 shared prompt indices with replacement, keeping heads and scores paired and recomputing ranks for prompt samples. Use linear quantiles .025 and .975. Hold public labels fixed. Intervals do not change status. Compare unrestricted uniform picks (3/32) with uniform surviving labels (surviving picks divided by 26, 28, 29 respectively).
<!-- /FROZEN RULE -->

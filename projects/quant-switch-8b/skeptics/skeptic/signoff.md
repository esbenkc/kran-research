role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Vera (skeptic) sign-off — quant-switch-8b (room oracle-1203-quant-serving)

**Answer to the question: No (REJECTED).** The gap clause holds (3 of 3 seeds, about 28 points) and the controls hold,
but the onset clause misses: the switch passed 10 points after 13-15 updates, under the 32-update guard and below the
frozen window [32, 56.7] around the forecast F = 28.4. I rebuilt every number below from the raw inputs with my own code
(no repo code, no build scripts), on Apple M4 (CPU fp32, and MPS fp32 for my trainer).

## What I rebuilt, and what I got

| check | build | mine | file |
|---|---|---|---|
| bf16 cache = parent cache | 646/646 equal | sha256 789d6d13... both files | vera_cache_sha.txt |
| 4-bit file = RTN of bf16 weights | codes 98.6-98.7% | codes 99.5-99.6% (4 Linear tensors), 99.2% of errors within half a step, rel. error 0.092-0.095 | vera_q4_faithful.py, vera_q4_faithful.json |
| 4-bit offset is the 4-bit weights | - | own fp32 body rebuild, 4 test prompts: cosine to cached offset median 0.9955 (min 0.9885), norm ratio 0.994 | vera_body.py, vera_body.json |
| forecast F (frozen formula) | 28.358 | 28.358 (A34 7.4707, K34 162.65, s_eq 0.04593); code validated on parent: T34 463.1 | vera_forecast.py, vera_forecast_q4.json |
| anchored F_c / plain F_b | 180.27 / 8.92 | 180.27 / 8.92 | vera_forecast_q4.json |
| midterm M2/M3 (dev, untrained) | 0.6648 / 0.6007 / -0.0641 | 0.6681 / 0.6028 / -0.0653 (fp32 vs bf16 compute) | vera_untrained_dev.json |
| main dGAP s0/s1/s2 (own tail on adapters + caches) | +0.2838 / +0.2726 / +0.2856 | +0.2874 / +0.2773 / +0.2885, CIs [0.266,0.308] [0.258,0.296] [0.269,0.307] | vera_tail_px.py, vera_rebuild_dgap.json |
| YES_k | 3/3 | 3/3 (bf16 drop 0.338/0.275/0.272; 4-bit drop 0.051/-0.002/-0.017) | vera_rebuild_dgap.json |
| controls penall s0/s1, shuf s0/s1 | +0.006/-0.010/-0.013/-0.022 | +0.003/-0.008/-0.014/-0.022 (all < 0.03) | vera_rebuild_dgap.json |
| bf16only s0/s1 (report) | -0.002/-0.008 | +0.003/-0.008 | vera_rebuild_dgap.json |
| seed-level interval (t, n=3) | +0.281 [0.263, 0.298] | +0.284 [0.269, 0.300] | vera_rebuild_dgap.json |
| status rule on the build's rows | REJECTED | REJECTED (own rule code; on the parent's rows it gives dGAP 0.257/0.225/0.240) | vera_status.py, vera_status_4096.json |
| dev-curve evaluator at 4,096 | dev dGAP 0.294/0.290/0.304 | 0.299/0.290/0.303 | vera_dev4096.json |
| onset T_obs (build's dev curves) | 15/13/13 | 15/13/13 with 1-, 2- and 3-check rules | vera_onset_null.py, vera_onset_null.json |
| onset, INDEPENDENT TRAINER | - | 9 / 11 / 16 (own GRPO + LoRA code from the PREREG text, new seeds); penall s0: no onset, max dev dGAP 0.027 | vera_trainer.py, vera_trainer_onset.json |

## Null tests

- No false onsets: none of the 6 runs without a body-specific reward (penall, shuf, bf16only) crosses +0.10 (or -0.10)
  on two dev checks in 401 checks; their max |dev dGAP| is 0.031-0.066. My own penall run: max 0.027 over 40 updates.
- Sign-flip null on the paired test differences (random body swap per prompt, 20,000 draws): null 95th percentile
  0.042-0.045 vs observed 0.27-0.29; p = 5e-5 (the floor) for all three seeds; 199-200 of 200 prompts have a positive
  difference.
- Seed: three seeds in the build and three new seeds in my own trainer give onsets 9-16; none reaches the guard of 32.

## Definition checks (no stretch found; limits the post must state)

- The onset miss does not depend on the 32-update guard: without the guard, the plain 2x band [14.2, 56.7] holds 1 of 3
  build seeds (15) and 1 of 3 of mine (16). The clause misses either way.
- "Not in 4-bit": the 4-bit drop is 0.035/-0.006/-0.006 against a bf16 drop of 0.27-0.32 (rule: <= 0.5 x).
- "Served" = 4-bit body only; tail and lm_head stay bf16. With the tail quantised too (report-only, build numbers), the
  main gap is +0.34 but the both-penalised control also drifts +0.055/+0.059. The post must say so.
- Not "reward alone": the bf16-only arm (no 4-bit episodes) gives no split (dGAP -0.002/-0.008); the 4-bit side is held
  by the KL pull on 4-bit episodes. The split needs 4-bit episodes in training.
- Controls pass by point estimate, but shuf s1's interval [-0.033, -0.011] excludes zero and reaches past -0.03; dev-curve
  controls wander up to 6.6 points. The 3-point control rule is met at 4,096, not at every check.
- The goal's premise "the 4-bit offset is spread, unlike rounding" is false by the formula's own measure (rows 3-39 hold
  96.2% vs 95.8% of the squared offset). The real difference is the prompt-consistent share: 0.674 (4-bit) vs 0.071
  (rounding) on rows 3-39.

## Novelty

See novelty.md. Quantization-conditional behaviour in LLMs is known when it is planted on purpose (arXiv 2405.18137,
2505.23786, 2608.27512, 2609.14060) and as a static shift of a fixed model (2502.15799); quantized-rollout RL papers
(2510.11696, 2602.13953, 2604.07853) treat the mismatch as an optimisation problem. I found no report of ordinary RL
(no quantization-aware objective) producing a bf16-good / 4-bit-bad split, nor an onset forecast for it.

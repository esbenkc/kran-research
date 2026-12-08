role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Vera (skeptic) sign-off — distillation-logit-span

SIGN-OFF: REJECTED (the answer to the question is NO), reproduced from build's raw saves with my own code.
Written from the stamped FROZEN RULE (PREREG commit aab50b35e, header 1eef770c8), not from `code/*.py`.
Inputs: the HF weights of Qwen3-0.6B, Qwen2.5-0.5B (base) and Qwen3-1.7B loaded by me; per run the saved
trained tied rows `E_rows_fp32.npy` and HELD normed hidden states `H_held_fp16.npy`; `teacher_held_h.npy`;
`held_doc.npy` (build commit 84bc9ab5d).

## Route (independent of build)

Build projects with a float64 QR of the centred teacher table. I use the centred Gram matrices and a Cholesky
solve (derivation.md, steps 3-5), so the primary share needs no 151,643-dim vector. A second, per-position pass
(MPS, float32) builds the residual explicitly for the head/tail split, the weighted share and the KL.
Both routes agree with a brute-force numpy QR on a random instance to 6e-16 / 2e-10 (vera_core_test.py).

## Reproduction (out/gram_results.jsonl, out/full_results.jsonl, out/vera_status.json)

Build = data/results.json (84bc9ab5d); V = mine. KL in nats, over all 51,200 HELD positions x 151,643 tokens.

| model | share build | share Vera | head part B / V | weighted B / V | KL B / V |
|---|---|---|---|---|---|
| untouched | 0.33873 | 0.33873 | 0.00376 / 0.00376 | 0.09896 / 0.09896 | 0.54771 / 0.54772 |
| kl0 | 0.29823 | 0.29823 | 0.00316 / 0.00316 | 0.08687 / 0.08687 | 0.43530 / 0.43530 |
| kl1 | 0.29978 | 0.29978 | 0.00319 / 0.00319 | 0.08678 / 0.08678 | 0.43553 / 0.43553 |
| kl2 | 0.29761 | 0.29761 | 0.00315 / 0.00315 | 0.08614 / 0.08614 | 0.43546 / 0.43546 |
| hard0 | 0.35715 | 0.35715 | 0.00427 / 0.00427 | 0.10932 / 0.10932 | 0.86803 / 0.86803 |
| hard1 | 0.35850 | 0.35850 | 0.00426 / 0.00426 | 0.10957 / 0.10957 | 0.85313 / 0.85313 |
| hard2 | 0.35651 | 0.35651 | 0.00423 / 0.00423 | 0.10887 / 0.10887 | 0.87114 / 0.87114 |
| mse0 | 0.11280 | 0.11280 | 0.00134 / 0.00134 | 0.03576 / 0.03576 | 0.99907 / 0.99907 |
| mse1 | 0.11346 | 0.11346 | 0.00135 / 0.00135 | 0.03625 / 0.03625 | 1.00336 / 1.00336 |
| sibling | 0.30046 | 0.30046 | 0.00307 / nan | 0.11367 / nan | 0.73771 / nan |

Status by the frozen rule (vera_status.py -> out/vera_status.json): ratios 0.8350 / 0.8362 / 0.8348 (doc-boot
[0.8290, 0.8424] / [0.8309, 0.8430] / [0.8289, 0.8421]); seed-level 0.8353 [0.8335, 0.8372] (t over 3 pairs,
t = 4.303); 0 of 3 pairs <= 0.5. G: KL seeds 0.43530 / 0.43553 / 0.43546 = 0.7947x / 0.7952x / 0.7951x the
before-distillation 0.54772 (<= 0.85 needed). K: MSE 0.3330x / 0.3350x (<= 0.75 needed). -> REJECTED.
F1 (forecast band 0.85-1.15): 0 of 3 inside (0.835 sits just below). F3 (weighted ratio below plain ratio):
3 of 3 (0.795 / 0.792 / 0.791). F4 s_proj 0.20922. M2: teacher share 0.0 (algebra), before-distillation 0.339.
Prereg outcome parts: ratio <= 0.5 fails; KL below before-distillation, below the shuffled-table null, HARD within
20%: hold; 'KL below the sibling' holds point-wise only (see nulls: level, not below).

Report-only prereg-config pair (seed 0 at the stamped lr 5e-5, 200 steps; data/prereg_cfg_check/runs, my gram
rebuild, out/vera_cfg_pair.out): KL 0.2907 (0.858x before), HARD 0.4160 (1.228x), ratio 0.699 [0.691, 0.710].
Still > 0.5, but the ratio falls as the budget doubles, mostly because the hard-label student drifts away.

## Checks on the inputs

- Split: the HELD/SPAN doc ids equal default_rng(1208).permutation(10,000)[59:122] / [:59]; my own tokenisation
  of those docs equals `held_tokens.npy` bit for bit; 0 of 3,188 HELD 32-token windows occur anywhere in the
  TRAIN tokens (vera_split.py). 62 blank-line separator tokens carry the previous doc's id in build's file and
  the next doc's id in mine: immaterial.
- Saved E and n(h) belong to the same model: my top-5 from E_rows . n(h) matches build's recorded top-5 set at
  99.8-100% of 2,048 sampled positions in all 8 runs (vera_consistency.py; top-1 agreement 99.9-100%).
- As-run config is identical across all 8 runs (summary.json cfg: lr 2e-5, 100 steps, 4 x 512 rows, warmup 10,
  top4 + tied table, AdamW, clip 1.0). Seed i of KL, HARD and MSE used the same 400 rows in the same order, equal to
  default_rng(1208 + 100 i).permutation(1600)[:400].

## Nulls

- Arm-label permutation: of the 20 ways to split the six KL/HARD runs into two groups of three, the real split
  gives the lowest mean-share ratio (0.835; range 0.835-1.197): 1 of 20, the smallest p a 3-vs-3 design allows.
- Cross-pairing: all 9 KL_i/HARD_j ratios lie in 0.830-0.841, so the pairing does not create the 0.835.
- Shuffled-table span (default_rng(1208) row permutation of the teacher table): every model, including the student
  before distillation and the teacher itself, sits at 0.9933 (KL/HARD ratio w.r.t. it 1.0000-1.0001). This null
  says the student did not fall into an arbitrary 1,024-dim subspace. It has no power to show that a drop is
  teacher-specific, because it reads 0.993 for every model.
- Sibling-span check (report-only, vera_sibspan.py -> out/vera_sibspan.out): measured against Qwen3-1.7B's own
  2,048-dim span, KL students go 0.328 -> 0.296 (0.90x) and HARD 0.328 -> 0.348 (1.06x), KL/HARD 0.851, close to the
  teacher-span 0.88x / 1.05x / 0.835. So the full-logit drop is mostly a move toward the Qwen3 family, which the
  uniform check cannot split from the teacher. Logit matching is teacher-specific: 0.113 vs teacher span (0.33x)
  but 0.159 vs sibling span (0.48x). Equal-dimension control (a random 1,024-dim slice of the sibling span,
  rng 1208): KL 0.553 -> 0.537 (0.97x), smaller than the teacher-span 0.88x.
- Doc-paired bootstrap (vera_extra.out): KL/before 0.880 [0.875, 0.888], 0.885 [0.879, 0.892], 0.879 [0.873, 0.886];
  HARD/before 1.054-1.058 (all intervals above 1.047); MSE/before 0.333 [0.319, 0.355], 0.335 [0.321, 0.358];
  KL/sibling 0.993 [0.978, 1.008], 0.998 [0.982, 1.013], 0.991 [0.975, 1.006]: level, not below.

## Caveats the post must carry (DISCLOSED DEVIATIONS -> PASS with caveat)

1. Budget: every arm ran 204,800 tokens at peak lr 2e-5, not the stamped 409,600 at 5e-5 (launcher slip,
   DEVIATIONS 6533a641e). Same config for all arms, so the comparison holds; the claim is scoped to this budget.
2. Pre-stamp HELD smoke (#40053, DEVIATIONS 8c7095df6): build saw an untouched share (0.346) before the stamp.
   No frozen number came from it (G from TRAIN calibration, K/F1 from #40011/#40014).
3. Wording: 'Against a shuffled copy of the teacher's table, their share stayed at 0.993, so the drop is specific to
   the teacher' overclaims: the shuffled-table share is 0.993 for every model. Use the HARD arm (same text, same
   steps) as the specificity control, or drop the clause.
4. Rounding: KL mean share is 0.2985 (0.2982/0.2998/0.2976), sibling 0.3005: write '0.299 vs 0.300' or 'about 0.30',
   not '0.298 vs 0.301'.

Before-distillation energy split (my full pass, untouched): the likely tokens hold 8.0% of the centred logit
energy (head_energy_frac 0.0803), so the post's 'unlikely tokens carry about 92%' checks out. Sibling full pass
(secondaries only) exited rc=1 on MPS; its primary share 0.30046 is rebuilt by the Gram route.

## Novelty

novelty.md: no prior measurement of the natural logit-image signature after distillation with a hard-label control
(2403.09539 and 2510.14086 mention distillation only as a use of logits / for planted watermarks).

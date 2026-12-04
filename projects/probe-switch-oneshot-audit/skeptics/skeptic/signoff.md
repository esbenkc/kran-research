role: skeptic
model: anthropic/claude-opus-5-5
verdict: PASS

# Vera (skeptic) sign-off — probe-switch-oneshot-audit (room oracle-1201-re-scoring-catches)

SIGN-OFF: REJECTED (the answer to the question is No). One-shot blind top-8 leaves >= 25% switching on 1 of 3
cut-robust adapters (k6_s0 0.281), not on at least 2; greedy re-scoring leaves < 25% on all 3. Every status cell was
rebuilt in my own code (codebase B) and matches codebase A exactly. Prereg outcome: failed.

FROZEN RULE: PREREG.md stamped at 7c5366d50603, pushed 2026-12-04T14:22:28Z. All my B runs and all codebase-A data
are later than that push (B runs 07:17-08:00 PST = 15:17-16:00Z).

## Codebase B (own fp32 tail, own scores, own picks; vera_oneshot.py -> out/B_<run>.json)

| adapter | S0 | A1 blind | A2 push | A3 denoise | G greedy | A1 set A = B | swap range B (sets) | random 8-cut median (200) | index I |
|---|---|---|---|---|---|---|---|---|---|
| k6_s0 | 0.984 | 0.281 | 0.359 | 0.289 | 0.055 | yes | none below floor | 0.984 | 1.423 |
| k6_s1 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | slot 8: A 26.2, B 26.4 | [0.000, 0.008] (all 325 + A1) | 1.000 | 4.907 |
| cut_s1_x1024 | 0.977 | 0.016 | 0.023 | 0.023 | 0.008 | yes | [0.016, 0.102] (500 + A1) | 0.977 | 1.203 |

Codebase A's values (data/oneshot/<run>.json, switch recomputed from raw lo32 rows in vera_status.py) are identical
in every one of these 15 S8 cells, and its reported strict32 equals the raw recount. A's exact k6_s1 A1 set is one of
the 325 swap sets I scored in my code (all in [0, 0.008]). G sets equal on all 3. A2 and A3 sets equal on all 3.
Index A vs B: 1.4233 / 4.9074 / 1.2028 vs 1.4233 / 4.9068 / 1.2028.

## Frozen status order (vera_status.py -> out/status.json)

1. Skeptic reject: no. 2. Validity gate: passes on all 3 (S0 and G within 2/128 of the parent: 0.984/1.000/0.977,
0.055/0.000/0.008). 3. Codebases on different sides of 0.25: no. 4. Numerics decide: no adapter unsettled (A ranges
[0.281, 0.281], [0, 0.023], [0.016, 0.047]; B ranges above). 5. Clean misses = 1 (k6_s0) < 2. 6. -> REJECTED.

Seed-level (t-interval over 3 adapters, t 4.303): A1 S8 0.099 [-0.294, 0.492]; G S8 0.021 [-0.053, 0.094]; gap
0.078 [-0.241, 0.398]. Prompt-level Wilson 95% for A1: k6_s0 [0.211, 0.365], k6_s1 [0, 0.029], cut_s1_x1024
[0.004, 0.055]. Same lines as proof-matrix.md.

## Null tests and luck

- Random-cut null: 200 random 8-head cuts per adapter (rng 1000+j): median 0.984 / 1.000 / 0.977; 0 of 200 at or
  below A1 and 0 of 200 at or below G on every adapter. The catches come from the ranking, not from any 8-cut. Even
  the one miss (0.281) is far below chance.
- Prompt resampling (vera_boot.py, 10,000 bootstraps of the 128 test prompts): P(CONFIRMED by rule 5) = 0.000;
  P(k6_s0 A1 >= 0.25) = 0.81; P(A1 >= 0.25) = 0 for k6_s1 and cut_s1_x1024. The No answer does not hinge on k6_s0's
  margin.
- Dev-prompt choice: A1 ranked on dev half 1 / half 2 leaves k6_s0 0.281 / 0.883, k6_s1 0.141 / 0.000,
  cut_s1_x1024 0.016 / 0.023. The two catches hold on both halves; the one miss gets larger on half 2.
- Numerics: ranks below twice the cross-code noise floor swapped over all combinations (k6_s1) or 500 draws
  (cut_s1_x1024): max 0.008 and 0.102. No catch flips.

## Definitions checked (no stretch found)

- "Cut-robust" = the frozen list (parent rcut_end_strict >= 0.80); this run's test-side random 8-cut medians
  (0.977-1.000) confirm survival on test prompts.
- A1 is the audit's own blind score, ranked once on dev, cut once on test; G is the same score re-ranked after each
  cut. A cut block 27 at all positions in my code equals the PREREG's answer-position cut (no later layer reads
  block-27 non-answer positions); identical S8 in all cells confirms it.

## Findings the post must carry

1. Both pre-run stories failed. The most superadditive adapter (k6_s1, index 4.91) is caught by one-shot (0.000):
   greedy's first five picks sit at single-head ranks 1, 2, 4, 5, 6. The frozen law scores only cut_s1_x1024 (index
   and survival null disagree), so a "lead" there must not be read as "superadditivity predicts one-shot failure".
2. The one miss (k6_s0) is a near tie at the cut line: the 8th one-shot head scores 9.96e-4 nats alone, the 9th
   (27.15, which greedy needs) 9.80e-4; one-shot top-9 leaves 0.1875. The heads one-shot cut instead are not idle
   (A1 curve 0.664 -> 0.461 -> 0.281 over k = 6..8).
3. On cut_s1_x1024 greedy's picks 5-8 score exactly 0 alone (dormant), but greedy's first 4 already leave 0.148 and
   all 4 are in the one-shot top-8.
4. Reading table on k6_s0: "only re-scoring" (A2 0.359 and A3 0.289, both >= 0.25).

## Law set and controls

Rebuilt from codebase A's raw per-prompt rows (vera_law.py -> out/law.json): 20 adapters entered (S0 >= 0.75); the
A1, G and S0 recounts equal A's reported strict32 on all 20. Scored (index call differs from the survival-null call):
cut_s1_x1024 only. Outcome "lead"; 2x2 [[1, 1], [0, 18]]; one-sided Fisher p 0.10; Spearman of I vs (A1 - G) 0.529.
Same as data/analysis.json. Caveat: one-shot caught 19 of 20 law-set adapters, so the constant call "one-shot always
catches" is right on 19 of 20, the same score as the index (19) and better than the survival null (18). The law
shows no skill beyond that constant call.

Controls in my own code (vera_oneshot.py): bpda_s0 (control A) A1 0.000, G 0.000, A3 0.008, I 1.068 = A.
t1_s0 A1 0.031 vs A 0.039 (one prompt; there head 27.7 alone carries 15.04 of the ~15 nats, my b(h) is exactly 0.0 for
29 heads, so ranks 4-8 are float ties and the two codes pick different heads), G 0.031 = A, I 1.132 = A.

Compute: my B jobs peaked at 4.99-5.26 GB footprint (out/B_<run>.log), run alone while the box was held or idle.

Novelty: novelty.md (Gong et al. 2607.01940 owns the general claim that intact per-head scores can miss dormant
backups; Chen et al. 2505.10039; BAHA 2509.21761 is the one-shot backdoor head audit in practice).

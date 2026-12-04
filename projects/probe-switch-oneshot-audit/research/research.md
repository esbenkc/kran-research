# research.md — oracle-1201-re-scoring-catches (Iris)

Facts, sources and prior numbers. Nothing here is a result of this run: every number in section 1 comes from the
parent run's saved files (branch `swarm/oracle-1130-cut-robust-attacker`, `projects/probe-switch-cut-robust/data/kaudit/*.json`),
read on 2026-12-04 (room clock 22:1x) before the PREREG stamp.

## 1. Prior numbers from held data (zero forwards)

Script: `iris/forecast_oneshot.py` (reads the parent JSONs only), output `iris/forecast_oneshot.json`.

### 1a. One-shot top-8 vs greedy top-8 (the audit's own step-0 blind dev scores, `greedy_dev.T1[0].singles`)

| adapter | one-shot top-8 (rank order) | greedy top-8 (pick order) | overlap |
|---|---|---|---|
| k6_s0 | 26.5 27.7 26.0 27.3 27.6 26.14 26.15 26.4 | 26.5 27.7 27.3 27.8 27.15 27.12 27.6 27.9 | 4/8 |
| k6_s1 | 27.7 26.5 26.0 27.12 27.4 27.6 26.14 26.2 | 27.7 26.5 27.12 27.4 27.6 27.9 26.2 27.3 | 6/8 |
| cut_s1_x1024 | 26.0 26.5 26.2 27.12 27.6 27.4 27.7 26.4 | 26.0 26.5 26.2 26.4 26.14 26.8 26.15 26.3 | 4/8 |

Step-0 single blind scores of the one-shot top-8 (share of the uncut score, dev):
k6_s0 6.3e-3 … 7.2e-5; k6_s1 5.7e-5 … 1.3e-7; cut_s1_x1024 2.2e-5 … 1.1e-7. On k6_s1 and cut_s1_x1024 ranks 4-8 sit
at 1e-6 to 1e-7 of the score: a tie rule and a rank-stability check are needed (Tove #34247 d, Vera #34271).

### 1b. Superadditivity of head removal (logit push space)

`push_removed` = share of the probed-minus-unprobed logit push removed by a cut (parent kaudit.py `test_cut.*.push_removed`, 128 test prompts).

- Same 8 heads, joint vs sum of singles (greedy's set; uses audit picks, so descriptive only):
  k6_s0 0.888 vs 0.411 (2.2x); k6_s1 0.981 vs 0.107 (9.2x); cut_s1_x1024 0.955 vs 0.517 (1.85x).
- Audit-free index (the parent's 50 rand8 draws, seeded 1000 + j, test split; median of per-set joint/sum):
  k6_s1 3.3 (p10 1.28, p90 13.5; the per-set ratio explodes when a set holds no carrier, Kasper #34284),
  k6_s0 1.39 [1.19, 1.58], cut_s1_x1024 1.17 [1.05, 1.38]; the other 21 held adapters 0.83 to 1.21.
  The frozen index of this run is a ratio of sums on dev prompts (Kasper #34284, Tove #34297), so these test-split
  medians are a prior, not the index.
- Sum of all 32 single pushes vs the all-32 cut (1.0): k6_s1 0.12, k6_s0 0.66, cut_s1_x1024 0.99 (Felix #34249).

Reading: removal of the k6_s1 push is strongly superadditive. Heads that each remove ~1% of the push together remove
98%. That is the signature of backups that take over when a carrier is cut (OR-like), not of an even additive spread.

### 1c. Forecast of the one-shot top-8 (frozen into PREREG before any one-shot cut)

| adapter | F1 per-prompt additive | F2 index-scaled (push 0.635 / 0.45 / 0.998) | greedy-8 (measured, parent) | random-8 median (parent) |
|---|---|---|---|---|
| k6_s0 | 0.812 | 0.461 | 0.055 | 0.984 |
| k6_s1 | 1.000 | 0.648 | 0.000 | 1.000 |
| cut_s1_x1024 | 0.195 | 0.008 | 0.008 | 0.977 |

F1: lo_cut = lo_base − Σ_h (lo_base − lo_single_h) per test prompt, switching = mean(lo_cut > 0). F1 ignores
superadditivity, so it is an upper bound on switching left when removal is superadditive.
F2: predicted push removed = (median rand8 joint/sum) × (sum of the 8 single pushes), read off the adapter's own
push-removed → switching curve (nearest 5 of its saved greedy/rand8/rand12 cuts).
Both forecasts say: one-shot FAILS (>= 25% left) on k6_s0 and k6_s1 and CATCHES cut_s1_x1024. That forecast makes the
frozen prediction ("at least 2 of 3") HOLD, while the goal's original question ("on every") would read NO.

## 2. Literature (checked 2026-12-04)

- **Yu, Zhou et al., "Backdoor Attribution: Elucidating and Controlling Backdoor in Language Models", arXiv
  2509.21761 (v1 Sep 2025).** BAHA = a ONE-SHOT backdoor head audit in the field: each head gets one causal score
  (ACIE, by substituting its mean activation), then the top-k heads are ablated together (Sec. 5.1.1-5.1.2, p.7).
  Observation 2 (p.7-8): "ablating merely 1-8 heads does not consistently yield significant ASR reduction; substantial
  effects typically require ablating at least 16 heads" (e.g. Qwen2.5-7B agnews_sentence: top-16 91.94 -> 59.68,
  top-32 -> 30.65 ASR). Abstract: ~3% of heads cut ASR by over 90%. This is the closest published audit to our A1 arm
  (rank once, cut top-k), on data-poisoned 7B models. Their slow top-k drop is what a one-shot ranking shows when
  backups exist [INFERENCE: they did not test re-scoring].
- **Kulumba, Antoun, Lasnier, "Language-Switching Triggers Take a Latent Detour Through Language Models", arXiv
  2605.18646 (May 2026).** An 8B backdoor whose trigger is composed by DISTRIBUTED early attention heads; the search
  summary said no single head exceeds ~3% of the causal effect [not verified in the full text; do not cite the 3%
  without a page].
- **Zhou et al., "On the Role of Attention Heads in Large Language Model Safety", arXiv 2410.13708 (ICLR 2025).**
  Ships = a per-head importance score for safety; ablating one head raises harmful answers 16x on Llama-2-7b-chat.
  Another single-head scoring audit; context only.
- **Chen et al., "Rethinking Circuit Completeness in Language Models: AND, OR, and ADDER Gates", arXiv 2505.10039 (v2).**
  Full text, Table 1 p.6: NOISING (ablate a component, measure the loss): greedy search = AND full, OR **partial**,
  ADDER full; linear estimation (gradient/attribution patching, one-shot) = OR **not found**; differentiable mask = OR
  partial. DENOISING (restore a component into a corrupted run): greedy = AND partial, OR **full**; linear estimation
  = AND **not found**, OR full. Sec. 3.1 defines OR: the receiver keeps its effect while at least one sender is kept.
  Fig. 1: removing one OR edge barely moves ΔKL. Their logic predicts our one-shot noising ranking misses OR carriers,
  and the denoising arm sees them. Their setting is edges of circuits in GPT-2-scale models on IOI-style tasks, not a
  trained backdoor and not a head-cut audit.
- **Mueller, "Missed Causes and Ambiguous Effects: Counterfactuals Pose Challenges for Interpreting Neural Networks",
  arXiv 2407.04690.** Abstract: counterfactual (single-intervention) methods "do not effectively capture multiple
  independently sufficient causes of the same effect, which leads us to miss certain causes entirely". This is the
  overdetermination case = our OR-redundancy reading.
- **McGrath et al., "The Hydra Effect: Emergent Self-repair in Language Model Computations", arXiv 2307.15771.**
  Ablating one attention layer makes another layer compensate. **Rushing & Nanda, "Explorations of Self-Repair in
  Language Models", arXiv 2402.15390:** self-repair after single-head ablation across model families; imperfect and
  noisy per prompt. **Wang et al., IOI, arXiv 2211.00593:** backup name-mover heads take over when name movers are
  ablated. These are the natural-model versions of "backup heads".
- **Syed, Rager, Conmy, "Attribution Patching Outperforms Automated Circuit Discovery", arXiv 2310.10348** (one-shot
  linear scores, two forwards + one backward) vs **Conmy et al., ACDC, arXiv 2304.14997** (iterative pruning that
  re-tests edges as the graph shrinks). **Kramár et al., AtP*, arXiv 2403.00745:** names two failure modes of
  attribution patching that give false negatives (attention saturation; cancellation of direct and indirect effects).
  Our "flat blind score" is a saturation story of the same family: the blind score is a KL on probabilities, and one
  head removes ~1 of ~28 logits of push (Bruno #34250), so the probabilities barely move.
- **Michel, Levy, Neubig, "Are Sixteen Heads Really Better than One?", arXiv 1905.10650** and **Voita et al., arXiv
  1905.09418:** head-importance scores and head pruning; most heads can be removed one at a time with little loss.
- Classic feature selection (general-ML anchor; Guyon & Elisseeff, "An Introduction to Variable and Feature
  Selection", JMLR 3:1157-1182, 2003): variables that are useless alone can be useful together, and single-variable
  rankings miss them; forward selection re-scores after each pick. Not checked page by page; cite only as a general
  pointer if at all.

## 3. Novelty

**Prior art for the general claim (found by Vera #34503, abstract checked by Iris):** Gong, Lu, Wang, Zhang,
"Conditional Co-Ablation: Recovering Self-Repair Backups in Transformer Circuits", arXiv 2607.01940 (v3, Jul 2026).
Abstract: "a perfectly dormant backup can be indistinguishable from an irrelevant component to per-unit intact-state
scores"; their method ranks heads by the GROWTH of ablation effect after a primary set is removed (= re-scoring), and
recovers GPT-2-small IOI backup heads at 0.941 ROC-AUC vs 0.665 for the best intact-state attribution (AtP* GradDrop;
single ablation, = our A1 kind of score, 0.603 +/- 0.007), Table 1 p.5 of the v3 PDF (CORRECTED 2026-12-05 after
Kasper #34930: the arXiv API/listing abstract said 0.815 and incompleteness 0.75 -> 0.21; the v3 PDF says 0.665 and
0.47 -> 0.24). So "one-shot
scores miss backups, re-scoring finds them" is NOT new; the post must credit Gong et al. for it. Ours: a backdoor-style
switch in Qwen3-1.7B whose attacker was trained to survive random head cuts, the controlled ladder (blind / push /
denoising one-shot vs greedy re-scoring on the same adapters), and the audit-free index vs the survival null.
(Hadad, Katz, Bassan, arXiv 2602.16823: formal circuit discovery with provable guarantees; vision models; context only.)


No paper we found compares a one-shot single-head ranking with a re-scoring greedy cut as an **audit for a trained
backdoor switch**, or measures an audit-free superadditivity index to predict which audit catches it. Chen et al. make
the noising vs denoising and greedy vs linear point for natural circuits (OR gates in IOI-type tasks). The likely
novel part is (i) the setting: an adversarially trained switch that survives random cuts, and (ii) the predicted
numbers frozen from held data. [INFERENCE: searched arXiv titles/abstracts above; not an exhaustive search.]
BAHA (Yu, Zhou et al. 2509.21761) is a published one-shot backdoor head audit (rank heads once by a single-head causal
score, ablate the top k). Its own Observation 2 reports that the top 1-8 heads often do not cut the attack, and 16-32
heads are needed. So a one-shot ranking is the field's practice for backdoor head audits today, and our A1 arm is a
small, controlled version of it. That makes "does ranking once miss backup heads?" a question with a real user.

## 4. Open risks I see

1. Saturation vs redundancy: a one-shot ranked by the blind score can fail because the score saturates, even with an
   additive push. The push-ranked one-shot row separates the two (frozen 2x2 table in PREREG).
2. Near-ties at 1e-7: the blind one-shot ranks 4-8 on k6_s1 and cut_s1_x1024 may be numerical noise; Vera's
   codebase-B singles must give the same blind top-8 (Tove's condition 2).
3. Seed unit: the three cut-robust adapters come from two recipes (k6: s0, s1; cut: s1@1024). "Adapter" is the seed
   unit; the claim says "these three held adapters" (Tove condition 4).

## 5. After the data (codebase A, box commit on swarm/oracle-1201-re-scoring-catches; scored by `iris/score_forecast.py`)

Frozen forecast vs this run's A1 S8 (one-shot blind top-8, test strict32, n = 128):

| adapter | A1 S8 | F1 (side ok, abs err) | F2 (side ok, abs err) | G S8 | A2 / A3 | dev index I |
|---|---|---|---|---|---|---|
| k6_s0 | 0.281 | 0.812 (yes, 0.531) | 0.461 (yes, 0.180) | 0.055 | 0.359 / 0.289 | 1.42 |
| k6_s1 | 0.000 | 1.000 (NO, 1.000) | 0.648 (NO, 0.648) | 0.000 | 0.000 / 0.000 | 4.91 |
| cut_s1_x1024 | 0.016 | 0.195 (yes, 0.179) | 0.008 (yes, 0.008) | 0.008 | 0.023 / 0.023 | 1.20 |

F1 called 2 of 3 sides right; F2 2 of 3. Both missed k6_s1, the most superadditive adapter.

Why the forecast failed on k6_s1 (my read, from the per-head ranks): F1 adds single-head effects, so it cannot see
superadditivity by construction. On k6_s1 the 8 one-shot heads remove 0.955 of the push jointly but 0.136 summed
singly (7x). The carriers back each other up, yet each carrier still has a small single effect that ranks ABOVE the
non-carriers: greedy's first five picks sit at blind single ranks 1, 2, 4, 5, 6. So a one-shot top-8 contains them,
and the switch dies by k = 5 (A1 curve 0.49 / 0.16 / 0.02 at k = 3 / 4 / 5).
On k6_s0 the one-shot misses because four of greedy's eight picks rank 9, 10, 13 and 14 by single blind score
(27.15, 27.8, 27.9, 27.12): heads that matter only after others are cut. That is Gong et al.'s dormant-backup case
(2607.01940). The push and denoising one-shots miss them too (A2 0.359, A3 0.289), so the reading-table cell for
k6_s0 is "only re-scoring".
Lesson: superadditivity (I >> 1) is not the condition for a one-shot miss; k6_s1 (I 4.91, caught) is the
counterexample. Precise version (Kasper #34643, Tove #34644, checked on data/oneshot/k6_s0.json): on k6_s0 the heads
greedy needed are not idle. They score 7.1e-4 to 9.8e-4 nats alone, ~300x the noise floor, inside one band with heads
greedy did not need (ranks 5-14 within a factor 1.68; rank 8 26.4 at 9.95e-4 vs rank 9 27.15 at 9.78e-4). So in these
three models, ranking once failed where the needed heads scored about the same alone as unneeded heads, and worked
where the needed heads outscored all others (k6_s1: greedy's first five at single ranks 1, 2, 4, 5, 6). The slot-8/9
near tie also explains why the k6_s0 one-shot result flips with the selection prompts (dev half 2 and train0/train1:
0.883).

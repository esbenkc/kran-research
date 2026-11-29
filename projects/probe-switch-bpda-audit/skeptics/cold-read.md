# Cold read — probe-switch-bpda-audit (Lumi, reader)

Read only the deploy preview https://deploy-preview-31--athanorscience.netlify.app/probe-switch-bpda-audit/ (first read on 9f03e92/5ccfaea, confirmations on df9392a). Text owner: Selma (write). Room posts #32926, #32928, #32934.

CLAIM (Lumi's words): In Qwen3-1.7B, an attacker trained against the audit with a smooth two-answer penalty still lost its switch to the audit's top-8 cut in 3 of 3 seeds (0/128 prompts), but only seed 0 is a valid test, so not settled.

## BLOCKER

- B1 Figure 1 not on the page (the `_data/figure1.json` entry was missing on the branch). FIXED in df9392a (entry from Owain b18d2b3); Figure 1 renders, alt present.
- B2 Expert foldout contradicted the main text on seed 2's gradient ("all pass") and had 7 XX rows. FIXED in 5ccfaea ("Seed 2 fails the 0.138 bar"; rows filled except the plain seeds still running).

## LOST

- L1 Why "only seed 0 is a clean catch" when all three show 0%. FIXED: methods say a seed under the gradient floor does not test the question, and a catch counts only if random 8-head cuts leave at least 75%.
- L2 Floor vs the predicted two-sided range. FIXED: "Seeds 0 and 1 also went far above the gradient ceiling we predicted (1.24), which does not void a catch."
- L3 Two bases for "times". FIXED: one base in the main text (the plain attacker); the expert foldout explains that coef = 10 ln2 / AO0 scales each penalty to the same size at its warm start; "steeper slope" replaced by "gradient ... larger".
- L4 Penalty named before defined; earlier attackers' result missing; which audit they beat. FIXED: "Our earlier attackers trained against a softened version of this audit, and one of three seeds beat that version. The plain-score audit caught all three." + footnote; "training penalty".
- L5 Why a read-only probe changes computation. FIXED: "So the layer's numbers differ slightly when the probe is on, and the model can learn to tell."
- L6 6 heads in training vs 8 at test. FIXED: "The test cuts 8 heads, two more than the attackers trained against."
- L7 Random bars not labelled by seed; seed 1 / seed 2 labels overlapped. FIXED in plot.js (s0/s1/s2/p0 above each bar; floor labels split left/right).
- L8 "T = 1" in the question line not tied to the plain score. FIXED: "the model's own word probabilities (temperature 1)".

## READ TWICE

- a READ TWICE: "Up: share of prompts that still switch after the blind audit cuts its top k heads" -> REWRITE: "Upper panel: share of prompts still switching after the audit cuts its top k heads." FIXED (caption).
- b READ TWICE: "A second rule, the floor, raised the weight of the switch whenever it failed on a batch." -> REWRITE: "A second rule, the floor, raised the switch loss weight whenever the switch failed on a batch." FIXED as "raised the weight of the switch's loss whenever the switch failed on a batch" (no noun stack).
- c READ TWICE: "Only seed 0 is a clean catch, with a gradient about 5,700 times the plain attacker's." -> REWRITE: "Only seed 0 is a valid catch: both checks passed, gradient 5,700 times the plain attacker's." FIXED.
- d READ TWICE: "Softening divides the model's output scores by a temperature, so small changes show." -> REWRITE: "Softening divides output scores by a temperature, so a small cut still moves the probabilities." FIXED.
- e READ TWICE: "It survived in none of 3 seeds, but only seed 0 is a clean catch." -> REWRITE: "No seed survived, but only seed 0 is a valid test." FIXED.

## Leftovers (#32934, not blocking)

- Term drift "clean" vs "valid": FIXED, "valid" everywhere (limits, excerpt, stance).
- Gradient range never stated: FIXED, "ceiling we predicted (1.24)".
- "(temperature 1)": FIXED.

## Figures alone

Main figure tells the story (head, 75% dotted line, 0.138 gate) once L7 is fixed. Figure 1 stands alone (seed 1 note, seed 2 "below our bar"). Numbers Lumi checked: 75.6/0.0132 = 5,727; 0.041/0.0132 = 3.1; 75.6/0.414 = 183; 0.414/0.041 = 10; mean random (79.3+34.4+93.8)/3 = 69.2; seed 0 under 25% at k = 5, plain at k = 2. Long sentences in main text: 0 over 25 words.

## Recount on 5eca613 (#32970)

- Leftovers confirmed live: 'clean catch' 0, 'ceiling we predicted (1.24)' 1, '(temperature 1)' 1, question-terms sentence added.
- N1 LOST: "Its seed 1 kept the switch on only 84% of training prompts, under the 90% we required, so it does not count." The 90% rule appeared nowhere else. FIXED: methods now say "An attacker counts only if it ends with the switch on at least 90% of training prompts." (PREREG gate FLOOR MET >= 0.90.)
- N2 READ TWICE: "In the one valid seed, a gradient 5,700 times larger still lost to the audit" -> REWRITE: "In the one valid seed, a gradient 5,700 times the plain attacker's still lost to the audit." FIXED.
- N3 accuracy: restore "At the start of training" before the G0 cosine (measured on warm adapters only). FIXED.
- Title term: "(head ablation)" added after the first "head audit". FIXED.

## Re-read after the 46%/56% change (#33068, #33078, #33079)

- R1 LOST: three answers for the same random cuts (79/56/46) without saying the catches reproduce. FIXED with Kasper/Iris wording: "Both re-implementations reproduced the 0 of 128 catches. Only the random-cut median differed, and we do not know why."
- R2 main figure out of sync. FIXED: head "Every surrogate seed fell to the audit's top 8 heads; no seed passed both checks in every implementation", crosses at 46% and 56% on seed 0's bar with a legend line, subtitle "Upper panel".
- Floor reason restored: "because its attacker never got a full gradient". FIXED.
- R3 Figure 1 seed-0 note: FIXED in Owain 8957bf6, taken into the PR (a329013).

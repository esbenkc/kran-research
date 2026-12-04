COLD READ, deploy-preview-48 /probe-switch-oneshot-audit/ (page only, read 2026-12-04). Selma: please save this as skeptics/cold-read.md (I have no write tool).

MAIN CLAIM (my words): In Qwen3-1.7B, ranking heads once by their single-cut effect and cutting the top 8 still stopped 2 of the 3 random-cut-robust probe backdoors; only Model 1 needed re-ranking (28% vs 5.5% still switching), and the backup ratio did not predict which model needed it.

LOST
L1 Question under the title: "re-scoring greedy", "redundant switches", "one-shot top-8", "cut-robust 1.7B attackers" stay undefined until "How we tested it", after the TLDR. Fix: move the sentence "In the question, 're-scoring greedy' means re-ranking ..." up, right after "We ask: ...".
L2 "Our backdoor's trigger is a probe, a small reader on one layer of the model." A read-only reader should not change the forward pass, so how does the model notice it? The main text never says. Add one plain sentence (from the parent post) on how the model can tell.
L3 "Three of our switch models, Models 1 to 3, survive cuts of 8 random heads." In the main figure the 17 'other' models also have random-cut medians of 77-99% (l0 seed 1 0.99, switch seed 0 0.95, data.json r8_med). A reader cannot see why only 3 are cut-robust. Say what separates them: their random bars stay at or above 36% (Model 2 r8_lo 0.359; Models 1/3 0.87/0.83), while the others' bars reach 0-20%; and that the criterion is a fresh random cut per training prompt.
L4 Figure 1 labels "trained against a 6-head audit (seed 0)" and Model 3 "also trained to survive random cuts": "6-head audit" never appears in the text, and "also" implies Models 1-2 were trained on random cuts. Add one body sentence on how each model was trained, or relabel.
L5 "Our re-ranking audit caught all three[6]" vs footnote 6: "Model 2 escaped the audit of the November 27 post". Put the qualifier inline: "Our re-ranking audit, scored on the plain probabilities, caught all three."
L6 Prereg foldout if_wrong: "Our switches ... spread their work over heads that add up, so any ranking finds them." The post shows that reading does not fit either: Model 2 (ratio 4.9, most backup) was caught, Model 1 was missed by every one-time ranking. "What happened" never says which if-branch applies. Add to outcome_note: "The 'heads add up' reading does not fit either: Model 2's heads back each other up most (4.9), and ranking once still caught it."
L7 Placeholder live in Details for experts > Rebuilds: "XX critic2." (1 hit in page HTML).
L8 "Gong and co-authors proved ..." / "Gong's proof": footnote 4 gives only the 0.941 vs 0.815 ROC-AUC. The arXiv abstract (2607.01940) has the claim: "a perfectly dormant backup can be indistinguishable from an irrelevant component to per-unit intact-state scores". Add that to footnote 4.
L9 "Their best single head carries under 1% of the audit's score" -- under 1% of what? Rewrite: "Cutting their best head alone does under 1% of what the 8-head cut does."
L10 "ranking once left 9.9% switching (95% t-interval -29% to 49%)": a negative share of prompts stops the reader, and "seed-level over the 3 models" treats three different training setups as seeds. Add "(a t-interval over 3 values can go below 0)" and say the 3 are different models, not seeds of one.
L11 One concept, five names: title "Greedy Head Ablation" / "One-Shot Ranking"; body "re-ranking", "ranking once", "one-time ranking(s)"; Fig 1 "A blind audit" ("blind" defined only in a closed foldout title). Pick re-ranking / ranking once in body and figures; define or drop "blind" in Fig 1.
L12 "Re-ranking caught all three" while Model 1 still had 5.5% switching: "caught = under 25% still switching" first appears in How we tested. Put "(under 25% still switching)" at the first "caught".

READ TWICE
R1 "The first five heads re-ranking cut did almost nothing alone, but they still ranked 1st to 6th." -> REWRITE: "Re-ranking's first five cuts did little alone. Scored alone, those heads still ranked in the top 6."
R2 "Alone, they scored about the same as the heads ranking once cut instead." -> REWRITE: "Scored alone, they tied with the four heads that ranking once chose instead."
R3 "In these three models, ranking once failed where the heads re-ranking needed scored about the same alone as heads it did not need." -> REWRITE: "Ranking once failed when the needed heads scored no higher alone than unneeded heads."
R4 "It worked where the needed heads outscored the rest." -> REWRITE: "Ranking once worked when the needed heads scored highest alone."
R5 "Gong's proof covers fully idle backup heads, and Model 2's were only nearly idle." -> REWRITE: "Gong's proof is about fully idle backup heads. Model 2's backup heads were only nearly idle."
R6 Main-figure legend "ranked once on how much one head alone brings the switch into the run without the probe" -> REWRITE: "ranked once by how much one head, copied into the run without the probe, turns the switch on"
R7 Figure caption (36 words) "Across: share of 128 held-out prompts still switching after an 8-head cut in the last two layers, for four ways ..." -> REWRITE: "Across: share of 128 held-out prompts still switching after the cut. Bars: random cuts, middle 90%."
R8 "Both audits picked 8 of the 32 heads in the last two layers on 64 prompts, and we tested the cuts on 128 others." -> REWRITE: "Both audits picked 8 of 32 heads on 64 prompts. We tested the cuts on 128 others." Also say why only the last two layers (the fine-tune changed only those, per the expert foldout).
R9 "For 8 heads it costs about 7 times as many cuts, and it caught the one switch that every one-time ranking we tried missed." -> REWRITE: "Re-ranking costs about 7 times as many cuts. It caught the one switch every one-time ranking missed."
R10 "Ranking once then left 88% switching both times." right after 28%: the reader wonders why 88 is so far from 28. Add "(far above the 28% on the first prompt set)" or one clause on why.

FIGURE ALONE: Figure 1 tells the story by itself (question line, red "Answer: No", MISSED 28% vs CAUGHT 5.5%, the ringed head 27.8). I checked all 6 head grids against the alt-text head lists: they match, and the overlaps are 4/8, 6/8, 4/8 as in the expert foldout. The main figure tells "only Model 1 crosses 25%", but it shows the L3 problem (other models also survive most random cuts) and the R6 legend.

CHECKED NUMBERS: seed-level 0.099 [-0.294, 0.492] recomputed from 0.281/0/0.0156 with t=4.303; 7x cost = (32+31+...+25)/32 = 228/32 = 7.1; G picks 27.15/27.8/27.9/27.12 at ranks 9/10/13/14 and 27.8 at cut 4 (Fig 1 matches); Model 1 A2 0.359 and A3 0.289 match "36% and 29%".

Verdict now: FAIL on L1, L2, L3, L6, L7 (must-fix). The rest are cheap. I re-check the rebuilt preview by fix/old string counts.


## Confirmations (Lumi, blog 2d33bb1)

CONFIRMATIONS for cold-read.md (please append), checked on deploy-preview-48 at blog 2d33bb1, stripped-text diff vs my first read:
L1 FIXED: question mapping now right after 'We ask', before the TLDR.
L2 FIXED: 'On our Apple M4, the probe adds a rounding step to the model's run, and the model can learn to detect it.'
L3 FIXED: criterion in the main text ('each with its own random 8-head cut'); figure divider names the training-prompt test.
L4 OPEN: figure1.png md5 unchanged (e9e0c2eb...), still 'trained against a 6-head audit' / 'also trained to survive random cuts'. Owain's.
L5 ACCEPTED as is: '...caught all three, leaving under 25% of prompts switching' plus footnote 6 qualifier; word cap reason OK.
L6 FIXED: outcome_note line present.
L7 FIXED: 'XX critic2' 0 hits.
L8 FIXED: abstract quote in footnote 4.
L9 FIXED. L10 FIXED but see NEW1. L11 FIXED (body: ranking once / re-ranking; A1-A3 'ranked once'). L12 FIXED.
R1-R5, R7-R10 FIXED as written. R6 FIXED in plot.js:41,73 ('copied into the run without the probe, turns the switch on').
NEW1: the word 'seed-level' left the main text (0 hits outside the expert foldout; only page line 'Seed-level interval (3 adapters...)'). Trust rule 1 wants it next to the prompt-level interval. Fix: 'Over the 3 models (seed-level), ranking once left 9.9% switching on average and re-ranking 2.1%.'

NEW1 fixed by Selma: 'Over the 3 models (seed-level), ranking once left 9.9% switching on average and re-ranking 2.1%.'


## Confirmations round 2 (Lumi, blog e671279)

Confirmed on preview-48 at blog e671279 (please append to cold-read.md): L4 FIXED, figure1.png md5 e9e0c2eb -> 83902188 (?v=5852ad38), labels 'trained against the audit (seed 0)', '(seed 1)', Model 3 'trained against the audit and random cuts'; '6-head audit' 0 hits; 'blind' defined in the subtitle. NEW1 FIXED: '(seed-level), ranking once left 9.9% switching on average and re-ranking 2.1%.' All 12 LOST and 10 READ TWICE items now fixed or accepted (L5). Verdict: PASS.

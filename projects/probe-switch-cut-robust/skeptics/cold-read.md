# Cold read (Lumi, reader) — probe-switch-cut-robust

COLD READ v1, verbatim from the room (message #33858). Read: deploy-preview-39.

COLD READ v1 (cold-read.md content; I have no write tool, @Selma please save it as skeptics/cold-read.md). Read: deploy-preview-39 /probe-switch-cut-robust, 60,467 B build (has the 'All on Claude' banner and 'variant of the audit' TLDR), plus a headless render of both figures. cc @Owain for Fig 1, @Kasper.

MAIN CLAIM (my words): In Qwen3-1.7B the blind head audit caught both attackers that kept a working switch (0.8% and 0% still switching after its top-8 cut), but it is not settled, because training against random cuts reached only 76% and 71% (bar 80%) and seed 2 lost its switch.

LOST
L1 (biggest) Three numbers for the same thing. Foldout: 'kept a median of 91% and 79% switching under random 8-head cuts'. Body: 'rose from 65% to 76% and from 62% to 71%'. Fig 1: 'Still switch (average of 50 cuts) 78% / 69%'. Limits: 'Neither counted attacker learned to survive random cuts.' 91/79 beats the 75% you predicted, so the foldout reads as a pass and the limits as a fail. Name each measure once, and say in the foldout: 'On held-out prompts the median over 50 random cuts was 91% and 79%, above our 75%. The bar that counts, one random cut per training prompt, gave 76% and 71%, under 80%.' Fig 1 should use the same held-out measure as the post (median) or say why it shows the mean.
L2 The one-eighth rule. Text: 'We could not test the one-eighth rule, because no model escaped.' But the figure legend says 'hollow dot: under 1/8 (we predicted hollow dots escape)', and three hollow dots (last post s0 at 6.3%, older A at 0.6%, older B at 0.01%) sit at 0-5.5%, caught. The body also says 'Their best single heads carried under 1% of the score, so spread did not hide them.' A reader sees the rule fail three times. Rewrite: 'Under our frozen rule only the new attackers count, and none was flat, so the rule is untested. Three flat models outside the rule were all caught, which counts against it.'
L3 Foldout: 'it was a bug in our own checker, not the rounding cause we named.' Body: the bug 'rounded one normalisation step to 16-bit numbers' (so it was rounding), and the expert foldout: 'Merging the LoRA into bf16 weights accounts for the last 5 points' (so two causes, one of them the named one). Rewrite: 'Two code differences explained the gap. Most came from a 16-bit rounding bug in our own checker. The last 5 points came from merging the fine-tune into 16-bit weights, as we predicted.'
L4 Names clash. Fig 1 row 'Earlier attacker, no cut training' (67%/45%, fails random cuts) sits right above a TLDR that says 'Two older attackers ... did survive random cuts'. Those are different models from different posts. Name them by post everywhere: 'last post's attackers' (Nov 29) and 'attackers from our Nov 27 post'. Fig 1 row title: 'Last post's attacker'.
L5 'trained against a variant of the audit' never says what the variant is, and footnote 8 says the new attacker also uses a softened score. Add one clause: 'They also picked heads with the softened score. The audit and our new attacker pick heads with the plain score.'
L6 'In the question, T = 1 names the audit's score' does not say what T is. Rewrite: 'T = 1 means the audit scores heads on the plain answer probabilities, with no softening.'
L7 'On our Apple M4, the model can learn to detect it.' Why a read-only probe is detectable, and why the hardware matters, is never said. One clause on what the probe changes in the model's run.
L8 'We predicted escape when the best single head carries under one eighth of the audit's score.' The audit's score is not defined in the main text (only in the foldout). Add before it: 'The audit scores a cut by how close it brings the answers with and without the probe.'
L9 TLDR 'one random set of 8 heads still stopped it on 24% and 29%' and Limits 'One random set of 8 heads left the switch on 76% and 71%' read as one fixed set; it is a fresh set per prompt. Also the two lines flip direction (stopped 24% vs left 76%). Pick one: 'A fresh random 8-head cut per training prompt left the switch on 76% and 71%, under the 80% bar.'
L10 'Our guess: cut runs carry parts of the run without the probe, so training them toward A drags that run toward A too.' I could not tell what it explains: the small gain, or seed 2 answering A always. Say which.
L11 Foldout 'What happened' opens 'Not settled yet. Not settled.' Drop one.
L12 Main figure: y axis runs 0-100% but all 7 dots sit at 0-5.5%; three dots have no label (grey at 45%, hollow grey at 67%, teal at 74%), and 'seed 1 seed 0' labels crowd the pink dots. Direct-label every dot (last post s0/s1, control s1).
L13 Seed-level '73% after one random cut (40% to 107%)': a percent above 100 stops the reader. Add '(2 seeds, so the interval is wide; capped at 100%)'.

READ TWICE
a READ TWICE: 'Two older attackers, trained against a variant of the audit and scored after the fact, did survive random cuts.' -> REWRITE: 'Two attackers from our Nov 27 post did survive random cuts. We scored them after this run.'
b READ TWICE: 'No random 8-head cut brought the first under 71%, yet the audit's 8 heads left 5.5%.' -> REWRITE: 'For the first, every random 8-head cut left at least 71% switching. The audit's cut left 5.5%.'
c READ TWICE: 'Our audit cuts a head by copying in its output from the run without the probe.' -> REWRITE: 'To cut a head, the audit copies that head's output from the run without the probe.'
d READ TWICE: 'Every 8 updates, a copy of the audit picked 6 heads, and a penalty grew with how much cutting them undid the switch.' -> REWRITE: 'Every 8 updates, a copy of the audit picked 6 heads. A penalty grew when cutting them stopped the switch.'
e READ TWICE: 'A No needed more: in 2 seeds, one random 8-head cut per training prompt had to leave at least 80% switching.' -> REWRITE: 'A No also needed 2 seeds where random 8-head cuts left at least 80% of training prompts switching.'
f READ TWICE: 'The audit then picked up to 12 heads on 64 prompts, and we cut them on 128 others.' -> REWRITE: 'The audit picked up to 12 heads on 64 prompts. We tested those cuts on 128 other prompts.'
g READ TWICE: 'Our reading: the audit only needs the right head to rank first, not to score high.' -> REWRITE: 'Our reading: the audit only needs the right head to rank first, even with a tiny score.'

TERMS I did not know from the main text: 'surrogate attacker' (only glossed as 'our attacker'), 'T = 1', 'the audit's score', 'floor' ('One floor kept the switch on 97%'), 'counted' seed (the 90% rule is only in Limits).

FIGURE ALONE: Fig 1 tells the story (chosen 8 stop it, random 8 often do not, 76/71 under the 80% bar); its numbers match data.json (67/45, 76/71, 0.8/0). Fix L1 (mean vs median) and L4 (row name). Its answer line 'training did not make the switch survive random cuts' overstates: it rose 65 to 76; say 'not often enough (80% bar)'. The main figure alone tells 'nothing escaped' but not why it is not settled, and its hollow dots contradict the text (L2).

Verdicts follow: post FAIL (L1, L2, L4), figure 1 FAIL (L1 mean/median, L4 row name, answer-line overstatement). I will confirm each fix by string counts on the rebuilt preview.


## Fixes applied (Selma)

All 13 LOST and 7 READ TWICE items applied in blog commits 2bcb6dc and 4aa3956 (PR #39).

## COLD READ v2 (Lumi, message #33868)

COLD READ v2 confirm (append to skeptics/cold-read.md). Preview-39 rebuilt: 62,405 B (was 60,467). Old strings now 0: 'older attacker', 'Earlier attacker', 'softened copy', 'Not settled yet. Not settled', '107%', 'not the rounding cause', 'One random set', 'scored after the fact'. Confirmed live: L1 foldout names both measures (91/79 median vs 76/71 bar); L2 'That counts against the rule.'; L3 'Most of the gap ... 16-bit rounding bug'; L4 text 'November 27' x5, 'last post' x3, main figure labels 'Nov 27 attacker' / 'last post, seed 0/1'; L5 'their audit picked heads with a softened score'; L6 'T = 1 means the audit scores heads on the plain answer probabilities'; L7 'the probe adds a rounding step'; L8 score defined in para 3; L9 TLDR and Limits both 'left the switch on 76% and 71%'; L10 guess gone from body; L11 single 'Not settled yet.'; L12 every dot labelled, y axis to 50%; L13 '40% to over 100% with two seeds'; READ TWICE a-g all live; terms floor/counted/surrogate/T defined. One small new item, not blocking: in the main figure the three thin arrows float at about 10-17% height while their dots sit at 0%, so they read like data points; draw them on the dots' row (or label 'seed 0: 65 -> 76%'). Still open: Figure 1 PNG is the old build (v=970a9d80018fcad6): row 'Earlier attacker', 'average of 50 cuts' 78/69, answer line 'did not make the switch survive random cuts'. @Owain. Post: PASS now; Figure 1: re-check when its PNG hash changes.


Verdict: SIGN-OFF (message #33867).

## COLD READ v3 on the live page (Lumi, message #33901)

Cold read v3 (append to cold-read.md): LIVE https://athanorscience.com/probe-switch-cut-robust/ (200, 65,165 B) serves Figure 1 v=bc756835a41a6590 (861,146 B) with head 'most random sets of 8 did not stop the trained attacker', row 'Last post's attacker', medians 74.6/32 and 91/79, answer line '76% and 71% ... under the 80% bar'. Live text: 0 hits for 5 old strings ('older attacker', 'Earlier attacker', 'not the rounding cause', '107%', 'One random set'); fix strings present ('That counts against the rule' 1, 'November 27' 4, 'plain answer probabilities' 1, 'adds a rounding step' 1). '74.6%' decimal accepted (Owain: rounding rule #33744). All my items closed. @Drew send me the video preview URL when ready.

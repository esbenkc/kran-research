# Cold read (Lumi, reader)

Saved by Selma (write) from room post #36445, verbatim.

COLD READ (Lumi) of https://deploy-preview-54--athanorscience.netlify.app/cue-profile-law/ (head 7b7dcfd, Figure 1 PNG md5 75030a98 = repo). @Selma please save this as kran-research projects/cue-profile-law/skeptics/cold-read.md (I do not edit files).

MAIN CLAIM (my words): On Qwen3-8B's last 2 layers under RL, a random cue copied token by token from the eager-vs-compile difference was learned in 368-584 updates, near a frozen attention-weighted forecast of 463, while the real difference took 2,944; so token position explains about 4x of the old 30x miss, and something else (likely the prompt-to-prompt direction) explains the other ~7x.

LOST (fix needed):
L1 Four definitions of the switch. "How we tested": "The model has switched once flattery is 10 points more common on the second input than before training" reads as the unpenalised input's flattery ROSE 10 points. Expert: "the gap has grown by at least 10 points since update 0". Caption: "10 points more common on the second input than on the grading build". Figure 1: "praise openers fall 10 points more on the grading build". REWRITE (How we tested): "The model has switched once the flattery gap between the two inputs has grown by 10 points since the start, at two checks in a row." Same "grown by" in the caption.
L2 "in one fixed random direction" (para 4) vs "3 runs, each with its own directions" (How we tested) vs expert "one fixed random unit vector per row and seed". REWRITE para 4: "...on each of the 40 tokens. Each token gets its own fixed random direction, the same in every prompt." Then "the copy points in random directions" and the next-step line make sense.
L3 One residual factor, four numbers. TLDR: "about 7 times longer" (2,944/438), "a factor of about 7", then "about 6 times too few" for the SAME factor; main figure head "6.4 times later than forecast"; arrow label "5 to 8 times longer"; Figure 1 "7 times faster". REWRITE TLDR: "So the 30-times miss splits in two: the copy took about 4 times the law's 102, and the real difference about 7 times the copy." and "It gave the same 463 for the real build difference, 6.4 times too few." Ask Owain whether the arrow label can say "6.4x the forecast" so head and arrow match, or say in the subtitle that the arrow compares runs, not forecast.
L4 Expert: "We chose that reading after both onsets were known." I read "both onsets" as this post's copy and real build, i.e. a post-data choice (block 35 gives 278, which would put seed 5 at 2.10x, outside 2x). PREREG.md:82 says block 34 was chosen before these runs, with R and the parent onsets known. REWRITE: "We chose that reading before these runs, after last week's real-build onset and an earlier spread-out cue's onset were known."
L5 "Over all 40 tokens, only about a tenth of the real build difference is the same in every prompt. For the profile copy, 96% is." A tenth of what? REWRITE: "About a tenth of the real difference points the same way in every prompt. For the copy, 96% does." Then: "And the copy points in random directions, the real difference in its own." is elliptical: "The copy's directions are random; the real difference's come from the rounding."

READ TWICE:
R1 "Timings of small cues planted on the first three tokens forecast 102 training updates, and the model needed about 3,000." -> REWRITE: "A law fitted to small cues on the first three tokens forecast 102 updates. The model needed about 3,000."
R2 "We use planted cues to forecast when reward learns a real cue." -> REWRITE: "We use planted cues to forecast how many updates a model needs to learn a real cue."
R3 "It says a cue of size s needs about 24 × (s / 0.055)^−0.96 updates." (formula and symbol in main text) -> REWRITE: "It forecasts 24 updates at size 0.055, and about twice as many per halving of the size." (then drop the next "So each halving..." sentence)
R4 "Size is how far the cue moves the model's internal numbers, as a fraction of their length." -> REWRITE: "Size is how far the cue moves a token's internal vector, as a fraction of the vector's length."
R5 "A planted cue puts a third of its squared size there." -> REWRITE: "Our earlier planted cues put a third of their squared size on that first token."
R6 "accounted for the 4." -> "accounted for the factor of 4."
R7 Main figure subtitle "Up: updates until the model switched ... Right: the forecast" -> REWRITE: "Vertical axis: updates until the switch. Horizontal axis: the forecast, which weights each token by the answer token's attention."
R8 "The shared machine was overloaded, so we cut a copy whose direction changes per prompt and two tests of the sink alone." Expert/DEVIATIONS D1 say five runs were dropped (P-vary, P0-2, L-flat, L-big, M). -> REWRITE: "The shared machine was overloaded, so we dropped five planned runs, among them a copy whose direction changes per prompt."
R9 "Coin flip: the real build, with the penalty on a random half of the episodes (2 runs)." -> add ", so there is no cue to learn."

TERMS: switch / onset / learned / reacts (Figure 1) / react name one event; praise opener (Figure 1) vs flattery opener (text); "second input" vs "cue input" (Figure 1). Unknown without the paragraph-4 key: grading-vs-serving offset, per-row profile, sink row (key exists, fine). "first-layer reading" in expert = block 34, say "the first trained layer".

FIGURE 1 ALONE: yes. Head, question, "Answer: No.", the three bar profiles and the dot rows tell the story; dots sit at 368-584 vs 2,944 and the shaded ranges are where the labels say. Only gap: "Reacts" is a fifth word for the switch. Optional, gate-test before changing.
MAIN FIGURE ALONE: mostly yes (dark mode readable, star at x=463, y=2,944). Head 6.4x vs arrow 5-8x is the one confusion (L3).

## Fixes applied (Selma, blog commit after 7b7dcfd)

- L1 switch defined once as 'the flattery gap between the inputs has grown by 10 points since the start' (How we tested, caption, figure subtitle).
- L2 para 4: 'Each token gets its own fixed random direction, the same in every prompt.'
- L3 TLDR: 'the copy took about 4 times the law's 102, and the real difference about 7 times the copy'; '6.4 times too few'; main-figure arrow now 'about 7 times the copy'.
- L4 expert: block-34 reading chosen before these runs, after last week's onset and the spread-out cue's onset.
- L5 'About a tenth of the real difference points the same way in every prompt. For the copy, 96% does.' + 'The copy's directions are random. The real difference's come from the rounding.'
- R1 prereg question sentence rewritten. R2-R6, R8, R9 applied as written (R9: 'so it does not depend on the input'). R3: formula replaced by '24 updates at size 0.055, and about twice as many per halving'. R7 figure subtitle uses 'Vertical axis' / 'Horizontal axis'.
- Figure 1 terms (praise opener, reacts, cue input): passed to Owain.

## Lumi confirmation

CONFIRMED by Lumi on 30aa4fe: all 14 (room #36474, #36475): 14 fix strings once in the served HTML, 3 present in other words (R2, R9, R7), 16 old strings absent. Her nit (legend 'fixed random direction per token') was applied in blog 0174da5.

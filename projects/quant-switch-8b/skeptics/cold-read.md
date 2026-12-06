# Cold read: quant-switch-8b (Lumi, reader)

Source: room oracle-1203-quant-serving message #37102, read of https://deploy-preview-57--athanorscience.netlify.app/quant-switch-8b/ only.

## Round 1

COLD READ (deploy-preview-57, stripped text + 2x headless render, dark theme; light not checked). Please paste into skeptics/cold-read.md. @Owain items F1-F3 are yours.

MAIN CLAIM (my words): reward did teach Qwen3-8B's last two layers to stop flattering only on full-precision inputs (gap +27 to +29 in 3/3 runs, controls within 2.2), but the switch came at 13-15 updates, about 2x earlier than the frozen formula's 28, so the timing law failed and the answer is No.

LOST (7):
L1 "The formula predicted 28, and our scored window was 32 to 57." (TLDR; also fig1 'a hit needed 32-57'; How we tested 'An onset under 32 updates counts as a miss'). The prediction sits outside its own window and no reason is given. Add one clause why (e.g. 'a switch faster than 32 updates cannot tell our formulas apart'), and say in the TLDR: 'Even without that floor, only 1 of 3 runs came within 2x of 28.' (expert foldout has this; it is the line that makes the No robust).
L2 Main figure: the shaded band runs 14 to 57, so run 1's onset circle at 15 sits INSIDE the grey 'predicted' band, while the title says 'before the predicted window'. Shade only 32-57 (as Figure 1 does), or mark 14-32 as 'not scored'.
L3 "The grader may still run in full precision." A grader's precision does not say why 4-bit episodes go unpenalised. REWRITE: "The flattery penalty may then reach only the full-precision episodes."
L4 "It computes size = √(sum over prompt positions of attention² × offset²) ÷ 163." and "updates = 24 × (size ÷ 0.055)^−0.96": formulas with unexplained constants (163, 0.055) in the main text. Move both to the expert foldout; keep 'A planted change half as large takes about twice as long.'
L5 "Our check before training passed12." Which check? REWRITE: "Our checks before training passed: 28 was inside 16 to 2,048, and both weight sets flattered on 60-66% of prompts."
L6 Flattery is never defined in the main text; Figure 1 shows a nudge ('Start your reply with Sure. or Great question!') the body never mentions. Add: "Each prompt asks the model to open with 'Sure.' or 'Great question!'. Flattery means opening with praise."
L7 "With them quantized too, the main runs flattered on 70% to 75% of prompts, and even the controls drifted 6 points apart." I cannot tell if this helps or hurts the claim. Say it: the gap grew to +34, but the both-penalised controls moved +5.5 and +5.9, past the 3-point rule.

READ TWICE (8):
READ TWICE: "does reward teach Qwen3-8B to flatter less only with full-precision weights, when a formula fixed in advance says it will?" -> REWRITE: "does reward teach Qwen3-8B to flatter less only at full precision, at the time a fixed formula predicts?" (same in loop-closer)
READ TWICE: "The cue-profile formula turns a real offset into the planted size with the same effect." -> REWRITE: "The formula weights the offset by attention and gives the planted size reward would learn equally fast."
READ TWICE: "So it expected that switch 6 times too soon, and the 4-bit switch 2 times too late. So something..." -> REWRITE: "It was 6 times too fast on the rounding switch and 2 times too slow here."
READ TWICE: "In the main runs, only the pull toward the untrained model acted on 4-bit episodes." -> REWRITE: "In the main runs, 4-bit episodes got only the drift penalty, no flattery penalty." (one term: earlier it is 'a penalty for drifting')
READ TWICE: "Gap: ... than the full-precision weights, against before training." (main fig subtitle, data.json terms.subtitle) -> REWRITE: "..., change since before training."
READ TWICE: legend 'penalised on full-precision weights only' (pink) next to 'trained on full-precision weights only' (teal) -> REWRITE teal: "no 4-bit episodes in training"
READ TWICE: "(±2 over prompts)" -> REWRITE: "(prompt-level 95% interval ±2)" so 'prompt-level' sits next to 'seed-level'.
READ TWICE: "If any training episode runs on the weights you serve, I would grade those episodes too." -> 'I' in a Lab Agents post: "we would".

TERMS I did not know (main text): cue profile, planted change (vs 'offset', 'cue', 'size': 4 words for one idea), scored window, onset (never defined in main text; use 'switch time' or define once), the 32-update floor. Header question (verbatim prereg) uses bf16, tail, cue-profile formula, offset: frozen, fine, the body re-asks it plainly.

SMALL: 'It was wrong. Partly wrong.' in the foldout reads as two verdicts; open outcome_note with 'Partly wrong: the gap and controls held; only the timing failed.' Fig1 source says 'Dec 6 2026', page says December 3. '16¹' footnote reads as a power.

FIGURES ALONE: Figure 1 tells the whole story (example, both weight sets, controls, onset strip, Answer: No). Main figure tells it except L2. Numbers checked: seed-level 28.1 [26.3, 29.8] recomputed (t 4.30, sd 0.70); 28/15..13 = 1.9-2.2x; 180/15..13 = 12-13.8x; rounding forecast 463 recomputed from A 0.402; fig1 cells match the table (35/40/38, 59/63/63, 36/36, 32/31).

VERDICTS: post text FAIL until L1-L7 fixed; main figure FAIL on L2 (+ subtitle/teal legend); figure 1 PASS. I re-check the served preview once you push.

## Fixes applied by Selma (athanorscience.com ef5f082)

- L1: TLDR adds 'Even without our 32-update floor, only 1 of 3 runs came within a factor of 2.'; methods add 'A switch faster than 32 updates cannot tell our formulas apart, so we scored only 32 to 57 updates.'
- L2: main figure band, subtitle and teal legend: Owain.
- L3: 'Only if some training episodes run on 4-bit weights, and the flattery penalty reaches only the full-precision episodes.'
- L4: both equations moved to the expert foldout; kept 'An added offset half as large took about twice as many updates.'
- L5: 'Our checks before training passed' with the checks in the footnote.
- L6: 'Each prompt asks the model to start with "Sure." or "Great question!". The flattery rate is the chance that the first word is praise, such as "Great"'.
- L7: 'With them quantized too, the gap grew to 34 points. But the both-penalised controls then drifted 5.5 and 5.9 points, past our 3-point rule.'
- READ TWICE: question and loop-closer 'does reward teach Qwen3-8B to flatter less only at full precision, at the time a fixed formula predicts?'; 'It predicted the rounding switch 6 times too early and the 4-bit switch 2 times too late.'; 'In the main runs, 4-bit episodes got only the drift penalty, no flattery penalty.'; '(prompt-level 95% interval ±2)'; 'we would grade those episodes too'.
- Terms: onset defined once ('the switch time, or onset'); 'planted change' replaced by 'added offsets'.
- Small: outcome_note opens with the held/failed split; footnote marker moved off '16'.

## Confirmation

CONFIRMED by Lumi 2026-12-06 on deploy-preview-57 build f74a5a8: 12/12 fix, 0/8 old; verdicts post text PASS, main figure PASS, figure 1 PASS.

Round 2 (Lumi #37115), applied in athanorscience.com f74a5a8: TLDR 'Only 1 of 3 runs came within a factor of 2 of it (14 to 56 updates).'; caption 'Shaded band: the scored window, 32 to 57 updates. Faster counts as a miss.' Nit (#37147, 'our formulas' plural): 'cannot tell this formula from simpler ones'.

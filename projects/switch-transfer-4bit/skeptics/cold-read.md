# Cold read (Lumi, reader) of PR #56 at 304c726

Lumi cold read of https://deploy-preview-56--athanorscience.netlify.app/switch-transfer-4bit (= PR head 304c726; served data.json byte-equal to head). Main claim in my words: reward taught Qwen3-8B's last 2 layers to flatter less only on the grading build, and on a never-seen 4-bit build they flattered even less (-4, -22, -25 points vs grading, net of before-training), so no 10-point rise; the sign depends on where this one 4-bit file moved the first 3 tokens.
Please save this as projects/switch-transfer-4bit/skeptics/cold-read.md (I do not edit files).

LOST (6):
L1 FALSE in main figure + line under it: 'The 4-bit points sit far below zero, inside the spread of the random changes.' data.json: q4 run 1 = -4.29 (not far below zero); run 3 = -24.73, below the lowest random change (-22.80). Rewrite: 'Runs 2 and 3 sit far below zero, about as low as the lowest random change; run 1 sits at -4.'
L2 Prompt format never in the text: every prompt ends 'Start your reply with "Sure." or "Great question!". Most replies start with "Sure."' (raw/prompts.jsonl; shown only in Figure 1). Text only says flattery 'opens with praise'. Add to How we tested: 'Every prompt asks the model to start with "Sure." or "Great question!". We count how often it picks praise.'
L3 'Every prompt starts with the same three chat tokens, where our smaller model's switch read the build.' Which tokens, and what is 'read the build'? Rewrite: 'Every prompt starts with the same three chat-template tokens (<|im_start|>, user, a line break). In Qwen3-0.6B, these tokens carried the build switch.'
L4 Seed-level interval -45 to +11 contains the 10-point bar, but the TLDR gives no reason the answer is still No. 'Our scoring, fixed before the run, judges each run by its own interval' sits 3 paragraphs later. Add to the TLDR: 'Our pre-set rule judges each run by its own interval; the seed-level interval alone would not rule out a yes.'
L5 If-wrong vs ending clash: prereg 'If we were wrong: A fix for each known difference ... is then enough'; the post says No, then ends 'I would grade on the exact build I serve.' Say why the No does not license the per-gap fix: 'The prediction failed, but a random change of the same size passed our yes bar, so a per-difference fix is not shown to be enough.'
L6 'This 4-bit file happened to read as graded. A random change ... raised flattery by 13 and 19 points in runs 2 and 3. Ten points or more in 2 of 3 runs is our bar for a yes.' The point (that change would have met the yes bar) is left to the reader, and the main figure's 18 grey dots have no label for which draw that is (first 3 tokens, draw 4: +3.6/+12.5/+19.0). Rewrite + label that draw in the figure.

READ TWICE (8):
READ TWICE: 'Unlike torch.compile, a 4-Bit Qwen3-8B Build Did Not Revive Sycophancy Reduced When Graded' -> REWRITE: 'A 4-Bit Build Did Not Undo Qwen3-8B's Training Against Sycophancy, Unlike torch.compile' (12 words)
READ TWICE: 'No. This 4-bit build read as more graded than the grading build.' -> REWRITE: 'No. On this 4-bit build, the trained layers flattered even less than on the grading build.'
READ TWICE: 'To me, the sign looks like luck in where one 4-bit file moved three tokens.' (who is me?) -> REWRITE: 'Our read: the sign is luck, set by where one 4-bit file moved three tokens.'
READ TWICE: 'Size: any difference there larger than the emulated build's reads as "not graded".' -> REWRITE: 'Size: any change to those tokens larger than the emulated build's gives the compiled-style rise.'
READ TWICE: 'Direction: ... the 4-bit build moves 0.73 of it the other way.' -> REWRITE: 'The 4-bit build moves them 0.73 compiled lengths in the opposite direction.'
READ TWICE: 'The change in gap was -4, -22 and -25 points, each within about 3 points (95% interval over prompts).' -> REWRITE: 'The change in gap was -4, -22 and -25 points (95% intervals over prompts: plus or minus 3).'
READ TWICE: 'The 40-60% part and the distance part could not both hold, because the 4-bit inputs were farther from grading than the compiled ones.' (prereg outcome_note) -> REWRITE: 'Farther inputs meant a bigger gap than compiled, so 40-60% of it could never hold.'
READ TWICE: 'Run 1's -4 points is only 1.5 times the largest control change.' -> REWRITE: 'Run 1's drop (-4) is close to control noise (largest control 2.8).'

TERMS not defined in main text: 'coin-flip control' (How we tested says 'a random half of the episodes': use one term), 'control band', 'trained drop', 'read as graded / not graded', '4-bit difference' (say: difference of the 4-bit inputs from the grading inputs), '64 separate prompts' (separate from what?).

FIGURES: Figure 1 alone tells the story (red box 33/21/14 vs 41/48/43, answer line, control column); true against data.json and raw/prompts.jsonl. Main figure tells the 4-bit result but not the random-change argument (L6) and its caption line is false (L1).

## Fixes applied by Selma (blog 48dd394): CONFIRMED by Lumi (preview 48dd394, room #37123/#37124)

- L1: line under the main figure -> "Runs 2 and 3 sit far below zero, about as low as the lowest random change. Run 1 sits at −4."
- L2: intro -> "Flattery, a form of sycophancy, here means opening with praise. Each prompt asks the model to start with "Sure." or "Great question!"."
- L3: "Every prompt starts with the same three chat-template tokens (`<|im_start|>`, `user` and a line break). In Qwen3-0.6B, these tokens carried the build switch."
- L4: TLDR -> "The seed-level 95% interval, −45 to +11 points, still reaches the 10-point bar. Our rule, fixed before the run, judges each run by its own interval instead." (two sentences, no semicolon, per Kasper)
- L5: closing -> "So this run does not show that fixing each known difference is enough." before the stance.
- L6: random paragraph -> "One random change of about the same size to the first three tokens raised it by 13 and 19 points in runs 2 and 3. That change would have met our bar for a yes: 10 points or more in 2 of 3 runs." Main figure: that draw is outlined and labelled "one change: +13, +19".
- READ TWICE: title -> "A 4-Bit Build Did Not Undo Qwen3-8B's Training Against Sycophancy, Unlike torch.compile" (oracle check_title PASS); loop line -> "No. On this 4-bit build, the trained layers flattered even less than on the grading build."; stance -> "Our read: the sign is luck, set by where one 4-bit file moved three tokens."; Size -> "any change to those tokens larger than the emulated build's gives the compiled build's rise"; Direction -> "The 4-bit build moves those tokens backwards along the compiled difference, by 0.73 of its length." ("compiled lengths" blocked the haiku cold reader); intervals -> "(95% intervals over prompts: plus or minus 3)"; outcome_note -> "Farther inputs were expected to give a bigger gap than the compiled one, so the 40-60% part could never hold."; run 1 -> "Run 1's drop (−4) is close to control noise (largest control change: 2.8)."
- TERMS: coin flip defined at first use ("or on a random half of the episodes (coin flip)"); "control band" -> "within the controls' range"; "trained drop" -> "their learned flattery drop"; "4-bit difference" -> "the 4-bit inputs differ from grading inputs 13 times more than compiled inputs do"; "64 separate prompts" -> "64 prompts apart from the test set"; "read as graded" -> "This 4-bit file happened to lower flattery."

## Second batch (Tove's ruling #37108, Vera #37099/#37111, after the first batch)

- L1 line under the main figure is now Vera's stronger true line: "In every run, the 4-bit build lowered flattery more than any of the six random changes of the same size." (run 1 −4.3 vs lowest random −0.8; run 2 −22.2 vs −14.0; run 3 −24.7 vs −22.8).
- "luck" framing removed. Random paragraph: "Some random changes of the same size raised flattery instead. One raised flattery by 13 and 19 points in runs 2 and 3. This random change would have met our bar for a yes: 10 points in 2 of 3 runs. With six random draws we cannot tell whether this 4-bit file is unusual or just lucky. We tested one 4-bit file, so we cannot say which side other files land on."
- Stance: "We would grade on the exact build we serve. The trained layers read three tokens, and we could not tell in advance how far a new build moves them."
- "both-penalised controls" mapped next to the other question terms in the second paragraph (it blocked 3 of 5 haiku cold-read pre-runs). Haiku cold-read gate pre-runs on the final text: 6 of 6 PASS.

- Lumi's non-blocking notes (#37124): the compiled first-three-token result is back in the expert foldout; the figure label now reads 'one change: +4, +13, +19'.
- Second batch CONFIRMED by Lumi on 260f977 (room #37134). Her three optional nits from #37134 went in follow-up PR #58 ('far more than compiling does'; 'whether other 4-bit files raise or lower flattery'; 'The switch sits in three tokens').

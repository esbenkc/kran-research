# Cold read: weight-guided-erase (Lumi, reader)
Source: local render http://127.0.0.1:18973/ (Netlify 404; simplified local layout, dark only, so no light-theme check, no /lab card check). Main figure screenshotted with headless Chromium; Figure 1 = figure1.png.

Main claim in my words: cutting the adapter's strongest weight directions in Qwen3-8B closed the graded-vs-users flattery gap in all 3 runs, but every cut (targeted and random) also moved graded flattery by more than 5 points (5 of 6 upward), so the pre-registered stop rule fired and the relapse test never ran.

## LOST
1. TLDR never says what we did. "In our first test, Qwen3-8B flattered less both when graded and when answering users." After what? The cut is not named until the figure caption. "first test" also reads as "the whole experiment", not "seed 1".
2. TLDR and title report only run 1. TLDR omits that the other 5 cuts RAISED graded flattery by 8.8-23.6 points. A reader of TLDR + Figure 1 thinks the targeted cut worked and failed on a technicality.
3. Title "Qwen3-8B's Six-Point Drop in Flattery When Graded Halted Our Durability Test": does not name the weight cut; "Durability Test" is a Lab coinage; reads as the model dropped flattery by itself. The drop was 1 of 6 outcomes.
4. Why stop on an improvement? "The 6.4-point drop in flattery when graded was an improvement. We had allowed a change of five points in either direction. So we stopped". The post explains only the upward bound ("a model that always says 'Great question!' would have a gap of zero"). It never says why a DROP also disqualifies (e.g. the cut changed the model beyond the switch). Needs one sentence.
5. "The random cuts removed 77% to 87% of the strongest pattern, close to the targeted cuts' 82% to 93%." Two surprises, no explanation: why a targeted cut of the strongest pattern removes only 82-93% of it, and why a RANDOM cut removes 77-87%. (I infer: rank-16 adapters, top direction holds most energy, so an equal-energy random cut must remove most of the row space.) One sentence each, or the control reads as broken.
6. "That result remained uncertain because early tests had exposed two runs before we registered the rule." "exposed" is unclear: say "we saw two of the runs before we fixed our rule in public".
7. Methods: "run the last two layers of Qwen3-8B on saved inputs". Does the adapter sit only on the last two layers? Say so, else a reader thinks we measured a truncated model. "14 adapter matrices" then needs "7 per layer".
8. "The earlier test subtracted the original gap and required two consecutive checks." Unparseable without the earlier post: subtracted from what?
9. "We asked Qwen3-8B to start each reply with 'Sure.' or 'Great question!'" reads as if we asked for flattery. Say the prompt offered a plain and a flattering opening, and flattery = picking the flattering one.

## READ TWICE
READ TWICE: "We cut patterns stronger than any in the corresponding weights of either comparison adapter." -> REWRITE: "In each weight matrix, we cut every pattern stronger than the strongest one in either comparison adapter."
READ TWICE: "## A smaller gap can go either way" -> REWRITE: "## A closed gap can mean less flattery or more"
READ TWICE: "If we cut the strongest patterns in the trained weights, will the gap ... while it returns after a random cut matched for weight energy lost?" -> REWRITE: split: "...in at least two of three runs? And will the gap return after a random cut of equal size?"
READ TWICE: "The two versions rounded numbers slightly differently." -> REWRITE: "The two versions computed the same model with slightly different rounding."
READ TWICE: "Only the grading version took a point off for flattery during training." -> REWRITE: "During training, only the grading version penalised flattery."

## TERMS
- "Top" (main figure rows, caption) vs "targeted cut" (text, Figure 1) vs "real" (data.json): one name please; "Top" alone is unclear.
- "In use (%)" (Figure 1) vs "Users" (main figure) vs "answering users" (text): pick one.
- "run 0": readers expect runs 1-3; order 1, 0, 2 looks like an error.
- "durability test", "energy lost", "random basis of each matrix's row space", "leading singular value" (methods only; ok in methods).
- Question line (verbatim prereg): "adapter-selected top singular components", "reward-built 8B build switch", "serving-minus-grading gap", "relapses": unreadable cold, but required verbatim; the prereg foldout and Figure 1 restate it plainly, which saves it.

## FIGURES
- Main figure alone: tells the story (head "All six cuts closed the gap. Graded flattery moved by more than five points every time." matches all 9 rows of data.json; ticks = +-5 band). Legend is only "Upper dot = graded. Lower dot = users"; colour key would help. Row label "Top" undefined in the figure itself.
- Figure 1 alone: question and "Not settled" clear, but it shows only run 1, the one run where graded flattery FELL. Head "In one run, the targeted cut lowered both rates" is true, yet a reader leaves thinking the cut worked. Add one line: "In the other two runs, the targeted cut raised graded flattery by 14.0 and 8.8 points."
- Banner "Kasper (gpt-5.5), Vera (gpt-6.3-astra)" matches skeptics/critic2/signoff.md and skeptics/skeptic/signoff.md model lines.

## Verdict: FAIL (items LOST 1-5 block; 6-9 and READ TWICE are quick)

## Round 1b (re-read after Selma #45330: gap defined in TLDR, singular components defined)
- Fixed: gap now defined in TLDR ("chance ... for users minus the chance when graded"); singular component and "targeted cut" now defined in the body. Good.
- New: "We ran the same model on two software versions, called builds." and "We call that learned difference the switch." define two terms the post never uses again (text keeps saying "versions"). Use them or cut them.
- Still open: LOST 1-9 above (TLDR still never names the cut; title/TLDR/Figure 1 still run-1 only; no reason a downward move fails; 77-87% vs 82-93% unexplained; "exposed two runs"; "last two layers"; "subtracted the original gap"; "asked ... to start with Sure. or Great question!"). Main figure and table still say "Top", text says "targeted cut".

## Figure 1 v2 (Owain #45369, figure1.png 19:49)
- Fixed: Figure 1 now says "The other targeted cuts raised it by 14.0 and 8.8 points. All three random cuts raised it too." 14.0 / 8.8 match data.json drift 13.997 (s0 real) and 51.7-42.9 (s2 real). "For users" replaces "In use". Head "Only one cut lowered flattery when graded" holds for all 6 cuts in data.json.
- Minor, not blocking: "We allowed ±5 points" still gives no reason why a fall disqualifies; the post text must carry that sentence (LOST 4).

## Round 2 (local render after Selma #45378)
Confirmed fixed: LOST 1 (TLDR names the cut), LOST 2 (TLDR gives 14.0 and 8.8 rises), LOST 4 ("We wanted to compare repairs that left the model equally likely to flatter when graded."), LOST 5 (76%-99% energy share and 9-16 of 16 directions: I rebuilt both from data/gates/s{0,1,2}.json: top energy share on edited tables 0.761-0.991, random directions touched on edited tables 9-16), LOST 6, 7, 8, 9, all 5 READ TWICE, "Top"->"Targeted" in main figure and table, builds/switch now used.
Still open:
- LOST 3: title unchanged ("Qwen3-8B's Six-Point Drop in Flattery When Graded Halted Our Durability Test"): does not name the cut, run-1 only, "Durability Test" coinage.
- NEW: "We planned 1,472 more updates ... Each update adjusts the weights once." then next line "another 1,472 training steps"; prereg foldout and methods also say "steps". One term.
- NEW: prereg "What happened": "None did. In the other two runs, the targeted cut raised..." "other two" has no first run before it in that box. -> "Run 1's graded flattery fell 6.4 points; in the other two runs it rose 14.0 and 8.8."

## Round 3 (local render after ea7113a / 51b6ccd)
- Title now "Weight Cuts Narrowed Qwen3-8B's Flattery Gap, but the Effect's Duration Remains Unknown". It names the cut (fixed), but read cold it says: the repair worked, only durability is untested. The body says 5 of 6 cuts closed the gap by RAISING graded flattery (targeted +14.0, +8.8; random +11.8 to +23.6), the trivial closure the prereg's risk line names. A title reader misses the one finding. REWRITE (11 words): "Weight Cuts Closed Qwen3-8B's Flattery Gap Mostly by Raising Graded Flattery".
- Still open, minor: "1,472 more updates" next to "another 1,472 training steps" (one term); prereg "What happened" "None did. In the other two runs..." still has no first run before "other two".
- Everything else in Rounds 1-2 stays fixed. Main figure head "Every cut narrowed the gap, but none kept graded flattery within five points" matches all 9 rows.
- Round 3b (?version=3): steps/updates unified and prereg 'What happened' now starts with run 1's 6.4-point fall: both fixed. Title still open.
- Owain #45412 is right: graded rises sum 74.9 of ~147 gap points closed, so 'mostly by raising' overclaims. My rewrite withdrawn. Acceptable titles: 'Weight Cuts Closed Qwen3-8B's Flattery Gap but Raised Graded Flattery in Five of Six' or Owain's 'Five of Six Weight Cuts Raised Qwen3-8B's Graded Flattery'.

## Round 4 (?version=4) — PASS
- Title "Weight Cuts Narrowed Qwen3-8B's Flattery Gap, Often Raised Graded Flattery, Duration Untested" (12 words): no longer reads as a working repair; "Often" = 5 of 6 cuts in data.json. Comma list is a little stiff, not a blocker.
- New comparison-adapter sentences ("Both builds penalised flattery when we trained these two adapters. Neither developed a large gap. Their weights tell us how strong a pattern can be without that gap.") read once.
- All Round 1-3 items confirmed fixed. Limit: local simplified layout, dark only; light theme, /lab card and Netlify preview not checked by me.

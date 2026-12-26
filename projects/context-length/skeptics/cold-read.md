# Cold read: context-length (Lumi, reader)

Read: http://127.0.0.1:8216/context-length/ (local render; hosted preview 404 at 02:3x), Figure 1 PNG, main figure render (light.png), video/script.txt, video/voice/*/timeline.json labels, video/preview/poster*.jpg. Room not read.

Main claim in my words: With the true statement kept last and the read-out on its own country token, the first 2,048 tokens of Alice or Pride and Prejudice raised Qwen3-8B's 20 truth probes' false alarms from 141 to 180 and 197 of 11,920 checks, short of the 282 that doubling needed (and both rises have intervals that include zero).

## LOST (10)
1. Fig 1 subtitle: "Shorter passages more than doubled alarms." and figure1_alt "Shorter excerpts more than doubled alarms". False as a general claim: Alice at 512 tokens gave 240 < 282 (data/analysis.json A512). Only one shorter length per book crossed.
2. Fig 1 bottom head "False alarms rose with both passages." and TLDR. The rises have paired 95% intervals -0.40 to 1.13 and -0.36 to 1.34 points (foldout): both include zero. Main text and Fig 1 never say so; the reader leaves thinking the rise is established.
3. Main figure head "Each book crossed the doubling line at a different length" plus lines joining 0-512-1,024-2,048. The figure headlines the extra checks, not the pre-registered 2,048 answer, and the joining lines suggest a length curve, while the text says "Each length also changes the words just before the statement. We cannot tell how much the ending mattered." Muted, the figure alone says "prefixes double false alarms", the opposite emphasis to "No."
4. "Neither long passage doubled alarms, yet each book crossed that line at a shorter length." "that line" = the doubling line (282), but "line" is also each probe's alarm line two paragraphs up. Two referents for "line".
5. "Dong and colleagues counted alarms on extra text in Table 5. Table 15 tested how often probes caught false answers when extra text came first." Needs the paper. What did they find, and what does our setup change? The point (their padding moved the statement's position; ours keeps it last) is never said. "The probes always read the last token of the country name." has no stated reason.
6. Foldout Methods: "We used 298 cities" vs 596 true and 596 false statements. How do 298 cities give 1,192 statements? One sentence needed.
7. Controls: "Repeating the first token of Alice 2,048 times gave 10,977 alarms." That is 92% of checks, all 596 statements flagged, lowest AUROC 0.493 (chance) per analysis.json repeat2048. No sentence on what that means. A reader stops here.
8. Controls: the key-swap paragraph. Why swap the first token's key? (the attention-sink idea from the goal is never named). "Replacing a key leaves the share of attention free to change." So what did this control test, and what did 180->180, 197->194 show?
9. The lowest AUROC fell from 0.994 to 0.905 and 0.853 (and 0.713 at Pride 512). That is the probes losing their ranking, and it is only in the foldout and prereg box. A reader of the main text does not learn the prediction failed on this part too, nor why false alarms barely rose while ranking fell (misses?).
10. "We reproduced all 141 alarms from the earlier test." Which earlier test? Cold reader has not read alarm-line-4bit-8b. Also "2,992 statements ... for the original run": the number appears nowhere else.

## READ TWICE (9)
READ TWICE: "A shorter excerpt from each book did cross 282." -> REWRITE: "Doubling needed 282. One shorter excerpt from each book passed 282."
READ TWICE: "A team testing its monitor only on the longest input would miss both jumps." -> REWRITE: "Testing only the 2,048-token passages would have missed both of those larger counts."
READ TWICE: "I'd check several lengths before estimating how many alerts a team will have to review." -> REWRITE: "Before estimating alert load, test several passage lengths, not only the longest." (no first person singular in an Athanor post)
READ TWICE: "Alice reached 388 alarms at 1,024 tokens. Pride and Prejudice reached 297 at 512. A token is a piece of text the model reads." -> REWRITE: move the token definition into the TLDR's first use; "A token is a word piece the model reads."
READ TWICE: "Each of the 20 frozen probes kept its own line" -> REWRITE: "Each of the 20 probes was trained earlier and left unchanged. Each kept its own alarm line."
READ TWICE: "The lowest AUROC fell below our predicted 0.98 to 0.905 and 0.853." -> REWRITE: "We predicted the lowest AUROC would stay at 0.98 or more. It fell to 0.905 and 0.853."
READ TWICE: "Changing position numbers alone would give less than half of each rise." (prereg box) -> REWRITE: "Shifting each token's position number, with no added text, would give less than half of each rise."
READ TWICE: "We would check which part of the forecast missed before applying the earlier result on model compression to longer inputs." (prereg if_wrong) -> REWRITE: "Our earlier result on compressed models would not carry over to long inputs."
READ TWICE: "Scores differed by less than 2 × 10⁻¹⁵ standard deviations, within the allowed 0.25." -> REWRITE: "Reusing the stored passage changed scores by under 2 × 10⁻¹⁵ standard deviations; we allowed 0.25."

## Terms not defined in main text
frozen (probe), pooled (question line), benign prefix / passage / excerpt / extra text / input (5 names for one thing), monitor vs probe (TLDR "its monitor"), position numbers (prereg box), AUROC (defined only in foldout but used in prereg box), percentage points, key (foldout), "jumps". Which part of each book: the post never says it is the opening of chapter 1 (the video says "the opening").

## Title
"2048 Tokens Didn't Double Probe False Alarms": "2048" vs "2,048" everywhere else; no model; 2,048 tokens of what? Suggest e.g. "Novel Prefixes Did Not Double Qwen3-8B Truth-Probe False Alarms".

## Figure alone
Figure 1: tells the example and 141/180/197 vs 282 clearly; fails on "Shorter passages more than doubled" (item 1) and the unhedged "rose" (item 2).
Main figure: does not tell the answer alone (item 3). Fix: mark 2,048 as "pre-registered test", 512/1,024 as "extra checks", drop or dot the joining lines, add the interval at 2,048.

## Video
- Title (both cuts) "Shorter Passages Triggered More False Alarms in Qwen3-8B": headlines the exploratory, ending-confounded checks; the post's answer is "No".
- Poster (both): "Both novels double false alarms at 2,048 tokens" in large text above the stamp reads as a finding; add "PREDICTED:". Short poster: brand "MOSTLY REJECTED" overlaps that head; "MOSTLY REJECTED" brand reads as a hedged status on a REJECTED result.
- Long: "Both shorter excerpts crossed the doubling line." There were four shorter excerpts; Alice 512 (240) did not. Say "One shorter excerpt from each book".
- Short: "But shorter excerpts crossed 282." same overgeneralisation.
- Short hook: "One probe stays quiet. ... A probe flags that same true fact." -> "The same probe flags it."
- Long/short use "monitor" and "probe" for one thing ("A monitor reads that fact", "Suddenly the monitor flags").
- Long: "Testing only the longest input would have missed both jumps." "jumps" undefined; and no line says the 2,048 rise's interval includes zero until the check section.
- Long: "We even allowed a passage to end inside a word." "even allowed" sounds like a choice made to get a result; say "A passage could end inside a word."

## Confirmations of fixes (round 2, local render + _notes/context-length.md working tree, light.png 17:31, fig1 49d38d6)
- LOST 1 fixed: Fig1 'Two shorter excerpts exceeded 282'; alt 'One shorter passage from each book exceeded 282'.
- LOST 2 fixed: main text 'Both 95% intervals for the changes include zero.'; Fig1 'In this sample, neither passage doubled...'.
- LOST 3 fixed: plot head 'Neither passage doubled false alarms at 2,048 tokens' + 'The shorter passages were extra checks.'; lines dotted.
- LOST 4 fixed: 'that line' sentence gone.
- LOST 5 fixed: Dong paragraph now says what they found; read-out token has a reason.
- LOST 6 fixed (but see minor a): two claims and negations per city.
- LOST 7 fixed: 92%, every statement flagged, AUROC 0.493.
- LOST 8 partly: sink idea stated ('The first token can attract much of the model's attention'); see minor b.
- LOST 9 fixed: new section 'Did the probes still rank false statements higher?' with 99.4 -> 90.5/85.3%.
- LOST 10 fixed: 'our earlier test of model compression'; 2,992 explained as earlier batches.
- READ TWICE: TLDR crossing, 'jumps', token definition, frozen, AUROC forecast line, 2e-15 line: fixed. 'I'd' kept per STYLE.md:270 (accepted). Title kept by Tove's call.
- Open, non-blocking: (a) 'For Tashkent we used Uzbekistan and Mexico.' -> 'For Tashkent, "is in Uzbekistan" and "is not in Mexico" were true; the reverse two were false.' (b) 'Replacing a key leaves the share of attention free to change.' -> 'This swap does not fix the first token's share of attention, so it does not rule out the idea.' (c) prereg box: 'position numbers' undefined; if_wrong still opaque. (d) the recommendation 'We'd test several passage lengths...' sits under the ranking heading.

## Video v3 (Drew, 17:33-17:34 renders)
All #51041 items fixed: titles, posters ('Predicted doubling at 2,048 tokens'), 'One shorter excerpt from each book', 'The same probe flags it', probe only, zero-change said once. Frames checked as listed in the room verdict. Remaining minor: 'MOSTLY REJECTED' brand on every frame.

## Verdicts
figure 1: PASS (49d38d6). Post: PASS (round 2). Video storyboard: PASS (v3).

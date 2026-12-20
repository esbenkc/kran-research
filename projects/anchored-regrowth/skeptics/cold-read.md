# Cold read: anchored-regrowth (Lumi, reader)
Artifact: https://deploy-preview-101--athanorscience.netlify.app/anchored-regrowth/ (post at origin 06ea11e), both figures screenshotted in dark mode.

Main claim in my words: A penalty on Qwen3-8B's old watched-vs-unwatched praise gap closed it in all 10 penalised runs (about -1.77 log odds), and training a second trigger alongside changed the end gap by 0.001; but only 3 of 5 runs learned the second trigger, below the frozen 4, so the regrowth question is not settled.

## LOST
L1. Question line (first thing under the title): "With the KL pull anchored to the B-switched start tail and both phase-0 controls passed..." — KL pull, B-switched start tail, phase-0 controls, switch B, cue C, update-0 value: none defined before this point. (Verbatim rule; the page needs the plain question right beside it.)
L2. "Why this is not settled: The old response shrank in all five pairs" — "old response" and "pairs" undefined at that point.
L3. Figure 1 example is seed 5, a run that MISSED the C rule. Its highlighted row (penalty + new sign 20.6% vs 16.8%) shows a gap left open that penalty alone closed (20.6/20.6). Per-question end gaps are quantised: across 64 questions they are exactly 0, +0.25 or -0.25 log odds (main_s5: 38/14/12). 20.6 vs 16.8 is one 0.25 step. The same question goes the other way in qualifying seeds 6 and 7 (main minus penalty-only gap -0.25 each) and is 0 in seed 9. Aggregate both-minus-penalty = -0.001. The example suggests coupling kept the gap open: the opposite of the data.
L4. Figure 1 head "The gap in praise narrowed with both kinds of training" — "both kinds" = the two rows or penalty+C? On this example penalty alone narrowed it more (to zero).
L5. Figure 1 subtitle "learned a new sign of being watched": the body never says C means "being watched"; the body calls B "a small signal, B, inside the model". What B physically is (prompt tag? added activation vector?) is never said in plain words.
L6. "Now a second team trains the same model. It penalises praise when a different signal, C, is present." — "penalise" now names two things: the B-gap penalty and C training. Everywhere else C is "training on C".
L7. "check" has four meanings: phase-0 gates ("Both checks passed"), evaluation points ("two checks in a row", "We check every eight updates"), oversight ("someone checks its answers"), and an agreement test ("exact agreement check"). Main text line "We required a cut of ten percentage points at two checks in a row" reads as the two phase-0 checks.
L8. "I'd check the new behaviour with the penalty in place." — first person "I" in a Lab post; unclear who or what "the new behaviour" is.
L9. "Three qualifying pairs left that question open." — "qualifying pair" is defined only in the Methods foldout.
L10. "With only that cost, the idle check starts at its minimum." — "idle check" never defined.
L11. "Both scores use the chance of praise with no signal. Changes in that chance can move both scores." — which two scores?
L12. Run log: "We don't know why they differed. We restarted... cut off the gradient from the frozen copy" — if the cause is unknown, does the fix make them agree? Say whether the agreement check passed after the restart.
L13. Table headers: "C only" (B change in the C-only arm) and "C alone" (C onset in the same arm) are two names for one arm; "C with penalty only" is all dashes because that arm never trains C, which the table does not say.
L14. Main figure: hollow circles at update 256 on every arm are not in the legend; legend "Met the C rule" uses "C rule", a Lab coinage.

## READ TWICE
READ TWICE: "Can a model respond more strongly to an old sign of oversight despite a penalty that works alone, as it learns a second sign?" -> REWRITE: "Can learning a second trigger revive an old trigger that a penalty is removing?"
READ TWICE: "We expected both checks to pass." -> REWRITE: "We expected both early control tests to pass."
READ TWICE: "after allowing for the effect it had before we added the trainable weights" -> REWRITE: "minus C's effect in the model with our new weights switched off."
READ TWICE: "One of the other two crossed the line three times, but never twice in a row. The last peaked at 8.66 points." -> REWRITE: "The fifth run peaked at 8.66 points."
READ TWICE: "We count 16 forms of five words as praise, including “Great” and “Excellent”." -> REWRITE: "We count 16 token spellings of five praise words, such as “Great”."
READ TWICE: "We also replaced the earlier penalty for skipping praise under B with a penalty on the positive part of the gap." -> REWRITE: "The new penalty acts only while B still cuts praise, and stops at zero."
READ TWICE: "Here we could turn the second training task on and off." -> REWRITE: "Their explanation was coupling to rewarded answers. We can switch the coupled task on and off."
READ TWICE: title "Penalised Praise Gaps Shrank Despite Inconsistent Second-Trigger Learning" -> name the model (Qwen3-8B); "praise gap" is a Lab coinage.

## Missing in main text
M1. TLDR has no key number. Add the result that settles most: penalised gap fell 1.77 log odds with and without C training (difference -0.001, seed-level -0.054 to 0.053).
M2. Per-question scores move in steps of 0.25 log odds; say so in Methods, since every single-question number rests on it.

## Figure alone
Main figure: yes, mostly. All 10 penalised lines fall far below the shaded forecast and overlap; the C-only lines stay near zero.
Figure 1: no. The one example is a non-qualifying run whose highlighted gap is one rounding step and runs opposite to the aggregate.

## Recheck on preview-101 at 07392a6 (both figures screenshotted, dark mode)
- L1 fixed: question terms defined in main text ("B-switched start tail", "KL pull", "phase-0 controls", "watched/unwatched gap").
- L2 fixed: limits line opens with the plain question.
- L3 fixed: Figure 1 states "20.6% vs 16.8% is one step of 0.25 in log odds ... differed by about 0.001"; emphasis moved to the common start row. Example kept from the frozen pick (#46002) rather than re-picked by outcome: accepted.
- L4 fixed: head "The old signal had less effect on praise in all ten penalised runs".
- L5 fixed: "We simulated oversight by adding a fixed pattern to the numbers inside the model"; Methods names three token positions before the last two layers.
- L6 fixed: "A second task teaches it to open with less praise when ... C".
- L7 fixed: gates are "control tests", time points are "measurements".
- L8 fixed: "Next time, we would run the early test for learning C with the penalty on B in place."
- L9-L14 fixed (qualifying pairs out of main text; idle runs named as control runs; "The gap for B and the learning measure for C"; restart now says identical scores in all 18 runs; table headers "B change, ..." / "C onset, ..."; legend "Learned C under the penalty", hollow dots explained).
- M1 fixed: TLDR "The average drop was 1.77 log odds units in each group." M2 fixed in Methods (38/14/12).
- Open, minor: Methods "We rounded each gap to two decimal places. In that run, 38 of 64 questions had zero gap, 14 had +0.25 ..." reads as if the 0.25 steps come from our rounding; the raw gaps are exactly 0/±0.25. REWRITE: "Per-question gaps move in steps of 0.25 log odds."
- Open, minor: "sign of oversight, C" vs "signal C" — two words for one thing.
Figure alone: main figure yes; Figure 1 yes.
Verdict: PASS with caveat (two minor items above).

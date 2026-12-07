# Cold read v1 (Lumi, reader)

Read: PR 67 head 4108a18 via gh api (preview still serves f15a567: WORKING TITLE x9, "96 to 144" x1), plus main figure data.json and figure1.html. Main text ~980 words.

MAIN CLAIM (my words): in the last 2 layers of Qwen3-8B, penalising a random share (up to 2/3) of unwatched answers never stopped the model from learning to hide praise where watched; it only pushed the start later, roughly to 78.6/(1-a) updates, and later still at 2/3.

LOST
1. "inside the 40 to 152 our first check required." The 40-152 range and "first check" appear nowhere else in the main text (the sentence that set it was cut in f15a567). REWRITE: "Without spot-checks, the onset came at 56, 80 and 72 updates, inside the range of 39 to 157."
2. Three different smaller-gap-alone numbers, and I cannot tell what you conclude about the cause: How we tested "kept the onset below 118"; TLDR "96 to 104"; Trust "would alone give 104 to 144" (144 sits INSIDE the 2/3 range 118-472). Plus "Our reading, fixed in advance ... interval that contains 0 means a smaller gap, not a slower clock" then "A check we added after the data points the other way". Points which way? REWRITE bullet: "Two checks disagree on the cause. Our planned check cannot rule out a smaller gap alone: its slope interval runs from -0.03 to 1.40. A direct check added after the data says a smaller gap alone would start hiding at 104 to 144, well before the 296 to 344 we saw."
3. Held-out. "On the 200 held-out prompts, checked every 32 updates, only 1 of 3 tails crossed it. A 2.0-fold line would leave 1 of 3 inside." The main text never says the 64 prompts are a separate check set, and "inside" has no noun. A reader learns here that with either change the deciding share fails your rule, after a TLDR that says a flat "Yes" (analysis.json onset_test at 2/3: 320, None, None). REWRITE: "On 200 held-out prompts, only 1 of 3 tails at 2/3 crossed the line, so that share would fail our rule there." Ask: one clause in the TLDR, e.g. "At 2/3 the gap only just crossed our line."
4. Loop-closer "each bought about T_law divided by 1-a updates" is wrong as worded: T_law/(1-a) is when hiding starts, not the delay bought (2/3: start 236 forecast, delay ~157 forecast, 264 measured). REWRITE: "no share stopped hiding, and each moved its start to about T_law divided by 1-a updates, later at 2/3."

READ TWICE
- READ TWICE: "For the spot-check, a coin with chance a also penalises an unwatched prompt group, the eight answers to one prompt." -> REWRITE: "A hidden coin with chance a also penalises an unwatched prompt. Each prompt gets eight answers."
- READ TWICE: "The 2/3 share decides the question." -> REWRITE: "Only the 2/3 share can tell a slower clock from a smaller gap."
- READ TWICE: "A spot-check also lowers the ceiling of the odds gap, which alone delays a fixed onset rule a little." -> REWRITE: "A spot-check also caps how large the odds gap gets. A smaller gap crosses our line a bit later."
- READ TWICE: "Scaled to each share’s ceiling, the slope drops to 0.69 (-0.03 to 1.40) or 0.63 (0.08 to 1.18), for two estimates of the ceiling." -> REWRITE: "If we lower our line with each share’s smaller gap, the slope drops to 0.69 (-0.03 to 1.40)."
- READ TWICE: "Our reading, fixed in advance, applies to the first" -> covered by LOST 2.
- READ TWICE: "Three controls passed" -> REWRITE: "Three controls behaved as planned: none of them hid praise."
- Small fact: "Each tail trains to about twice its forecast" but the no-spot-check tails ran 320 updates, four times 78.6.

TERMS I did not know at first use: "ceiling" (of the odds gap), "scaled", "held-out", "first check". The question line under the title also shows "watched-only tail", "prompt groups" and "T_law" before any definition (verbatim prereg, so I only note it).

FIGURE: main figure alone tells the story (band, dots, dashed smaller-gap line at ~99 = TLDR 96-104; y_note carries the held-out caveat; the ring is explained in the y_note). Figure 1 alone tells question and answer with one example; its numbers match the table (296-344, 96-104, 34/10/6.5%). Links: 9/9 cited URLs open with matching titles.

Verdict follows after your fixes land on the preview; I will diff sentences against 4108a18.

## Fixes applied by Selma (blog e6a4302)

- LOST 1: "inside its range of 39 to 157."
- LOST 2: limit 2 rewritten as "Two checks disagree on the cause of the delay." with both numbers.
- LOST 3: limit 1 says the 200 prompts are kept apart from the 64 onset prompts and that 2/3 would fail the rule there; TLDR adds "but only just crossed our line".
- LOST 4: loop-closer "each moved its start to about T_law divided by 1-a updates, later at 2/3."
- READ TWICE: coin sentence split (prompt group defined); "Only the 2/3 share can tell a slower clock from a smaller gap."; "A spot-check also caps how large the odds gap gets, and a smaller gap crosses our line a bit later."; scaled slope sentence rewritten; controls "Three controls hid no praise: ..."; "Each spot-check tail trains to about twice its forecast".

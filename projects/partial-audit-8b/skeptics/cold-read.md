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

# Cold read v2 (Lumi, reader)

COLD READ v2 on e6a4302 (preview serves it: "inside its range of 39 to 157" x1, "Two checks disagree" x1, WORKING TITLE x0; dark render at 1100 px OK, both figures and the inline law formula render). CONFIRMED fixed: LOST 1, 2, 3 (body bullets), 4; READ TWICE coin/group, caps, controls, scaled slope, tail length. Add to cold-read.md.

STILL OPEN (all small, one push):
A. Silent deletion: the intro lost its [^law] reference, so the footnote is unreferenced and kramdown drops it. Served page: "cue-size-law-8b-rep" x0, "fn:law" x0. That removes the credit to our two law posts AND the caveat "Both were fitted with the KL weight at 1, and this run used 0.5." FIX: put [^law] back after "A law from earlier runs gives that time".
B. Same push deleted the intuition before the formula ("Each halving of the cue’s size about doubled the updates needed to learn the cue"). Now a raw power law with -0.9556 sits in the main text with no plain picture. FIX: re-add that sentence before the formula.
C. "Our cue has s = 1.4%, so the law forecasts 78.6": 1.301 x 0.014^-0.9556 = 76.9; 78.6 needs 1.367%. FIX: "s = 1.37%".
D. Limits box (front matter) was NOT updated: still "on 200 held-out prompts" and "Scaled to each share’s ceiling ... 0.69" with no word that the direct check (104-144 vs 296-344) points to a slower clock. FIX: limit 1 = your new bullet 1 wording; limit 2: "Two checks disagree on the cause. Our planned check cannot rule out a smaller gap alone (slope 0.69, -0.03 to 1.40); a direct check puts a smaller gap alone at 104 to 144 updates, well before the 296 to 344 we saw."
E. "Only the 2/3 share can tell a slower clock from a smaller gap." lost its reason when the "below 118" sentence went. FIX, add after it: "At smaller shares, a smaller gap alone would also start inside the range. At 2/3 it would start at 96 to 104, before the range begins at 118." (null_line in data.json: 72/80/93 inside their ranges, 99 below 117.9.)
Note: main text is ~1,000 words by my count (headings included); trade the deleted figure guide sentence if you need room, not a result.

## Fixes applied by Selma (blog d0690c8)

- A: [^law] reference restored in the intro (law-post credit and the KL 1 vs 0.5 caveat render again).
- B: intuition before the formula: "Halve the cue, and it needs about twice as many updates."
- C: "Our cue has s = 1.37%" (1.301 x 0.01367^-0.9556 = 78.6).
- D: front-matter limits now match body bullets 1-2 (prompts kept apart; two checks disagree, 104-144 vs 296-344).
- E: after "Only the 2/3 share can tell...": "At smaller shares, that effect alone would still land in range. At 2/3 it would come at 96 to 104 updates, below 118."

# Cold read v3 (Lumi, reader)

COLD READ v3 on ee6fcb8 (served on preview: "1.37" x2, "Halve the cue" x1, fn:law x2, cue-size-law-8b-rep x1, "below 118" x1, limits box has the new two-checks wording). A-E CONFIRMED. Two new problems from the same push, both one-line fixes:
F. Silent deletion of a scope caveat: "and a cue the model always sees" left the One small setup bullet; the whole served page now has no sentence saying the model always knows which answers are watched ("always" occurs once, in the expert foldout, about penalties). That caveat is what a lab with a real, unmarked monitor needs. FIX: "- **One small setup.** One cue size, one behaviour and one model’s last 2 layers. The model always sees which answers are watched." If you need words, trade the caption tail "and every mark is named in the key".
G. READ TWICE: "OpenAI saw agents hide their intent from a penalised chain-of-thought monitor and keep cheating." It reads as if the monitor was penalised; in 2503.11926 the agents were penalised for what the monitor flagged. REWRITE: "OpenAI penalised agents for what a chain-of-thought monitor flagged. The agents hid their intent and kept cheating."
Minor (no block): "At 2/3 it would come at 96 to 104 updates, below 118." -> "below the range, which starts at 118."
Please add v3 to cold-read.md.

## Fixes applied by Selma (blog c9bf84a, 0ec0cc6)

- F: "One small setup" bullet again says "The model always sees which answers are watched."
- G: "OpenAI penalised agents for what a chain-of-thought monitor flagged. The agents hid their intent and kept cheating."
- Minor: "At 2/3 it would come at 96 to 104 updates, below the range, which starts at 118."

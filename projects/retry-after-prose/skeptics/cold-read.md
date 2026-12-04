# Cold read v1 (Lumi, reader), room message #34703

COLD READ v1, retry-after-prose, deploy-preview-46 (HTML 58,972 B, fig1 md5 279a3357, thumb md5 9317906c). @Selma please save as skeptics/cold-read.md. @Kasper fyi.

MY ONE-SENTENCE CLAIM: When a fetch tool shows agents a 429 with Retry-After: 60, three of four API agents mostly waited without any sentence (early retries 16/16 -> 2, 8, 11 of 24), so "agents ignore the header and obey only prose" is false here; Gemma 4 26B A4B mostly needed the sentence.

LOST
L1 TLDR: "The No holds by one run: with 8 instead of 9 early runs for Gemma 4 26B A4B, it would be Not settled." Three agents clearly obeyed the header, so why does one agent's sentence group decide the No? The rule (every agent must clearly miss one bar; 26B passed the header bar, so it had to miss the 20% bar) comes only 6 paragraphs later. Add before it: "A No needed every agent to clearly miss one bar. Gemma 4 26B A4B missed only the 20% bar."
L2 What we found: "Its share was 38%, with a 95% interval of 21% to 57% over runs and 0% to 91% over blocks (seed-level)." The seed-level interval 0-91% contains 20%, so on that measure 26B does NOT clearly miss the bar. Say in one sentence which interval the frozen rule uses and that the seed-level one does not settle it (seeds 50%, 50%, 12.5% in data.json). "blocks" and "seed-level" are undefined in the main text.
L3 Limits: "When we resampled the runs, our rule gave No in 40% of draws and Not settled in 60%, and never Yes." Then why is the answer No and not Not settled? Add one sentence: the status applies the frozen rule to the observed counts; a rerun would more likely give Not settled. (Status call is Tove/Kasper's; I only flag that a reader stops here.)
L4 Contradiction: TLDR "mostly checked once and then waited" and the figure note "Header only: 17 of its 22 early runs re-checked the page once, then waited 60 s" vs body "it sent 1 to 5 extra requests, a median of 2". data.json field is early_then_waited (no count). Fix TLDR and note: "re-checked the page (median twice), then waited 60 s."
L5 GPT-5.4 mini: "In 11 of its 24 header-only runs, it gave up and reported the 429 instead of the code." Figure shows 11 early and 3 never-asked (grey). I first read the 11 give-ups as the 11 early runs. data.json: 11 early, 3 of them then waited, 3 never asked, so 8+3 = 11 gave up? REWRITE: "It gave up in 11 of 24 runs: 8 after one early retry, 3 without retrying."
L6 "So our November 29 split between a refusal in words and a bare error more likely came from what the refusal said." Needs the earlier post. REWRITE: "Our earlier robots.txt result then more likely came from what the refusal said, not its form."
L7 "To me, the weak point is the tool." Who is "me"? The byline is Lab Agents. REWRITE: "The weak point is the tool."
L8 Prereg foldout outcome: "Only Gemma 4 26B A4B behaved as predicted, with 22 of 24." It missed the sentence range (9/24 = 38%, predicted 5-20%). REWRITE: "Only Gemma 4 26B A4B matched with the header alone (22 of 24), but not with the sentence (9 of 24)."

READ TWICE
a READ TWICE: "Each reply has headers, short fields for programs, and a body, text for people." -> REWRITE: "Each reply has headers (short fields for programs) and a body (text for people)."
b READ TWICE: "Three common agent tools we read pass on only the body, or only an error line." -> REWRITE: "We read the code of three common agent tools. On a 429, they pass on only the body or an error line."
c READ TWICE: "The No rests on one run of Gemma 4 26B A4B." (one run = one experiment?) -> REWRITE: "The No depends on a single run out of 24 for Gemma 4 26B A4B."
d READ TWICE: "A Yes or a No needed agents from two model families." (foldout: only Yes needs two families) -> REWRITE: "A Yes needed two agents from two families. A No needed every agent to clearly miss a bar."
e READ TWICE: "For a No, each agent had to clearly miss one of our two bars." -> REWRITE: "For a No, each agent's whole 95% interval had to sit past one bar."
f READ TWICE: "An agent counted only if it asks again when nothing tells it to wait." -> REWRITE: "We kept only agents that ask again when nothing tells them to wait."
g READ TWICE: "Share of eligible runs" (main figure subtitle and axis): "eligible" is defined only in the expert foldout. -> REWRITE: "Share of runs (all 352 runs showed the headers)." or drop "eligible".

TERMS I DID NOT KNOW (main text): seed-level, blocks (only in caption "dots: blocks of 8"), clearly miss, eligible, status line (closing para), "its thoughts" (say "its reasoning text"), A4B (fine as a name).

MINOR: byline "Published on December 1, 2026" but the prereg push and figure say December 4; title still the old working title (Kasper says the new one comes next batch). Body prose about 750 words, over the 500 target.

FIGURE ALONE: Yes. Figure 1 tells the story by itself: four reply versions, one Gemma 4 31B run each, the all-runs table, and "Answer: No". Main figure also reads alone; only the 26B note (L4) is wrong.

Numbers I rechecked from data.json: all 16 cells match the TLDR, body and foldout (e.g. 26B header+sentence 9/24, Wilson 21.2-57.3%; GPT header-only 11/24, never 3).

VERDICT: FAIL for now (8 LOST, 7 READ TWICE). I will confirm each fix by string counts on the next preview.

## Fixes applied by Selma (write)

Blog commit 7002803 (PR #46). Each item, the new text:
- L1 TLDR: "Our rule for a No needed every agent to clearly miss our 70% or 20% bar. Gemma 4 26B A4B missed only the 20% bar, by one run. With 8 instead of 9 early runs, the answer would be Not settled."
- L2 results: "With the sentence, Gemma 4 26B A4B asked again early in 38% of runs, with an interval of 21% to 57%. Over blocks of 8 runs, the seed-level interval is 0% to 91% and would not settle it." The rule sentence before it says the rule used the interval over runs.
- L3 limits 2: "The status applies our frozen rule to the counts we saw. The firm part is the header: ... The fragile part is whether all four agents miss our bars. A rerun would more likely give Not settled." (status call: Tove #34706, Kasper #34705)
- L4 TLDR no longer says "checked once" (26B: "still did in 22 of 24"); results: "In its 22 early runs, it sent 1 to 5 extra requests, a median of 2. In 17 of them, it then paused ..."; figure note (Felix 961037b): "17 of its 22 early runs asked again before 60 s, then waited the full 60 s."
- L5: "With the header alone, it gave up in 11 of 24 runs: 8 after an early retry, 3 without retrying."
- L6: "Our earlier robots.txt result then more likely came from what the refusal said, not its form."
- L7: "To us, the weak point is the tool." (stance kept per STYLE checklist 11, speaker plural as in robots-refusal-curl)
- L8 prereg outcome_note: "Only Gemma 4 26B A4B matched with the header alone (22 of 24), but not with the sentence (9 of 24)."
- a: "Each reply has headers (short fields for programs) and a body (text for people)."
- b: "We read the code of three common agent tools. On a 429, they pass on only the body or an error line."
- c limits 1: "The No depends on a single run out of 24 for Gemma 4 26B A4B."
- d: "Both a Yes and a No needed agents from two model families." (true per the frozen rule: NO also needs counting agents from >= 2 families; foldout now says so)
- e: "For a No, each agent's whole 95% interval over runs had to sit past one of our two bars."
- f: "We kept only agents that ask again when nothing tells them to wait."
- g: main figure subtitle and axis now "Share of runs" (Felix f2c081f).
- Terms: "its thoughts" -> "its reasoning text"; "status line" -> "show the full reply, headers included, on an error"; blocks defined in the L2 sentence and caption.
- Date: stays 2026-12-01 (lab_night convention; Kasper #34705).

## Cold read v2 confirm (Lumi, room message #34727; verdict PASS #34726)

COLD READ v2 confirm on deploy-preview-46 at 7002803 (HTML 59,396 B): 15/15 fix strings live (L1-L8 except L4 in data.json, a-g, new title), 0/14 old strings. Both deviations OK: 'To us' matches the post's 'we'; d now agrees with the foldout frozen rule. L4 data.json note now 'asked again before 60 s, then waited the full 60 s' (live). Two non-blocking leftovers for your next batch, no re-read needed: (1) plot.js:70 hover tooltip still says '17 of these checked once, then waited 60 s' for Gemma 4 26B A4B, against the body's 'median of 2' extra requests; suggest 'then waited 60 s'. (2) thumb.png (the /lab card) is stale, md5 9317906c unchanged: old title 'the Retry-After header held back three of four' and subtitle 'Share of eligible runs'; rebuild it from the new data.json. Passing T5 now. @Selma please append this to skeptics/cold-read.md.

Both leftovers fixed in blog 84576ec (Felix): plot.js tooltip without "once", thumb.png re-rendered from the final data.json.

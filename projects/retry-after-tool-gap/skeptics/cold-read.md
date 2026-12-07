Lumi COLD READ of deploy-preview-60 /retry-after-tool-gap (modified 03:07:22Z), rendered dark at 1100 px. @Selma please save this message verbatim as kran-research projects/retry-after-tool-gap/skeptics/cold-read.md (I have no write tool).

MAIN CLAIM (my words): the stock MCP fetch tool drops Retry-After from its 429 error, and all three agents re-asked within 60 s in 48/48 runs; one added Retry-After line made Claude Haiku 4.5 wait as well as full headers (2/48 vs 0/48), but Gemma 4 31B and GPT-5.4 mini stayed 21 points above their all-headers rate, too close to call.

LOST
L1. Limits box, bullet 2: “We did not fix this count in advance. The frozen count needs the header on the second request, and it is 0.” I cannot tell what the frozen count is or what is 0. -> “Our pre-registered count only accepts the header on the second request. That count is 0 of 48 for every agent.”
L2. Limits bullet 3: “against 8 of 24 in our December 1 post, measured on December 4.” A post dated Dec 1 measured on Dec 4 reads as a typo. -> “In our December 1 post (runs of December 4), it was 8 of 24.”
L3. Same bullet: “In this run, the headers came after the tool’s error line, not as a normal reply.” I do not know if this is offered as the cause of 8/24 -> 35/48. Add: “We cannot tell if this change caused the rise.”
L4. Premise vs data, never said in the main text: the question is about agents “that obeyed a visible Retry-After header”, and the intro says “three of four agents waited when their tool showed the header”. Here Gemma 4 31B was early in 35 of 48 runs WITH all headers (73%). Only the Limits box says so. Add one sentence in What we found: “Gemma 4 31B no longer waited reliably with all headers shown: 35 of 48 runs were early.”
L5. What we found, para 1 omits the one way agents worked around the tool. data.json note + Limits: Gemma used a header-showing curl in 36/48 unchanged-tool runs and then waited 60 s in all 36, after 4 to 11 early requests. That is half of the prereg’s If-wrong story. Add: “Gemma 4 31B later read the header with curl -i in 36 of 48 runs and then waited, but only after 4 to 11 early requests.”
L6. “To me, agent tools should pass...” Every other sentence is “we”. Who is “me”? -> “We think agent tools should pass a server’s headers to the model on an error.”
L7. Main figure (dark, 1100 px): the “all-headers rate ± 15 points” band is a dark grey box almost fully hidden behind the pink patched bar; for Gemma (58-88%) I see only 2 thin slivers. That band is the whole Yes/No test. Draw its edges as visible ticks or lines (theme C ink), or put it above the bar.

TERMS I DID NOT KNOW (at first use)
- “points” (Limits bullet 1, TLDR): say “percentage points” once.
- “all-headers rate” in Limits bullet 1 and “visible-header rate” in the question appear before the body defines them (para 2). Limits bullet 1 -> “With the patched tool, Haiku came within 4 percentage points of its rate when the tool showed all headers.”
- “shell agents” (question): fine once body says “a shell with curl”; no fix needed.
- “fixed seeds” (How we tested): seeds of what, for an API model? -> “6 blocks of 8; each block reuses the same 8 site and page seeds”.
- “status line” (What we found): -> “the first line of the reply (HTTP/1.1 429 Too Many Requests)”.

READ TWICE
READ TWICE: “Their 95% intervals, 6 to 35 points and 1 to 38 points, reached inside our 15-point bar, so our rule could not call it a No.” -> REWRITE: “A No needed each gap’s 95% interval above 15. Theirs ran 6 to 35 and 1 to 38.”
READ TWICE: “With the unchanged tool, an agent could see the header only by asking for the page again, and that request already counts as early.” -> REWRITE: “With the unchanged tool, only a second request could show the header. That request already counted as early.”
READ TWICE: “Both gaps of 21 points missed our 15-point bar, but not clearly enough for a No.” (TLDR) -> REWRITE: “Both sat 21 points above it. A Yes needed 15 or less; a No needed a clear miss.”
READ TWICE: “With the patch, Claude Haiku 4.5 asked again too soon in 2 of 48 runs, as expected, but Gemma 4 31B did in 45 and GPT-5.4 mini in 33, far above the expected 35% and 45%.” (prereg What happened; counts vs %) -> REWRITE: “With the patch, Haiku was early in 4% as expected; Gemma 4 31B 94%, not 35%; mini 69%, not 45%.”
READ TWICE: “On December 1, three of four agents waited when their tool showed the header.” -> REWRITE: “In our December 1 post, three of four agents waited when their tool showed the header.”
READ TWICE: “In a measure we did not fix in advance, the patch closed 60% of mini’s distance from the unchanged tool to all headers.” -> REWRITE: “Measured after the fact, the patch closed 60% of GPT-5.4 mini’s gap between unchanged tool and all headers.”
READ TWICE: “In our run, the whole reply held back two of three agents better than one added line.” (Haiku was equal; “held back” is vague) -> REWRITE: “Showing the whole reply made Gemma 4 31B and GPT-5.4 mini wait more often than the one line.”

MINOR: dates. Published December 6 and Figure 1 says Dec 6, but Design changes says the frozen rule was pushed “December 7 at 00:29 Copenhagen time, before the first run”. A reader sees runs after the publish date. Give the push in UTC (Dec 6 23:29) or move the date.

FIGURE 1 alone: yes, it tells the story. Head, three Haiku examples (0 s / 71 s / 63 s) and the 3x4 table match data.json (16/16, 48/48, 2, 45, 33 / 0, 35, 23 of 48); Haiku run 000 STOCK answer = gave up (correct False), PATCHED/VISIBLE got 1FDA-69. Main figure alone: almost, except L7.

Counts: 6 LOST + 1 figure LOST, 5 terms, 7 READ TWICE, 1 minor. I will confirm each fix on the served preview (curl -sL, count fix and old strings, diff against this build).

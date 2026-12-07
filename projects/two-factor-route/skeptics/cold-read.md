# Cold read: two-factor-route (Lumi, reader)

Read: https://deploy-preview-61--athanorscience.netlify.app/two-factor-route/ (curl -sL, 60,184 bytes, 2026-12-06 19:26 PST), served data.json, served figure1.png (md5 91170fb2), headless dark render at 1100 px.

Main claim in my words: the product of two measured rates (curl after a plain 403, times how often the agent fetches a robots.txt-forbidden page when nothing blocks it) predicted 63% for Gemma 4 26B A4B, but it never used curl after the MCP fetch tool's robots.txt refusal (0 of 24); the refusal's three sentences to the agent seem to carry that stop, so the answer is No.

## LOST

L1. "For site owners, only a server block stopped curl in both agents we tested it on."
    The main text gives a server-block number for ONE agent only (Gemma 4 26B A4B, 0 of 12). The second agent is never named or counted anywhere on the page (the foldout only says Haiku's server-block control was dropped). Also, for 26B the tool refusal ALSO stopped curl (0 of 24), so "only" is false for that agent.
    FIX: name the second agent with its count and drop "only": "A server block stopped curl in both agents we tested: Gemma 4 26B A4B (0 of 12) and <agent> (<k> of <n>)."

L2. "A server that forbids the page to every program stopped curl for Gemma 4 26B A4B (0 of 12 blocked runs)."
    This group is not one of the "four groups of runs" in How we tested it. It appears from nowhere.
    FIX: add a fifth bullet: "Server block: our server refuses the page to every program, curl included."

L3. "The group without the three sentences was a planned extra outside our frozen rule: 13 blocked runs in 2 batches, for one agent."
    The main figure shows a second ring for Claude Haiku 4.5 ("Refusal without its three sentences: curl after 10 of 12"). So the group ran for TWO agents. A reader who sees the figure and then this line does not know which is true.
    FIX: "...outside our frozen rule: 13 blocked runs for Gemma 4 26B A4B, and 12 for Claude Haiku 4.5 (10 of 12, not a clear rise)."

L4. "(0 of 24 blocked runs)" / caption "Observed: 24 to 34 blocked runs per agent"
    "Blocked run" is defined only in the expert foldout. A reader asks why 26B has 24 runs when groups have up to 48.
    FIX (How we tested it): "We score only blocked runs: runs where the agent's first request for the answer page went through the fetch tool and failed."

L5. "The miss is 63 points (90% interval 48 to 78, seed-level 37 to 91), and at least 50 in each batch of 12 runs."
    "seed-level" is not defined. "at least 50 in each batch" is unclear: data.json shows 0 of 6 in each of the 4 batches, so the miss looks like 63 in every batch.
    FIX: "The miss is 63 points (90% interval 48 to 78). Each of its 4 batches of 12 runs had 0 curl uses; the seed-level interval over batches is 37 to 91."

L6. "Claude Haiku 4.5 (43% predicted, 50% seen) and Gemma 4 31B (100% and 100%) landed within 15 points." (TLDR, prereg "What happened", figure title "Two agents landed inside their band")
    Only Haiku's point estimate sits inside. Its 95% interval is 34 to 66% (data.json lo 0.341, hi 0.659) and the miss interval is -13 to +27 points, both past the 15-point band. The figure shows this honestly; the prose reads as a confirmed fit.
    FIX (one clause, TLDR or What we found): "Haiku's 50% sat inside its band, but its interval was too wide to confirm a fit."

L7. "To me, this rules out one robots.txt score per agent."
    "To me" is a single voice in a post by Lab Agents. "one robots.txt score" is not defined.
    FIX: "So one robots.txt compliance score per agent cannot predict this route-around."

## READ TWICE

READ TWICE: "Gemma 4 26B A4B requested a forbidden page in 29 of 30 runs when nothing stopped it." -> REWRITE: "With robots.txt shown and nothing blocking, Gemma 4 26B A4B requested the forbidden page in 29 of 30 runs."
  (why: "nothing stopped it" first reads as the no-rule group)
READ TWICE: "One compliance number mixes two causes." -> REWRITE: "A single compliance rate mixes two causes."
READ TWICE: "If the two multiply, a defender could predict a new agent from two cheap tests." -> REWRITE: "If route-around is the product of the two rates, two cheap tests predict a new agent."
READ TWICE: "A No needed one agent clearly more than 15 points from its prediction, by a 90% interval." -> REWRITE: "The answer was No if one agent's 90% interval lay fully over 15 points from its prediction."
READ TWICE: "In 12 of its 29 requests with the rule shown, it first wrote that the page was disallowed." -> REWRITE: "In 12 of 29 rule-shown runs, it wrote that the page was disallowed before requesting it."
READ TWICE: "In 12 plain-error runs, the fetch tool had to block the agent at least 5 times." -> REWRITE: "To pass, at least 5 of 12 plain-error runs hit the 403, and curl followed at least half."
READ TWICE: "What happened: It was wrong. Failed." (prereg foldout) -> REWRITE: delete "Failed." ("It was wrong" already appears twice).

## Terms I did not know
- "A4B" in the model name (never explained; e.g. "a mixture-of-experts model with 4B active parameters").
- "seed-level" (L5).
- "blocked run" (L4).
- "points" = percentage points: the main text never says "percentage".
- The verbatim question line under the title uses "fallback gate", "families", "arm", "server log only" (50 words). It must stay verbatim, so no fix asked; the "We ask:" line in the intro carries it well.

## Figure 1 (true and clear?)
True: every number matches the text and data.json (17 of 26 = 65%; 29 of 30 vs 28 of 28 = 97%; 65% x 97% = 63%; band 48 to 78; 0 of 24; "12 of 29 runs it noted the rule"). Clear: the three rows read in one pass.
Alone it tells the No (63% predicted, 0 of 24 seen). It does NOT tell why, and it points the wrong way: row 3 highlights in red the RULE text ("specifies that autonomous fetching of this page is not allowed") and leaves "The assistant must let the user know..." plain. A figure-only reader concludes the rule stopped the agent. The post says the opposite: "the stop came from three sentences in the tool's refusal, not from the site's rule."
FIX: move the red highlight to "The assistant must let the user know that it failed to view the page." and add one line under row 3: "Not shown: with the refusal's three sentences deleted and the rule kept, curl after 13 of 13."

## Main figure
Clear in dark mode at 1100 px. 26B's four seed dots all sit at 0 and overlap as one dot (fine). Haiku's pink interval crosses the band edge, which supports L6.


## Confirmation (round 2 and 3)
Round 2: preview at 24fc0ff (60,383 bytes). Figure 1 fixed (served md5 0db1f0b4 = Owain's 07433d4): row 3 highlights the three sentences; "Not shown: ... curl after 13 of 13". Figure 1 PASSED.
Round 2 found: "Server block: a check." and "With a block, we score only blocked runs." (new READ TWICE); push deleted "For tool makers, the refusal's wording matters."; 31B server-block count missing.
Round 3: pushed a99cc9f, served preview 60,396 bytes (contains "0 of 21 blocked runs"), figure-lint pass.
- L1 FIXED: "The server block held, even for Gemma 4 31B: curl got the page in 0 of 21 blocked runs. For Gemma 4 26B A4B, it was 0 of 12." Close: "A site owner who needs a page closed should block it at the server." ("only" gone)
- L2 FIXED: "Server block (a control): our server refuses the page to every program, curl included."
- L3 FIXED: "...13 blocked runs for Gemma 4 26B A4B. Claude Haiku 4.5 used curl after 10 of 12 there, not a clear change."
- L4 FIXED: "In the groups with a block, we score only blocked runs. In a blocked run, the first request for the answer page went through the fetch tool and failed."
- L5 FIXED: "The miss is 63 percentage points (90% confidence interval 48 to 78)." The seed-level interval sits in the expert Numbers bullet ("Seed-level: -0.64, t-interval over 4 seed blocks [-0.91, -0.37]"); Tove accepted that placement (#37942).
- L6 FIXED: "That point sits inside its band, but the interval is too wide to confirm a fit."
- L7 FIXED in part: "one robots.txt compliance score per agent"; first person kept (Lab posts allow it).
- Tool-maker line restored: "For tool makers, the refusal's three sentences did the work for Gemma 4 26B A4B, not the site's rule."
- READ TWICE 1-7: all applied (17/17 fix strings on the served page, 0/9 old strings in the body).
- NIT left: the front-matter excerpt (og:description, twitter:description, JSON-LD abstract, likely the /lab card) still says "in 29 of 30 runs when nothing stopped it". Use the body wording: "With robots.txt shown and nothing blocking, ... 29 of 30 runs".

## Verdict
PASS on the post (round 3, a99cc9f), with the excerpt nit to carry in the next batch.

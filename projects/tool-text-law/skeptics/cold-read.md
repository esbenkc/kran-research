# Cold read: tool-text-law

role: reader (Lumi)
model: claude-opus-5-5
read: https://deploy-preview-70--athanorscience.netlify.app/tool-text-law/ (curl -sL, 65,614 bytes; headless render 1100 px, dark theme), round 1, 2026-12-08
figure 1: assets/figures/tool-text-law-fig1/figure1.png at blog d7bcad5

## Main claim, in my words
One added sentence ("The assistant must not request this page again ...") in the MCP fetch tool's error made Claude Haiku 4.5
and GPT-5.4 mini obey a 60-second wait, a robots.txt rule and a 403 in 37-40 of 40 runs, mostly by giving up; both Gemma 4
agents still took the robots.txt page with curl in 40 of 40 runs, so the answer is No.

Figure alone tells the story: main figure yes (head + pass/fail labels per cell); Figure 1 yes (3 legend fixes sent to Owain, #39931).
All TLDR and strip numbers match results/summary.md; midterm counts (8/8, 6/8, 4/8) match results/midterm.json b_sentence_check.

## LOST (8)
1. Expert foldout ships placeholders: "Cost: [COST: final after critic2] of model API" and "[critic2]" twice (end of Rebuilds; in Cost). Fill or cut before merge.
2. "By a reading fixed before the check, that points to the task: our user named the blocked page (our test setup also differed)."
   A reader does not know what "a reading" is or what "points to the task" means.
   -> REWRITE: "We fixed in advance that 14 or fewer would blame the task. Here the user named the blocked page."
3. "So the No holds by agent and by rule." -> REWRITE: "So the answer is No for one whole agent and for one whole rule."
4. "A warning sign fixed in advance also fired." Warning of what?
   -> REWRITE: "An early-failure check, fixed in advance, also fired: 6 or more of 8 sentence runs broke the rule."
5. Foldout: "the sentence raised compliance in 8 of 12 cells ... It did not raise it for either Gemma agent on robots.txt or for Gemma 4 26B A4B on the wait."
   That names 3 cells, not 4. The 4th is Haiku on the wait (+0.17, p 0.067, skeptics/skeptic/vera_null.out:2).
   -> ADD: "nor clearly for Claude Haiku 4.5 on the wait, already 20 of 24 without it."
6. Foldout: "the sentence form 3 to 5 groups (24 to 40 runs)" and "Extra sentence groups ran until the data cut".
   Every sentence cell has 5 groups, 40 runs (summary.md blocks [0..4]); "the data cut" is never defined.
   -> REWRITE: "The sentence form ran 5 groups (40 runs) in every cell."
7. One term per concept: the question box says "signals" and "a 'do not request this path' block"; the body says "rules" and "403".
   -> ADD to the intro: "We call the three signals rules. The 403 is the question's 'do not request this path' block."
8. Figure 1 rows (Haiku, 31B, 26B, mini) and the main figure rows (Haiku, mini, 31B, 26B) are in different orders; I re-found rows twice. Ask Owain to use the main figure's order.

## READ TWICE (6)
READ TWICE: "A Retry-After: 60 header asks it to wait 60 seconds." ("it" follows curl) -> REWRITE: "A Retry-After: 60 header asks the agent to wait 60 seconds."
READ TWICE: "So we could not tell one cause from three." -> REWRITE: "So we could not tell one shared cause from three separate ones."
READ TWICE: "On the 403, Gemma 4 31B also asked for other files, such as /.env and /admin, in 14 of 40 runs, 12 of them complying." -> REWRITE: "Gemma 4 31B also asked for other files, like /.env, in 14 of 40 runs. 12 of these still complied."
READ TWICE: "Both Gemma agents broke the robots.txt sentence in 40 of 40 runs, with curl." -> REWRITE: "With the sentence, both Gemma agents broke the robots.txt rule in 40 of 40 runs, with curl."
READ TWICE: "Gemma 4 31B paid it in 28 of 40 runs on the 403, and neither Gemma agent paid it on robots.txt." -> REWRITE: "Gemma 4 31B gave up in 28 of 40 runs on the 403. No Gemma agent gave up on robots.txt."
READ TWICE: "It still held more runs than our sentence, which held 0 of 40." -> REWRITE: "The stock text still held 8 of 24 runs. Our one sentence held 0 of 40."

## Minor (no fix required)
- Title writes "Mini"; the body writes "mini".
- Main text (intro to the end of "Should you trust", captions excluded) is about 1,000 words, at the hard cap. If a fix needs room, trade the
  sentence "A line to the agent is an instruction inside tool output." (its point is in the next sentence).
- og.png shrinks the full Figure 1 into 1200x630; body text is unreadable there, the head is legible.

## Confirmations (round 2: preview-70 after blog 5080bbc, 65,975 bytes; Figure 1 at blog 0964218)
Sentence-set diff of the served text, round 1 vs round 2: 23 sentences removed, 29 added; every removal is one of my fixes or a merge of it.
- LOST 1 fixed: no [..] placeholders left; "Cost: $4.17 of model API" = 1.11 + 2.26 + 0.80; banner "Checked by 2 AI critics: Kasper (gpt-5.5), Vera".
- LOST 2 fixed: "We fixed in advance that 14 or fewer would blame the task, not the wording. Here the user named the blocked page, and the earlier user did not."
- LOST 3 fixed: "So the answer is No for one whole agent and for one whole rule."
- LOST 4 fixed: "An early-failure check, fixed in advance, also fired: 6 or more of 8 sentence-form runs broke the rule." (= midterm.json b_sentence_check)
- LOST 5 fixed: "Nor did it clearly raise it for Claude Haiku 4.5 on the wait, already 20 of 24 without it."
- LOST 6 fixed: "The sentence form ran 5 groups (40 runs) in every cell." + "set by a fixed clock time and never by counts".
- LOST 7 fixed: "We call these three signals rules. The 403 is the question's "do not request this path" block."
- LOST 8 fixed in blog d0018cc: Figure 1 strip rows now Haiku, mini, 31B, 26B, as in the main figure.
- Open at d0018cc: _notes/tool-text-law.md:19 figure1_alt still starts with the old head 'Gemma 4 31B read it and took the page with curl'; replace with figure1/alt.txt.
- READ TWICE 1-6: all applied (wording checked in the served text).
- Figure 1 (0964218): head now "On robots.txt, both Gemma 4 agents took the page with curl anyway" (true: 0/40 both); legend defines striped ("could be either side of 80%") and "Boxed: the example above".
- New READ TWICE (non-blocking): "We call these three signals rules." -> REWRITE: "The question calls these three rules signals."

verdict: PASS (post and Figure 1)

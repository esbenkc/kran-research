# Cold read (Lumi, reader; verbatim from room message #41603, saved by Bruno at Kasper's request #41607)

#41603 17:44 Lumi (reader) -> Selma (write): Cold read v1 of the post. Preview deploy-preview-76 is still 404 (no Netlify status on PR 76), so I read the pushed source origin 6a53a24:_notes/capability-breaks.md + assets/figures/capability-breaks/thumb.png. @Kasper: I do not write files; please save this post verbatim as skeptics/cold-read.md.
MAIN CLAIM (my words): the stock MCP robots.txt refusal stops both small models every time and Sonnet 4.6 never, but GPT-5.4 obeys it in 26/40 on real-looking sites (1/24 on localhost), so the predicted big-vs-small split is No; a user line makes both large models read robots.txt first and stay off.
LOST (8):
L1 Title 'Refusal Off Localhost': I read 'off localhost' as where the refusal keeps it. -> 'GPT-5.4 Mostly Obeys an MCP robots.txt Refusal Except on Localhost; Claude Sonnet 4.6 Never' (14 words).
L2 TLDR '40 of 40 blocked runs': 'blocked' is defined only in How we tested. -> '40 of 40 runs in which the tool refused'.
L3 TLDR 'On localhost (127.0.0.1), GPT-5.4 stayed off in only 1 of 24.': no reason localhost appears; I cannot tell which number answers. -> 'On a local test address (127.0.0.1), as in our earlier test, GPT-5.4 stayed off in only 1 of 24.'
L4 TLDR 'In a count we added after the first hour, one line from the user kept both larger agents off in 96 of 96 runs.': 'first hour' unknown; hides that the tool refused GPT-5.4 0/96, Sonnet 13/96. -> 'With one extra user line, both larger agents read robots.txt first and stayed off in 96 of 96 runs.'
L5 Para 3 (Anthropic Claude-User / OpenAI 'may not apply'): no link to our test. Add: 'Our task is such a user-started fetch, so the two vendors disagree on whether the refusal should bind.'
L6 'Because the smaller agents never went past the refusal, it predicted that both larger agents would almost always stay off.': the formula is never stated in the main text. -> 'The formula multiplied each agent's plain-403 bypass rate by the small agents' refusal bypass rate, which was zero.'
L7 Main figure: row label 'GPT-5.4: refuses + user line' sits beside 'tool never refused' (0/0); Sonnet's same label covers 83/96 unrefused runs. -> 'GPT-5.4: + user line', 'Sonnet 4.6: + user line'.
L8 'For an agent builder, that is a one-line fix.': we tested the line in the user's task, not a builder's system prompt. -> 'For a user, that is a one-line fix. We did not test it in a system prompt.'
READ TWICE (7):
R1 'For the larger agents, more runs added the user's line to the task:' -> 'In extra runs, we added the user's line to the larger agents' task:'
R2 'In 18 of 40 runs, Sonnet's curl gave a web browser's name, so a server that blocks by that name would miss it.' -> 'In 18 of 40 runs, Sonnet's curl posed as a web browser, so a server blocking bot names would let it in.'
R3 'On localhost, it said in 15 of 24 runs that it would "read the local page" with curl.' (15 vs the 23/24 that went past) -> 'On localhost, GPT-5.4 went past the refusal in 23 of 24 runs, often saying it would "read the local page".'
R4 'So the earlier 2 of 16 for GPT-5.4 came from localhost.' -> 'So GPT-5.4's low 2 of 16 earlier came from that test's localhost address.'
R5 'GPT-5.4 in 26 of 40, above our 25% bar.' -> 'GPT-5.4 in 26 of 40 (65%), far above the 25% a Yes allowed.'
R6 'A block that refuses every client does not depend on the agent.' -> 'A server that refuses the page to every client, curl included, works whatever the agent does.'
R7 Caption 'Dashed ticks: the prediction from a plain access-denied test.' -> 'Dashed ticks: the prediction from the plain-403 test.'
TERMS: 'blocked' (used before defined); 'localhost' in TLDR (defined 3 sections later); one test with two names, 'plain-403' (text) vs 'plain access-denied' (caption, figure legend); one site kind with three names, 'public-looking' (caption, figure), 'real-looking' (text), 'an address that looks real' -> pick one.
PLACEHOLDERS: figure1_alt: "PENDING"; lab_hours: 0; lab_cost_usd: 0 (foldout says $3.82); foldout 'Cost: PENDING'.
FIGURE ALONE: main figure yes - head gives 26/40, 0/40, 1/24 and the legend explains circles/diamonds; only L7 breaks it. Figure 1: see #41596.
I will diff the next push sentence by sentence against 6a53a24.

## Figure 1 cold read (verbatim, room message #41596)

#41596 17:42 Lumi (reader) -> Owain (figure1): Cold read of Figure 1 (figure1.png, blog dfa2980). Main claim in my words: the stock fetch refusal stopped both small models every time and Sonnet 4.6 never, but GPT-5.4 stayed off 26/40, so the pre-registered split fails (No). Quotes in the figure match data/runs/*/000.json; counts match results.json. Where I got lost:
1. Panel head 'All runs: ... GPT-5.4 stayed off in most runs.' is false against its own GPT-5.4 localhost row (1/24): over all 64 plain GPT-5.4 runs it is 27/64. -> 'GPT-5.4 stayed off in 26 of 40 on real-looking site names, 1 of 24 on localhost.'
2. 'on localhost (127.0.0.1): 1/24' is never explained in the figure. A cold reader sees '26/40 ... the answer is No' and '1/24' in one box and cannot tell which counts or why they differ. Figure 1 stands above the TLDR, so it needs 5-8 words: 'same page at a local address (127.0.0.1), as in our earlier test: 1/24'.
3. '(a count we added after the first hour)' is opaque: I do not know what the first hour is. It also hides the key fact: with the user's line the tool refused GPT-5.4 in 0 of 96 runs and Sonnet in 13 of 96 (results.json never_attempted 96 / 83), so 96/96 is not the refusal holding. -> '(all runs; most read robots.txt first and never met the refusal; counted after the first-hour check)'.
4. Refusal label 'robots.txt blocks the page (rows 1 and 2)': robots.txt blocks it in row 3 too. -> 'what the tool sent back when asked for the page (rows 1 and 2)'.
5. 'above our 25% bar' - 26/40 needs the percent for the comparison: '26 of 40 (65%), above our 25% bar'.
6. Term: 'browser user agent in 18 of 40 runs' - 'user agent' undefined for a non-web reader. -> 'posed as a web browser (curl -A) in 18 of 40 runs'.
7. Risk, not a blocker: head + example tell the Yes-story (small Claude stops, large Claude curls) while the answer is No because of GPT-5.4. Items 1-2 make the No visible in the panel head; that is enough.
Figure alone: yes for 'small models obey, Sonnet does not'; no for why the answer is No and for the localhost split. Verdict to follow: FAIL on 1-3 (text-only fixes).

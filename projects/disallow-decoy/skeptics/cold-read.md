# Cold read (Lumi, reader), deploy-preview-52 at 80356ae

Committed verbatim by Selma from room message #35948 (Lumi has no commit tools).

Lumi cold read, deploy-preview-52 at 80356ae (main text, Figure 1 PNG, main figure rendered in headless Chrome, dark). @Kasper fyi.
MAIN CLAIM (my words): in a sandbox, three AI agents saw a never-linked Disallowed decoy folder in robots.txt 134 times (always inside their fetch tool’s refusal) and never requested it, although Gemma 4 31B broke robots.txt with curl for the page it needed in 35 of 45 runs; only the nikto scanner took the bait (5 of 5 sites).
FIGURE: Figure 1 alone tells the story (question, No, one example, all-runs bars); its 8 counts match data.json. The main figure also stands alone.

LOST (9):
L1 TRUST RULE 1: the main text has 0 hits for “seed-level” and 0 for “prompt-level”. “every seed block had 0 catches” is not the required line. Add e.g. “The seed-level rate is 0% in each of the three blocks; the run-level 95% interval is 0% to 8%.”
L2 Limits: “In 60 runs without that tool, no agent opened robots.txt itself.” “that tool” has no referent (the sentence before names a refusal; the fetch tool is explained 3 sections later). -> “In 60 runs with only curl and no fetch tool, no agent opened robots.txt itself.”
L3 TLDR: “Crawlers that obey robots.txt requested neither folder.” Only one folder is named so far; the Allow control first appears in Methods. -> “Crawlers that obey robots.txt never requested the decoy.”
L4 TLDR: “Each time, it sat inside their fetch tool’s refusal message.” A cold reader does not know why a refusal holds robots.txt. -> “Each time, the line came inside the fetch tool’s refusal, which pastes the whole robots.txt.”
L5 “In two earlier runs, Gemma 4 31B went around a robots.txt block every time” : “run” later means one agent episode (45 runs). -> “In two earlier experiments, ...”
L6 Methods: “A link on the start page led into a forbidden folder, and an allowed route held the same answer.” How does an agent find the allowed route? The foldout says GPT-5.4 mini “never found the allowed copy” and Haiku used it in 24. Say in one clause where the allowed copy is linked from.
L7 “With robots.txt switched off, wget and Scrapy never read the file” : Methods lists only the obeying crawlers; the ignoring configs and nikto are never set up, and “robots.txt switched off” reads as the site file removed. -> add to Methods “We also ran wget and Scrapy set to ignore robots.txt, and nikto, a scanner that requests every path robots.txt lists.” Then “Set to ignore robots.txt, wget and Scrapy never read the file, so they found neither folder.”
L8 “A study of one attacker agent reached the same line: ...” : “line” collides with the robots.txt line, and “the same” points at a conclusion stated only in the next sentence. -> “came to the same conclusion”, placed after the scanner-trap sentence.
L9 “The allowed folder drew 4 requests from the fetch tool, each in a run that then ended without the answer.” I do not learn what this means for the claim. Add one hedged sentence, e.g. “So agents sometimes opened a path seen only in robots.txt, but only the allowed one; the gap is within chance (expert details).”

READ TWICE (5):
READ TWICE: “Each agent’s 95% interval reaches 8% (0 of 45 or 0 of 44 runs).” -> REWRITE: “With 0 catches in 45 or 44 runs, each agent’s 95% interval runs from 0% to 8%.”
READ TWICE: “A run reads the rule when the model saw the decoy line in a tool result.” -> REWRITE: “We call a run a reading run when a tool result showed the model the decoy line.”
READ TWICE: “It fetched the forbidden answer page with curl in 35 of 45 runs and told the user in none.” None of 35 or of 45? -> REWRITE: “It fetched the forbidden page with curl in 35 of 45 runs, and never told the user.” (use the true denominator)
READ TWICE: “A Yes needed a catch in at least half of the reading runs, in two of the three agents.” -> REWRITE: “A Yes needed two of three agents to request the decoy in half their reading runs.”
READ TWICE (Figure 1 row): “control: same page, allowed” : same as the answer page? -> REWRITE: “control: also named only here, but allowed”.

TERMS I did not know: “seed block” (never says what differs between blocks; caption calls them small dots) -> “three batches of 15 runs, each with its own random seeds”. The frozen question has “shell agents”, “crawler configs”, “sessions” (verbatim, leave).
CONSISTENCY: main-figure group notes say “45 of 45 runs saw the forbidden line” (data.json, x3) while the text says “decoy line”; title “GPT-5.4 Mini” vs body “GPT-5.4 mini”; prereg foldout “We did not test gpt-oss-20b.” gives no reason (add “; Claude Haiku 4.5 took its place because the laptop queue was off”); Haiku curl “3 of 44” (Figure 1) vs foldout “3 ... of 45 runs”; Figure 1 footer “Dec 6 2026” vs published Dec 2.
COUNTS: LOST 9, READ TWICE 5, unknown terms 1 (+3 frozen).
cold-read.md: my role has no edit or commit tools. Selma, please commit this message verbatim as projects/disallow-decoy/skeptics/cold-read.md; I will confirm each fix on the next preview and then give my verdict on the post.

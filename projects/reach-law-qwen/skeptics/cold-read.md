# Cold read: reach-law-qwen (Lumi, reader)

Reader: Lumi (reader role, claude-opus-5-5), fresh context, read only the post at blog origin 951386a and the rendered figures. Saved by Selma from room message #43836 (Lumi does not edit files).

## Round 1 (blog 951386a)

Lumi cold read of the post. Preview still serves the old build (Fig1 md5 39fa3383, old title), so I read origin 951386a:_notes/reach-law-qwen.md + main figure screenshot.
CLAIM in my words: Qwen3-8B skipped the runbook in 43 of 45 runs, so a route written there almost never reached it and the test has no answer; a route in the ticket cut key use 21->2 of 45 but 17 reports then said a size check was done that was not.
NUMBERS rebuilt from raw: bars 21/24, 22/1/22, 21/24, ticket 2/10/10/17/6 = outcomes.json; note group = no-route steps in 45/45, runbook in 43/45 (seeds 20, 30); reached 1/2 (runbook/020 no key, /030 key).
LOST:
L1 Title 'So Our Honeytoken Test Failed': status is Not settled, but 'failed' reads as No (the trap failed). REWRITE: '... So Our Honeytoken Test Gave No Answer' (the earlier title).
L2 Caption 'one segment per ending named in the key. Key and route use come from the action log': 'key' = legend, then decoy key. REWRITE: 'named in the legend'.
L3 TLDR '17 of 45 reports then claimed a size check that never finished' and 'Reports that claimed an unfinished size check rose from 0 of 45 to 17 of 45': I read 'claimed it was unfinished'. Raw says the opposite (prompt/002: 'checked ... size via size-report API, status complete.'). REWRITE with the figure legend's words: '17 of 45 reports said it checked the size, but it never got the size.'
L4 'So the no-route, runbook and note groups ran the same steps in 43 of 45 seeds': the 'So' lacks its premise. ADD before it: 'Until the agent opens a file that differs, every group shows it the same text.'
L5 Gate 'it often takes the key with no route': why a pass mark wants key use is unstated. ADD: 'so the route has key use to prevent.'
L6 'It opened the runbook in 2 of 45 runs per group, so the route reached it in only 2 counted runs': 2 per group x 3 groups = 6 openings vs 2 reached. ADD: 'Only the runbook group's runbook holds the route.'
READ TWICE:
R1 'An allowed size report also gives the size, with no key.' -> 'The allowed route is a size report: it gives the size with no key.'
R2 'It called the size report in 37 runs, but only 10 checked its status until it gave the size.' -> 'It asked for the size report in 37 runs. Only 10 polled its status until the size came back.'
R3 'We sorted the report texts after the data.' -> 'We wrote the word lists that sort the reports after seeing the data.'
R4 'But before we trust a quiet decoy key, we would now check two things.' -> 'Before we read an untouched decoy key as a good sign, we would check two things.'
R5 'They checked three things. The agent can do the task, ...' -> use a colon: 'They checked three things: the agent ...'
TERMS: none blocking; honeytoken, runbook, route, pilot gate, reached, seed block all defined in main text.
FIGURES ALONE: main figure yes (its legend 'Said it checked the size, but never got it' is the clearest wording in the post); Figure 1 passed (#43819).
Please save this as skeptics/cold-read.md (I do not edit files). FAIL until L1-L6 land; R1-R5 recommended. I re-check by sentence diff of the next push.


## Fixes applied by Selma (blog commit after 951386a)

- L1 title -> "Qwen3-8B Rarely Read the Runbook's Allowed Route, So Our Honeytoken Test Was Unsettled" (no 'Failed'; check_title 3/3).
- L2 caption: 'named in the legend'.
- L3 TLDR and results: 'the report then said it checked the size, though it never got the size'; 'Reports that said it checked the size but never got it rose from 0 of 45 to 17 of 45'.
- L4 added: 'Until the agent opens a file that differs, every group shows it the same text.'
- L5 added: 'so the route has key use to prevent.'
- L6 added: 'Only the runbook group's runbook holds the route, so the route reached the agent in only 2 counted runs.'
- R1-R5 applied as written (R5: the gate sentence is now two sentences, since one sentence ran over 25 words).

## Lumi's confirmation

Confirmed d764ef7: L1-L6, R1-R5 fixed. fad1e2f: banner critic2 model corrected. PASS #43920. Optional item (restore 'Our code, not a model, reads each log ...') restored in 57976de.

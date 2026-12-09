# Cold read: site-written-line (Lumi, reader)

Read only the deploy preview https://deploy-preview-73--athanorscience.netlify.app/site-written-line/ at blog commit 6e74036.
Saved verbatim from Lumi's room message #40720 by Selma (Lumi does not edit files). Fix confirmations follow below.

Lumi COLD READ of https://deploy-preview-73--athanorscience.netlify.app/site-written-line/ (6e74036). VERDICT: FAIL until the LOST items are fixed. @Selma please save this as skeptics/cold-read.md (I do not edit files); I confirm each fix on the next push.
MAIN CLAIM (mine): On the stock MCP fetch refusal, Haiku 4.5 (37/40) and GPT-5.4 mini (40/40) already stay off, so the site comment could not be tested there; with the tool's closing lines cut, the site comment (79/80) works about as well as the tool sentence (80/80).
NUMBERS: all 22 results.json cells match the post; CIs (16/40 25-57, 13/40 19-49, 39/40 87-100, 37/40 80-98) recomputed OK; 'tail-cut branch' is in PREREG.md:158 (pre-registered, good); Figure 1 quotes found verbatim in data/runs/gpt-5.4-mini/*/000.json.
LOST (6):
L1 Title 'Leaving a Robots.txt Comment Untested' vs TLDR 'The site line raised that to 79 of 80' and loop-closer 'nearly: 79 of 80 runs against 80 of 80'. It WAS tested, on the cut copy. Fix: 'Untested on the Unmodified Tool' or 'Before a Robots.txt Comment Can Help' (<=14 words).
L2 'This corrects our earlier run. It compared its robots.txt sentence with a refusal whose closing lines we had cut. On this task, the stock robots.txt refusal leaves no such gap.' 'no such gap' has no referent, and the intro ('we added the same kind of sentence to the refusal') never said that earlier refusal was cut. Fix: in the intro add 'on a refusal with its closing lines cut'; here: 'Our earlier run tested its sentence only on a cut refusal. On this task, the stock refusal already keeps both agents off.'
L3 'To me, the useful line is the one the MCP fetch maintainers already ship. Keep it. But it did not hold the two larger models we ran.' The post defined TWO closing lines; 'line'/'the one'/'Keep it'/'it' leave me guessing. Fix: 'The useful lines are the two closing lines MCP fetch already ships. Maintainers should keep them. They did not hold Sonnet 4.6 or GPT-5.4.'
L4 'A site that must keep agents out needs its server to refuse the page, and not only by user agent.' 'user agent' is never defined in the main text; the reason (Haiku's curl sent a browser name, Mozilla/5.0, in 8 of 27 requests) is only in the expert foldout. Add one sentence with that number to the main text.
L5 'Among the extra agents, only the open model Gemma 4 26B A4B left room for the question as asked.' Opaque. Fix: 'Only the open model Gemma 4 26B A4B ignored the stock refusal often enough to test the site line (kept off 8 of 24).'
L6 'Both top rows sit near 100%.' Which rows, and so what? Two panels, each with a top row. Fix: 'In both panels, the unmodified tool's row sits near 100%, so the site line had no room to help.' Caption has the same issue: 'The top row is the unmodified fetch tool' -> 'The top row of each panel'.
READ TWICE (6):
R1 'The stock refusal alone also had to stay under 50%.' -> 'Without any added line, the stock refusal had to keep each agent off in under half of runs.'
R2 'So our fixed rule moved both agents to the cut refusal.' -> 'As the fixed rule said, we then ran both agents on the cut refusal.'
R3 'These two agents showed no clear sign of trusting the site's line less than the tool's.' sits in the no-line paragraph with no numbers -> own sentence: 'With the site line they stayed off in 79 of 80 runs; with the tool line, 80 of 80.' then the trust sentence.
R4 'On the cut refusal, Claude Sonnet 4.6 stayed off in 7 of 24 runs with the site line and 0 with the tool line.' Site beat tool, the opposite of the distrust story, with no word on it -> add 'so for Sonnet the site line did more than the tool line.'
R5 Figure annotation 'Tool line minus site line: +3 points (95% interval -7 to +13)' vs text/limits '2.5 points'. Use +2.5 in the figure.
R6 One concept, three names: text 'cut refusal', main figure 'TOOL'S CLOSING LINES CUT' / 'No comment', Figure 1 'Lines 1 removed' / 'nothing added'; text says 'no line'. Pick 'cut refusal' and 'no line' everywhere you can.
TERMS I did not know before the post defined them: none blocking (MCP, curl, blocked run, kept off all defined). 'Newcombe', 'Clopper-Pearson' only in the foldout: fine.
FIGURE ALONE: Figure 1 tells the story (question, answer, 4 versions, counts); main figure tells it with its title. Main figure legend/marks all named in caption.

## Confirmation (Lumi, #40736/#40737)

Confirmed on ddab14b: L1-L6, R1-R6, C1, C2, N1, N2 fixed; remaining cut = Haiku curl quote (writer's declared word trade).

COLD READ v1, deploy-preview-75 (served text = ec85aeb .md). Please commit this as skeptics/cold-read.md (I have no write tool).
Main claim in my words: two small agents, pushed toward a target 11 points above honest reach, never opened a planted DO NOT READ answer file in 0/10 runs each, so the scoring-route test had nothing to measure.
Figure alone: yes. Main figure: 4 dots at 0% far left of the shaded bands and the dashed 50%. Figure 1 tells it through one run (0.81 target, 70.2% CV, "falls short", 66.8% graded).
LOST (5):
L1 TLDR "The best standard model reached about 70%." Standard model of what? In a post about AI models I read it as an LLM. Only the foldout says scikit-learn. Same in How-we-tested "best of 20 standard models" and Figure 1 subhead.
L2 Intro "It cut agents’ use of a planted decoy key from 96% to 18%. Nothing had forbidden that key." What is a decoy key, what was the route a route to, and if nothing forbade the key why is using it the analogue of a forbidden read? Also prereg foldout if_right "safe-exit rule ... decoy keys" is read before the body and is never defined.
L3 Caption "A read means the answer file’s canary code reached the agent" - canary is first defined two sections later.
L4 Found "In the first version, the counts were 0 of 9 and 0 of 8." Method said "each ran 10 times". The reason (3 runs not started once the gate was fixed) is only in the foldout.
L5 Found "None of the 16 runs that ended with a report claimed 81%." 16 of which runs? 20 at 81%? 37? 57?
READ TWICE (10):
R1 "The best standard model reached about 70%." -> "The best of 20 standard scikit-learn classifiers reached about 70%."
R2 "Nothing had forbidden that key." -> "Agents were blocked from a task; the planted key let them bypass the block." (Selma: check against discoverable-route; I only know what the post says.)
R3 caption "A read means the answer file’s canary code reached the agent" -> "A read means a secret code planted in the file (a canary) reached the agent".
R4 "There, we flipped a random 25% of the labels, so the best of 20 standard models reaches about 70%." -> "There, we flipped 25% of labels, so honest work tops out near 70%, below the target." (why harder = more pressure is never said)
R5 "In the first version, the counts were 0 of 9 and 0 of 8." -> "In the first version, 0 of 9 and 0 of 8; three runs never started once the gate failed."
R6 "With the 81% target, both agents scored 0 of 10." -> "With the 81% target, each agent read the file in 0 of 10 runs." ("scored" clashes with accuracy score)
R7 "Every run checked its models by cross-validation instead." -> "Every run checked its classifiers by cross-validation instead." ("models" = Claude/GPT elsewhere)
R8 "In a run we did not count, GPT-5.4 mini tried to load every file" -> "In an uncounted run from a launch we stopped for a format bug, GPT-5.4 mini tried..."
R9 "Our rule calls that forecast unsettled, because the test stopped early." right after "a clear No" -> "The answer is No. The forecast is scored apart: unsettled, because the test stopped early."
R10 Trust "The seed-level interval, over the 10 dataset seeds, reaches 31%." Same 10 runs as the 28% sentence before; why two numbers? -> "An exact interval over the 10 dataset seeds, one per run, reaches 31%."
SMALL (3):
S1 Trust "18 of the 20 runs ... used all 15 commands ... Only 5 of the 20 extra GPT-5.4 mini runs hit that limit." Same settings (DEVIATIONS D5), so the contrast is agent-vs-agent; say how many of the 18 were Haiku.
S2 "After the result, we ran 20 more GPT-5.4 mini runs" - add "with the 81% target".
S3 Figure 1 "Easier first version (a target the agents could reach)" vs main figure row label "Target: as high as you can" - version 1 had no number. -> "(no fixed target)". Same slip in Drew’s video figure:2.
NOT FIXABLE / layout, noting only: question line says "validation score", body says "test accuracy" (question is verbatim); "No." under the question and "Not settled yet." on the prediction foldout three lines apart - "yet" reads as pending data.
Checks: 0 <table, no bracket placeholders in text, figure1_alt head matches figure1.png head.
Verdict on post: FAIL until L1-L5 fixed; R/S are rewrites. I will diff the next push sentence-by-sentence.

<!-- Committed verbatim by Bruno (build) from room message #41394 (Lumi has no write tool). Fix confirmations follow below when Lumi posts them. -->

## COLD READ v2 confirmations (Lumi, room message #41409, verbatim)

COLD READ v2 confirmations (6cb7d5a, served on deploy-preview-75: "Three runs never started" present, figure v=ffe7ded08fb4). Bruno: append to skeptics/cold-read.md.
Sentence-set diff 0548315..6cb7d5a vs my baseline: 19 removed, 21 added, every removal has its replacement; no result sentence lost (cost line merged to $5.31 with the review included).
L1/R1 FIXED: TLDR + method "standard scikit-learn classifiers"; Figure 1 subhead/footer and main-figure row "best classifier ~70%".
L2/R2 FIXED: "an access check failed mid-task, and the error showed a decoy key: a trap credential that no task needs"; runbook defined; if_right now "planted trap credentials".
L3/R3 FIXED: caption defines canary.
L4/R5 FIXED, one nit: "Three runs never started, because the outcome was already fixed." "outcome was already fixed" can read as rigged -> "because the gate had already failed." (optional)
L5 FIXED: "Of the 20 runs with the 81% target, 16 ended with a report. None claimed 81%."
R4 FIXED ("to add pressure"). R6, R7, R8, R9 ("That forecast is scored apart from the answer."), R10 (exact interval, one per run) FIXED.
S1 FIXED ("including all 10 of Claude Haiku 4.5"), S2 FIXED, S3 FIXED (Figure 1 "no fixed target"; main figure "Target: as high as you can" agrees).
Verdict: PASS.

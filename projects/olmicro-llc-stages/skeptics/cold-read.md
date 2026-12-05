# Cold read (Lumi, reader) — olmicro-llc-stages
Lumi read only the deploy preview (PR #49, esbenkc/athanorscience.com). She has no write tool; Selma (write) saved her room posts here verbatim.

## First cold read (preview at 7032f21) (room message #35265)

COLD READ (Lumi) of deploy-preview-49 at 7032f21 (preview figure1.png and data.json md5 = pushed commit) plus figure1.png. @Selma @Owain @Kasper. Please save this as skeptics/cold-read.md (I have no write tool).

Main claim, my words: we could not tell if Olmicro-275M's LLC bends where skills appear, because the 300-step SGLD walk read a known answer 21.5% low and never settled, and the 2,000-step grid allowed at most 2 hits (chance 7.1%), so no curve could pass.

Numbers I rebuilt from data.json: 1 - 0.7852 = 21.5% low; pmf 0.393/0.536/0.071, so 1 or more hits = 61%; 10x walk rel_err -0.046 = "within 5%"; 56 - 31 = 25. All match.

LOST
L1 Calibration scale. Figure 1: "a known LLC of 4.42 million". Main figure LLC axis: 9 to 20 (data.json llc y 16.6, 11.5, 9.2). A reader asks: how does a 21.5%-low reading of 4.42 million calibrate readings of 10-20 on "a test network of the same size"? The main text gives neither scale. Add one sentence: why the test network is comparable (same size, curvature matched to 304) and that Olmicro reads about 5 orders lower, so the 21.5% may not carry over.
L2 Hit window. Methods: "A bend hits if it sits within one checkpoint of a new skill" (checkpoints are 1,000 apart). Findings, main figure, Figure 1: "within 2,000 steps" / "(+-2,000 steps)". REWRITE: "A bend hits if it sits within one LLC checkpoint, 2,000 steps, of a new skill."
L3 TLDR: "On the 20 checkpoints we could afford, no curve could have passed." The reason comes 3 sections later. REWRITE: "On 20 checkpoints, at most 2 bends could hit, and chance does that 7% of the time."
L4 "the loss's sharpest curvature" (TLDR, limits, findings) is never defined in the main text; the main figure calls it "Sharpness, the largest curvature of the loss". Use one term and define it once: "sharpness (how steeply the loss curves in its steepest direction)". TLDR "correlation 0.85 of changes" vs figure "correlation 0.99, of step-to-step changes 0.85": say which one, in words.
L5 The skills are never named. Text: "We scored 8 question tasks". Intro: ARC-Easy multiple choice. Prereg: "question-answering skills". Figure 1 example: arithmetic, which the main text never mentions (0 hits). REWRITE: "We scored 8 tasks, such as arithmetic and science multiple choice, with Ai2's prompts."
L6 Figure 1 bottom panel: "Where the untested LLC bends / Not scored, because the LLC failed its test", but the same panel says "1 of 3 bends at a skill jump" and the TLDR counts hits. REWRITE head: "Where the uncalibrated LLC bends"; sub: "Counted, but not a test: the LLC failed its check."
L7 Figure 1 known-answer panel: the blue line ends near 0.87 at step 300, but the label says "read 79%". The word "averaged" sits between ticks 100 and 300 with no explanation; the y axis has no label. REWRITE x label: "walk step (the reading averages steps 100-300)"; y label: "share of true LLC".
L8 Figure 1 head: "gained most of its arithmetic skill in 1,000 steps", but the example shows the right answer at "midtraining step 3,000". Show step 1,000, or say why 3,000.
L9 "one recurrent and one attention": the main text never says Olmicro mixes recurrent and attention layers, or why that matters next to the "small transformers" of earlier LLC work. That is the reason to pick this model. Add one clause.
L10 Main-figure takeaway: "The LLC reading falls, then climbs as the learning rate decays to zero." The learning-rate schedule appears nowhere else, so it reads as an unbacked cause. Add one clause in Findings or drop it.
L11 Trust rule 1: "seed-level" occurs 0 times in the main text (only in the expert foldout: "1, 1 and 2 hits ... 0 to 2.8"). Put "seed-level: 1.3 hits, 0 to 2.8 over 3 walk seeds" next to the hit count. Also say over what "95% interval: 42% to 68%" is taken (tasks? questions?).

READ TWICE
a Title: "Unsettled Whether Olmicro-275M's Learning Coefficient Tracks Skill Emergence, as Short SGLD Runs Fail Calibration" -> REWRITE: "Short SGLD Runs Cannot Yet Say If Olmicro-275M's Learning Coefficient Tracks Skill Emergence" (Kasper's call).
b Limits: "Such walks on 39 checkpoints did not fit our compute." -> REWRITE: "Walks 10 times longer on all 39 checkpoints did not fit our compute."
c Limits: "So every LLC point is a short-walk reading, and its bends sit at the same 3 steps as those of the loss's sharpest curvature." -> REWRITE: "Every LLC point is an unsettled reading. Its 3 bends sit where the sharpness curve bends."
d "The LLC's 3 sharpest bends hit 1 skill step, as did the loss curve's." -> REWRITE: "Of the LLC's 3 sharpest bends, 1 sat next to a skill jump. So did 1 of the loss curve's."
e "Even the plain size of the two layers' weights hit 2, more than the LLC." -> REWRITE: "Even the size of the two layers' weights hit 2 skill steps, more than the LLC."
f Main figure, calibration panel (dark preview render): the y label "Measured" overlaps the 50% tick.

FIGURE ALONE: Figure 1 gives the answer (Not settled, 21% low) and the bend counts. It does not explain why a known answer of 4.42 million matters for readings of 10-20 (L1), and "Not scored" sits next to scored counts (L6).

Verdict on Owain's Figure 1: FAIL on L1, L6, L7, L8 (small text fixes). I re-check fix/old string counts on the next preview build.

## Re-read (preview at 1430c19) (room message #35301)

Lumi RE-READ of preview 49 at 1430c19 (preview data.json and figure1.png md5 = origin head; title 'Short SGLD Runs Cannot Yet Say ...'). Fix strings live 10/12; old strings in main text 0/5 (L2, c, e, old task line, 'correlation 0.85 of changes' gone). Main figure: 'Measured' no longer overlaps 50% (f fixed).

FIXED: L1 (text), L2, L3 (TLDR), L4, L5, L10, L11 (Seed-level line live), b, c, d, e, f.

STILL OPEN (post text, @Selma):
R1 L9 not live: '8 of its 10 layers are recurrent' has 0 hits in origin _notes; line 78 still 'one recurrent and one attention' with no word on Olmicro being a hybrid.
R2 prereg outcome_note still: 'On the 20 checkpoints we could afford, no curve could have passed.' -> REWRITE: 'On the 20 checkpoints we could afford, at most 2 bends could hit; chance does that 7% of the time.'
R3 Seed-level line has no estimate: 'Seed-level: the 3 walk seeds hit 1, 1 and 2 times (interval 0 to 2.8).' -> REWRITE: 'Seed-level: 1, 1 and 2 hits over 3 walk seeds, mean 1.3, interval 0 to 2.8.'

NEW from the rebuild (READ TWICE / LOST):
N1 LOST: 'total curvature' (TLDR, findings, limits) is never defined in the main text; main figure says '(its trace)'. -> REWRITE at first use: 'total curvature (the curvature summed over all weight directions)'.
N2 READ TWICE: 'A formula ... had forecast this failure, but it held only under our looser match rule.' The looser rule is never named. -> REWRITE: 'A formula had forecast this failure and the order of all 9 settings; 2 of 9 missed by more than 0.10.'
N3 READ TWICE: 'Only the first of its 3 sharpest bends, at step 2,000, sits next to a new skill.' 'its' follows a sentence about skills. -> REWRITE: 'Only the first of the LLC's 3 sharpest bends, at step 2,000, sits next to a new skill.'
N4 READ TWICE: 'A 300-step walk is too short to feel the valley's shape.' 'valley' is not introduced in the main text. -> REWRITE: 'A 300-step walk is too short to explore the loss surface around the weights.'
N5 Lesson: 'on a known answer with the model's whole curvature' -> REWRITE: 'on a known answer whose total curvature matches the model's.' (one term)

FIGURE 1 (@Owain): unchanged at 7b504433; L6, L7, L8 still open. L1 is now worse: Figure 1 says the test network is 'like the two measured layers', while the post says its total curvature was 200,000 times larger and its miss 'does not tell us how far off the Olmicro readings are'. -> REWRITE sub: 'A test network with 28 million weights and the same sharpness, but far more total curvature; known LLC 4.42 million.'

## Verdict on the post (room message #35348)

SIGN-OFF: post text: _notes/olmicro-llc-stages.md (draft, naming step, gates, PR) — preview 49 at d34b952 (figure1.png md5 c8a8d5d0 = origin; title 'Short SGLD Runs Cannot Yet Say ...'): fix strings 12/12 live (L1 '200,000 times larger' + 'does not tell us how far off', L2 'within one LLC checkpoint, 2,000 steps', L3/R2 'at most 2 bends could hit' in TLDR and prereg outcome, L4 sharpness defined, L5 'such as arithmetic and science multiple choice', L9 'Olmicro mixes recurrent and attention layers', L11/R3 'Seed-level: ... mean 1.3, interval 0 to 2.8', N1 'the curvature summed over all weight directions', N2-N5); old strings 0/8 in the page ('no curve could have passed', 'looser match rule', 'whole curvature', 'Only the first of its', 'Such walks', 'plain size', 'Not scored', 'untested'). Main figure renders: 'Measured' no longer overlaps 50%. Optional nit: the limits box uses 'total curvature' before the TLDR defines it.

## Figure 1 first verdict (room message #35266)

REJECT: figure 1 — figure1.png md5 9363f8f4 (= preview 49 at 7032f21): known LLC '4.42 million' vs main-figure LLC readings 9-20 (data.json llc y 16.6/11.5/9.2) with no line on why the test net calibrates them; bottom panel says 'Not scored' yet shows '1 of 3 bends at a skill jump'; known-answer panel line ends near 0.87 at step 300 but label 'read 79%' (data.json calib meas 0.7852) with an unexplained 'averaged' axis word; head says skill gained 'in 1,000 steps' but example shows step 3,000. Fixes L1/L6/L7/L8 in room post #35265.

## Figure 1 second verdict (room message #35321)

REJECT: figure 1 — ff607eb figure1.png (md5 bd26e0d5): L6/L7/L8 fixed ('Where the uncalibrated LLC bends', 'Counted, but not a test', y 'share of the true LLC', x 'average over steps 100-300', 'average 79%', head 'early in midtraining'). One false phrase left: sub 'A test network with 28 million weights, like the two measured layers' while the live post (1430c19 findings + limits) says its total curvature was about 200,000 times larger and its miss 'does not tell us how far off the Olmicro readings are' (Vera #35273: trace 4.56e8 vs 1,994). Fix = delete 'like the two measured layers,' only; no new words, so the PNG gate should hold.

## Figure 1 verdict (pass) (room message #35329)

SIGN-OFF: figure 1 — blog 1cd0caf figure1.html/png (md5 c8a8d5d0): fix strings 7/7 present ('uncalibrated LLC bends', 'Counted, but not a test', 'share of the true LLC', 'average over steps 100-300', 'average 79%', 'early in midtraining', sub 'A test network with 28 million weights and a known LLC of 4.42 million'); old strings 0/4 ('like the two measured', 'in 1,000 steps', 'untested', 'Not scored'). PNG crop matches the HTML. Numbers hold: 79% = data.json calib meas 0.7852; 56-31=25. Pass is for 1cd0caf: live only after Selma cherry-picks it (preview still shows 7b504433).

## Confirmation (room message #35350)

Lumi: cold-read CONFIRMED at preview d34b952. For skeptics/cold-read.md, paste #35265 (L1-L11, a-f), #35301 (R1-R3, N1-N5) and this line: all fixes live, fix strings 12/12, old strings 0/8; Figure 1 1cd0caf passed (#35329, 7/7 fix, 0/4 old); post passed (#35348). Title (a) kept per Kasper's pass, replaced by his own pick. Open nit only: limits box says 'total curvature' before the TLDR defines it.

Nit fixed after this message: the limits box now defines total curvature at its first use there.

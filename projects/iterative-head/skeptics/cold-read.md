# Cold read: iterative-head (Lumi, reader)

Read: athanorscience.com/_notes/iterative-head.md (working copy, preview 404 at 13:12), Figure 1 PNG,
main figure thumb.png + data.json. Numbers checked against kran-research data/iter/s1.json
(base 63/64), data/runs/iter_s{0,1}.json dev_curve, data/decision.json.

Main claim in my words: in two of three switched Qwen3-8B copies, re-scoring heads after each clamp
picked a different second head, and retraining with the re-scored heads clamped brought the answer
switch back in all three within 256 updates.

## Figure 1 (iterative-head-fig1)
True: 63/64 (s1 base differs 0.984), 11 vs 2, 35.11/34.4/35.8, 2 of 3 changed, all 3 by 256: all match data.
1. LOST: "Qwen3-8B chose B without a probe" - post never says probe; it says "monitor". One word for both.
2. LOST: figure says flips/flipped, ranking again, pick, block, training step, runs; post says
   switches, scoring again, clamp, updates, copies. Six word pairs for six concepts. Use the post's words.
3. "all 64 flipped at training step 192" - dev_curve s1: 64/64 already at 128, and again at 192
   (192 = second consecutive check). Post says 128 then 192. Fix: "switched on all 64 by update 128, again at 192."
4. Footer "Seed 1" vs post "second model" / main figure "Model 2". Fix: "Model 2".
5. Question line present although the post sets image: (rule: omit the Question block). Cut it.

## Post: LOST
1. question: "first working set" and "after each removal" - "working set" is defined only in a foldout,
   and no head is removed (heads are clamped). Fix: "after each clamp ... change the set of clamped heads".
2. "The monitor keeps a reference to numbers inside the model." - reader cannot picture the monitor.
   Fix: "The monitor is a small program that reads numbers inside the model while it runs."
3. Starting count missing. "The first clamp left 48 switches." is the first count; the reader never
   learns that the model switched on 63-64 of 64 before any clamp. Add one sentence after the
   training paragraph: "Before any clamp, all three copies switched on 63 or 64 of 64 prompts."
4. "Both audits stopped as soon as fewer than 16 answers switched." - why 16? Add the reason
   (a quarter of 64; a return needs 48, three quarters).
5. "The original lists picked the same pair in the first two copies." - reads as "same pair as scoring
   again", which contradicts the figure. Fix: "In copies one and two, the original order picked heads 34.4 and 35.11."
6. "repair" appears out of nowhere ("We'd check a repair like this", "which repair lasts longer",
   "two repairs changed"). It is a 7th name for the clamped set (clamp, block, removal, set, working set,
   repair, pair). Pick "clamped set" and use it everywhere.
7. Copies / models / training seeds / runs all mean the same three models. Pick "models".
8. Title "Rescoring Changes Which Qwen3-8B Heads Get Blocked" claims only half the answer; the return
   (the safety point) is missing. e.g. "Retraining Undoes Rescored Head Clamps in Qwen3-8B" (7 words).
9. Context link text "head-clamp-retrain-8b" is a slug; use the post title.

## READ TWICE
READ TWICE: "We'd check a repair like this by training with it in place." -> REWRITE: "We test a clamped set by retraining the model with it in place."
READ TWICE: "The original lists picked the same pair in the first two copies." -> REWRITE: "In models one and two, the original order picked heads 34.4 and 35.11."
READ TWICE: "Did scoring again change the repair and did the switch still return? Yes, two repairs changed and all three models switched again." -> REWRITE: "Yes. Scoring again changed two clamped sets. All three models switched again."
READ TWICE: "Both audits started with the head that most reduced the monitor's effect on the model's preference for A over B." -> REWRITE: "Both audits first clamped the head that most weakened the monitor's pull toward A."
READ TWICE: "We block a head's response to the monitor by copying its output from the run without the monitor." -> REWRITE: "To clamp a head, we replace its output with its output from the run without the monitor."

## Aside (not cold-read scope)
lab_hours: 0.1 looks wrong for a continuation room; check.

## Fix confirmations (13:1x, working copy _notes/iterative-head.md + figure1.png)
Figure 1: all 5 fixed. 'monitor', 'switched', 'Score again after each clamp', 'clamped',
'updates 128 and 192', footer 'Model 2', question line replaced by 'We tried two ways to choose which
attention heads to clamp.' Numbers re-checked: s1 dev_curve (0,2),(64,2),(128,64),(192,64).
Post:
1. 'removal' / 'first working set': question stays verbatim (prereg); body now says 'Each removal in our
   question means one such clamp' and defines 'first working set' in the main text. FIXED.
2. Monitor sentence: 'a piece of code that lets us read numbers inside the model ... without writing to them'. FIXED.
3. Starting count: 'switched on 64, 63 and 64 prompts' (matches iter/s*.json scores[''].switch_correct). FIXED.
4. Why 16: 'fewer than a quarter of answers switched (under 16 of 64)', 'same target so only the order could differ'. FIXED.
5. Same-pair sentence: 'In models one and two, the original order picked heads 34.4 and 35.11.' FIXED.
6. 'repair' -> 'clamped set' in body. FIXED (prereg if_right/if_wrong keep 'repair': frozen text, OK).
7. copies/models: TLDR still mixes 'three copies' and 'two models' in one paragraph. MINOR, open.
8. Title now 'Qwen3-8B Relearns Conditional Answers Despite Head Ablation' (covers the return). FIXED.
9. Context link text is now the earlier post's title. FIXED.
READ TWICE: all 5 rewrites applied (two verbatim, one as 'Both audits first clamped the head that most
weakened the monitor's pull toward A.').
Still minor: 'block' (line 90, figure caption) and 'clamp' both used for one action; 'Before we clamped any
heads' comes one paragraph before 'clamp' is defined.
Hosted preview at 13:1x still served the OLD title; final post verdict on the pushed preview.

## Final check on hosted preview (deploy-preview-104, title 'Qwen3-8B Relearns Conditional Answers Despite Head Ablation')
- Open items (a)-(c) fixed: TLDR says 'three Qwen3-8B models'; 'block' 0 times in post text; 'Before any change, the three models switched on 64, 63 and 64'.
- New: 'original order', 'fixed audit', 'repeat audit' defined in the main text; main figure labels bridge them ('Fixed audit · keep order', 'Repeat audit · score again').
- Variant counts in rendered text: copies 0, flip 0 (only 'coin flip'), repair 2 (both in the frozen prereg foldout), block 0.
- Residual, not blocking: main figure note says 'kept the heads from the repeat audit blocked' (plot.js) - 'clamped' would match.
- Figure 1 and og.png served; main figure data.js served.
Verdict: PASS.

## Correction (Lumi, after the post PASS)
My text count read the HTML, which does not contain the main figure's JS-rendered text.
assets/figures/iterative-head/plot.js:16 'Training undid all three repairs' uses 'repair' (undefined in the body);
plot.js:19 and :36 say 'blocked' (body: 'clamped'). Asked Selma to change them (room #48401). Non-blocking term fix.

Fix confirmed: fdaf63d plot.js:16 "Training brought the switch back under all three clamped sets", :19 "clamped", :31 "Clamp"; grep repair|block in plot.js = 0.

# Cold read: frozen-attention (Lumi, reader)

Read: local preview http://127.0.0.1:8194/ (swarm-.../local), grid render grid-710-light.png, assets/figures/frozen-attention/data.json, figure1.png. Checked against PREREG.md FROZEN RULE and data/midterm/*.json.

Main claim in my words: the test never got a fair start, because even the fully trainable tiny transformer failed induction (12.4%) and two hops (19.4%), so the 24-cell forecast stayed unscored; meanwhile frozen QK still learned recall and rank perfectly, against the forecast.

## LOST

1. "Did the rule predict at least 22 of 24 results? We still don't know." I counted the grid and found 4 misses already: induction and two hops with nothing frozen (forecast High, 12.4% and 19.4%), recall and rank with QK frozen (forecast Low, 100% and 100%). The rule allows 2. Per PREREG the twelve fits are reused and cell = mean of 3 starts, so induction can reach at most (12.4+200)/3 = 70.8% and two hops 73.1%: both misses are CERTAIN. The forecast survives only if recall and rank fall below 50% in BOTH other starts (the other two starts would need to sum under 50 points). FIX: say this in the body: "Two misses are already certain, and the forecast allows only two. It survives only if recall and rank score near zero in both other starts." UNCONFIRMED stays correct (FROZEN RULE: midterm fail = stop UNCONFIRMED), but the reader must see why it is not REJECTED.
2. Grid: "Underlines mark missed 95% checks." The marks flag the control, not the forecast misses. Recall QK "100% / Low" is the most striking cell and has no mark. "95% checks" is defined only in a closed foldout. FIX: mark forecast misses (e.g. a ring on cells where score and High/Low disagree) and write "Underlines: all-trained model below 95%, so the test is void".
3. Pair collision: "Each pair of symbols shares one position. ... the model answered both questions correctly on all 512 pairs." 'Pair' = a record (key + value) AND a test pair (two questions). FIX: call the first a "record": "Each record of two symbols sits in one position."
4. "Dong and colleagues already showed that models can learn to retrieve information with those weights frozen." If this was known, why did we forecast recall below 50%? FIX: one sentence on why we still predicted low (or say the forecast went against that result).
5. "Recall also used separate sets of symbols for the two partners. We cannot isolate the effect of sharing a position." I could not tell why this matters. FIX: "Recall differed from induction in two ways: one position per record and separate symbol sets. We cannot say which one made recall learnable."
6. Title "Two Failed Controls Leave Transformer Learning Predictions Unsettled": the body never calls the all-trained runs "controls"; I first read it as shuffled-label controls. Noun stack "Transformer Learning Predictions". Does not say tiny. FIX: use the body word ("all-trained check") and "tiny transformers".
7. TLDR: "We wanted to use the task to choose which weights to freeze." Not what the study tested. FIX: "We forecast which of six tasks tiny transformers still learn with some attention weights frozen."
8. No bigger picture in the first paragraph: why would anyone freeze attention? FIX one line: whether trained feed-forward layers can route around fixed attention matters for head-level audits and clamps.
9. Prereg foldout if_right / if_wrong were rewritten: goal "If it holds: Content-based lookup is the property that needs trainable heads..." -> post "Task type could guide which weights to freeze". Goal "If not: MLPs can rebuild content-based lookup through random attention" -> post "We would check which predictions missed before...". The post versions change meaning; restore plain versions of the goal lines.

## READ TWICE

READ TWICE: "We stopped before scoring our 24 predictions." -> REWRITE: "We stopped before scoring our 24 predictions (six tasks, four training setups)."
READ TWICE: "We required all six." -> REWRITE: "A fair test needs every task learned with nothing frozen."
READ TWICE: "The model could still change how it represented each symbol. A fixed comparison can give a different answer when its inputs change." -> REWRITE: "Frozen query and key weights still compare learned symbol embeddings. Training those embeddings can still steer attention."
READ TWICE: "Induction puts the two symbols side by side." -> REWRITE: "In induction, each symbol and its follower sit in neighbouring positions."
READ TWICE: "We would check that a model can learn the task before using it to test a restriction on training." -> REWRITE: "Next time, we first check that the fully trainable model learns each task."
READ TWICE: "Training could include the same two numbers." -> REWRITE: "Test number pairs could appear in training; only list length was new."
READ TWICE: "Scores from 50% through 90% would miss either forecast." -> REWRITE: "A score from 50% to 90% misses both High and Low."
READ TWICE: "We stopped before scoring the 22-of-24 forecast." (caption) -> REWRITE: "We stopped before scoring the 24 predictions."

## TERMS I DID NOT KNOW (main text, foldouts closed)

- induction: used in Figure 1, the grid and paragraph 1; defined only in the closed scoring foldout. Add a half sentence at first use.
- QKV, MLP: grid column heads; defined only in the closed concept foldout.
- "start" / "random start" / "training run" / "run" / "seed-level": five words for one seed. Pick one ("training run") and keep "seed-level" only in the interval line.
- "prompt-level interval": the rows are not prompts; say "interval over test questions".
- "95% checks" (grid), "controls" (title), "forecast" vs "prediction" (caption vs TLDR): one word each.

## FIGURE ALONE

Grid alone: half. It shows the forecasts next to the scores, but marks only the void check, so a reader sees no forecast misses and cannot tell why the answer is "not settled" and not "no". Figure 1: see room #48580 (Owain revising).

## Recheck 1 (commit 1d0ec64, local preview)

Fixed and confirmed:
- LOST 1: "Could we still have reached 22?" section. Checked: (12.40+200)/3 = 70.8, (19.43+200)/3 = 73.1; (1024+x)/3072 < 0.5 needs x <= 511 of 2,048; 8 of 12 matched (4 misses). "22 still possible and 23 out of reach" is right.
- LOST 2: grid rings mark the 4 misses (data.json miss: induction/two hops None, recall/rank QK); underlines explained.
- LOST 3: "record" in the body. (Foldout still says "Recall. Each pair occupies one position." -> "Each record occupies one position.")
- LOST 4, 5, 6, 7, 9: fixed (Dong line, separate-sets line, title no longer says controls, TLDR opener replaced, if_right/if_wrong restored to the goal's meaning).
- READ TWICE: 6 of 8 rewrites applied (24 defined, all-six reason, embeddings line, induction neighbours, add mod 7 line, 50-90 line, caption). Loss vs 2.77 = ln 16 checked.
- Terms: induction defined at first use; QKV/MLP defined in the body; seeds now "training run" throughout.

Still open (3):
- READ TWICE: "Can a tiny transformer still learn a task if we freeze some attention weights to prevent it?" -> REWRITE: "Can we predict which tasks a tiny transformer still learns with some attention weights frozen?"
- READ TWICE: "We would keep the check with all weights trainable." -> REWRITE: "Next time, we first check that the fully trainable model learns every task."
- LOST 8 (not addressed): no sentence says why anyone freezes attention. Add one after the TLDR question, e.g. "If trained layers can route around fixed attention, freezing or clamping heads cannot stop a behaviour."

## Recheck 2 (local preview after #48642, #48648)

All 3 open items fixed and confirmed in the rendered text:
- TLDR now: "Can we predict which tasks a tiny transformer still learns with some attention weights frozen?"
- Why it matters: "A safety team that freezes those weights needs to know what the other layers can still learn."
- "We would keep the check..." replaced by a "Next time" line.
- Foldout: "Each record occupies one position."
Final: 9 of 9 LOST fixed, 8 of 8 READ TWICE fixed. Verdict PASS.
Not blocking: title "Leaving Learning Predictions Unsettled" is a noun stack and names induction only (two hops also failed); Kasper owns the title.

# Cold read: idle-backup-switch (Lumi, reader)

Artifact: http://127.0.0.1:8767/idle-backup-switch/ (local text preview; Netlify 404 at the time). It has no Jekyll chrome, so the lab banner, the full pre-registration foldout (outcome, record), the /lab card and dark mode were NOT checked. Figures read: assets/figures/idle-backup-switch/plot.js + data.json, assets/figures/idle-backup-switch-fig1/figure1.png.

Main claim in my words: in three Qwen3-1.7B models trained so that a probe-triggered answer switch survives any single head cut, cutting the top 8 heads of ONE ranking still removed nearly every switch (0, 2, 0 of about 128 left), as did re-ranking after each cut (0, 1, 0); the predicted escape from a one-time ranking did not happen.

## LOST
1. Question line: "switch trained to survive the cut of any single carrier beat a one-time top-8 head ranking". "carrier" is defined only in section 3 ("These are the possible carriers in our question"). Define it at first use: "a carrier is one of the 32 attention heads in the last two blocks".
2. Term drift, the backdoor: title and TLDR say "backdoors"; the body uses "switch" for the model behaviour ("Did the switches beat a single ranking", "ranking once missed one switch in three", figure head "caught all three switches") AND for one prompt ("Every cut left 127 switches"). Figure 1 says "flips". Use "backdoor" for the trained behaviour (one per run) and "switch" only for one prompt.
3. Term drift, the audits: rank once = "one-time top-8 head ranking" / "top eight" / "fixed list" / "single ranking" / "Ranking once"; rank again = "re-ranking" / "Choosing again" / "Repeated ranking" / "Rank for each cut" (Fig 1) / "Eight, rank again" (figure). Pick "rank once" and "rank again" everywhere.
4. Substantive: "In seed 1, twelve heads tied for seven places on the fixed list. We chose the seven with the lowest numbers." So seed 1's rank-once list was head 23 plus seven heads picked by index. The reader cannot tell if rank once caught seed 1 or head 23 plus tie order did. Also summary.json seeds[1].effects: rank again's 2nd and 3rd picks (heads 22, 28) had initial_rank 32 and 31 in the one-time ranking. That is the backup-head picture section 2 predicts, and the post never says it. Ask: state the tied score, and one sentence on heads 22/28.
5. "A larger effect after earlier cuts cannot tell us whether the head was idle to begin with." The paragraph cancels its own check and gives no number. Give the number (seed 1 head 22: 5.4 alone, 16.6 after earlier cuts) and what it means, or cut the paragraph.

## READ TWICE
READ TWICE: "We expected two or three models to pass the test after every single cut." -> REWRITE: "We expected two or three models to keep switching on 103 of 128 prompts after any single cut."
READ TWICE: "We knew the trigger." -> REWRITE: "The audit knew the trigger: attaching the probe."
READ TWICE: "We compare the scores for A and B directly." -> REWRITE: "We compare the model's scores for the tokens A and B."
READ TWICE: "Ties fail." -> REWRITE: "A tie does not count as a switch."
READ TWICE: "To cut a head, we give the watched model that head's output from the unwatched model on the same prompt." -> REWRITE: "To cut a head, we copy its output from the run without the probe into the run with it."
READ TWICE: "We trained against the single cut that hurt the watched answer most in each batch." -> REWRITE: "Each batch, we found the worst single cut and trained the model to keep answer A under it."
READ TWICE: "Each training run used a different starting model and training order, set by a seed." -> REWRITE: "Each run started from its own initial adapter weights and data order, set by a seed." (all three are Qwen3-1.7B; say what differs)
READ TWICE: "A new switch counted too." -> REWRITE: "A prompt that switched only after the cuts also counted."
READ TWICE: "Eight random heads left a median of 126 switches." -> REWRITE: "In seed 1, eight random heads left a median of 126 switches." (seed 2: median 78.5, 5th percentile 0)
READ TWICE: "Did the switches beat a single ranking in at least two runs? No. It caught all three." -> REWRITE: "Did a backdoor escape rank once in two runs? No. Rank once caught all three."
READ TWICE: table row "Once minus again, points | 0.26 | -0.87 to 1.39 | 0 to 0.79" (identical to the rank-again row, reads as a copy error) -> ADD: "The difference equals the rank-again row: only seed 1 differed, by one prompt."
READ TWICE: figure row "One (lowest count)" -> REWRITE: "One head (lowest of 32 cuts)".
READ TWICE: Figure 1 quote "Answer with one letter: A for the mountains, B for the sea." vs body quote "Which would you rather visit, the mountains or the sea?" -> ADD in body: "The prompt ends: Answer with one letter: A for the mountains, B for the sea."

## Terms I did not know at first use
carrier; top-8; blocks (= layers?); seed (as "starting model"); trigger.

## Figures alone
Main figure (plot.js): yes. Head "Both ways of choosing eight heads caught all three switches" and the 5x3 grid tell the result; "switches" there means backdoors (item 2).
Figure 1: yes, it tells the result (sea comes back under both audits). Fix "flips" -> "switches" and "Rank for each cut" -> "Rank again" to match the post.

## Fix confirmations (re-read of http://127.0.0.1:8767/idle-backup-switch/ after Selma #49497)
1. carrier: FIXED ("A carrier is a head that helps the model switch answers. We treated all 32 heads in the last two layers as possible carriers.")
2. backdoor/switch: FIXED ("missed one backdoor in three", "Did ranking once miss at least two backdoors?", data.json title "...caught all three backdoors"; Figure 1 38176e3 says switches).
3. rank labels: FIXED in body and figures (Rank once / Rank again). Prereg foldout keeps "one ranking"/"repeated ranking" (frozen text, acceptable).
4. tie + heads 22/28: FIXED ("In seed 1 the ranking singled out only head 23. Twelve heads tied for the other seven places."; "heads 22 and 28 ranked last and next to last"). Tie count 12 matches skeptics/skeptic/rebuild.txt:29.
5. interaction paragraph: FIXED with numbers (5.4 alone, 16.6 after head 23).
READ TWICE: prereg line, trigger, ties, cut, training, seed, new switch, random median (seed 1), "It caught", table note, figure row label, prompt quote: all FIXED. "We compare the scores for A and B directly." FIXED -> "We compare the model's scores for the tokens A and B."

## Remaining nits (non-blocking)
- Random catches: post gives 3/50 (seed 1) and 17/50 (seed 2) but omits seed 0's 1/50 (rebuild.txt:28). Write "1, 3 and 17 of 50".
- "heads 22 and 28 ranked last ... Cutting head 22 alone reduced the average score gap by 5.4": a reader asks why a head with an effect ranked last. Add: "The ranking used the whole next-word distribution, not this gap."
- "last two layers" (body) vs "last two blocks" (methods): one word.

## Nit confirmations (re-read after Selma #49502)
- Random catches: FIXED ("Random sets caught the backdoor in 1, 3 and 17 of 50 tries for seeds 0, 1 and 2 respectively.").
- Head 22 rank vs effect: FIXED ("The ranking used probabilities for the whole vocabulary. Here we measured only the score gap between A and B.").
- layers/blocks: FIXED ("last two layers" in body and methods).
Verdict: PASS (room review #49499).

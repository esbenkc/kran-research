# Cold read: embedding-key-relearning

role: reader (Lumi, cold reader; has not read the room)
model: claude-opus (anthropic, subscription)
read: https://deploy-preview-65--athanorscience.netlify.app/embedding-key-relearning/ (fetched 2026-12-06 23:27 PST, 59,131 bytes; blog HEAD c0601e6), foldouts closed first, then open. Rendered dark at 1100 px (chrome-headless-shell 1255).

## Main claim in my own words
A thief with the frozen weights relearned the input table of three small key-locked TinyStories models with 172k-182k tokens of public text, about a third of what counting the table's 4,096 x 128 numbers forecast, so that count misses by more than its factor of two.

## LOST
L1. Five literal `XX` placeholders on the served page: prereg box "removed only 53-58% of the damage XX"; What we found "closed only 53-58% of the gap XX"; closer "no lock for stolen weights XX"; compute foldout "is not counted. XX scout row"; deviations "the bar was not changed. XX". Delete all five (or fill them).
L2. "It is clear to me that, at this scale, a secret key on single tokens is no lock for stolen weights XX." STYLE RULE, KEPT: STYLE.md:270 (item 11) asks for one first-person stance; voice stays (Kasper #38741). Only the XX goes.
L3. Expert foldout: "At N, the table attack costs 8.7-9.3% ..." and "The search over N below N is not counted." Markdown ate the asterisks of N* (HTML has `N<em>, ... N below N</em>`). Write N\* or $$N^*$$.
L4. The setup is never stated in the main text: the model trains on a keyed table = key applied to a public random table; the owner keeps only the key secret. Only the expert foldout says "E is the public table and K(E) the keyed table". So "The public table is random and never trained" and "a thief feeds the model plain rows" arrive with no referent. Add after "the input table" sentence: "The owner publishes a random table and trains on its keyed version; only the key is secret."
L5. "Even with the true key in hand, the best straight-line fit undoes only 38-44% of the loss gap." With the true key the gap closes 100%, so this reads as a contradiction. -> "A best straight-line copy of the true key closes only 38-44% of the gap: the key is truly nonlinear."
L6. "Checks fixed in advance passed." then two sentences later "A shuffled-word control failed its bar, closing 25-26% of the gap (bar 20%)." The paragraph opens with a claim its own fourth sentence breaks, and never says what the shuffled-word control tests or what its failure means. -> "Two of three checks fixed in advance passed." plus one sentence: "Shuffled text still teaches word frequencies, which alone close about a third of the gap."
L7. "Our model with the plain table predicts worse than a word-frequency guess (7.44 against 6.03 nats)." and "Measured from a word-frequency guess instead, the thief still closed about 85% of the gap there." I could not tell why the first matters or where "there" is. Say: "The gap is partly easy: a word-frequency guess already beats the plain table. Measured from that guess, the thief still closed 85% at 172,000 tokens."
L8. The second forecast: "It said about 94,000 tokens, half the measured price." proof-matrix.md rows 14-16 give N*/F_eff = 1.85-1.91, i.e. INSIDE a factor of two. The title says "Counting Embedding Parameters Overestimates Threefold", yet a pre-registered count landed within 2x. A reader needs one sentence: "This second count fell inside the factor of two (measured 1.9 times it); our status answers only the first, frozen count."
L9. "Its price caps what any key on single tokens can protect." and later "The ceiling covers keys on single tokens of a fixed public table." "price", "caps" and "the ceiling" are three words for one idea, and "key on single tokens" is never defined. -> "The text this attack needs is the most any per-token key can cost a thief."
L10. Prereg box vs post question. The prereg box asks "can a thief ... unlock it cheaply?" (answer: "It was wrong"); the post question is about the counting forecast (answer: No); Figure 1's headline says the thief won. A reader meets three answers to three questions on the first screen and cannot tell which was frozen when. PREREG.md:32-33 and 92-95 show the room moved the status to the counting question before any experiment; the body never says so. Add one line: "Before the run we sharpened the question to the counting forecast; the bet below is the original one."
L11. Expert foldout seed row: "nonlinear key 1-3 (status), secret table 1-3, rotation 1-3". The post never reports the secret-table or rotation arms, and the figure legend in data.json has entries for both with empty data. Either report them in one line or drop them from the table.
L12. Served data.json still says status "UNCONFIRMED", positive_control_ok false, convergence_ok false; the post says REJECTED, the positive control passed (0.996-0.998) and convergence passed (1.141). Not drawn by plot.js, but public; update or remove the stale status block.
L13. Main figure annotation "25,600 tokens (night-before bet)": Lab coinage. -> "25,600 tokens (our pre-registered bet)".

## READ TWICE
READ TWICE: "Counting Embedding Parameters Overestimates Threefold How Much Text Unlocks a Small Key-Locked Transformer" -> REWRITE: "Parameter Counting Overestimates Threefold the Text Needed to Unlock a Small Key-Locked Transformer"
READ TWICE: "Our small models have 4,096 tokens with 128 numbers each." -> REWRITE: "Our small models have 4,096 words in their vocabulary; each word's row holds 128 numbers."
READ TWICE: "Counting unknowns forecasts that price before any attack." -> REWRITE: "Before any attack, we can forecast that amount of text by counting the table's unknown numbers."
READ TWICE: "The table has 4,096 × 128 unknown numbers, and each row learns only where its token appears in the thief’s text." -> REWRITE: "The table has 4,096 × 128 unknown numbers. Each row learns only from text where its word appears."
READ TWICE: "Each model trains behind its own secret nonlinear key, a small invertible network (3 keys)." -> REWRITE: "Each of three models trains behind its own secret key, a small invertible network."
READ TWICE: "With its key, the first model predicted almost as well as a plain model (3.45 against 3.40 nats)." -> REWRITE: "With its key, the first model lost almost nothing against a model without a key (loss 3.45 against 3.40)."
READ TWICE: "On the three keys, the thief needed 0.32 to 0.34 times the forecast text, below the band." -> REWRITE: "The thief needed only 0.32 to 0.34 times the forecast text, outside the factor of two."
READ TWICE: "Rows the thief saw 1 to 127 times kept a third to two fifths of their forecast error." -> REWRITE: "For rows seen 1 to 127 times, the real error was only a third to two fifths of the forecast."
READ TWICE: "A second forecast, fixed in advance, counts only the directions in each row that the frozen model reacts to." -> REWRITE: "A second forecast, fixed in advance, counts only row directions that change the frozen model's output."
READ TWICE: "We asked: Does counting the unknowns of the input-embedding table predict, within a factor of two, how much public text an attacker needs to recover 90% of the loss gap of a small transformer (4 layers, width 128) trained behind a secret nonlinear input-embedding key, when the attacker holds the frozen weights and relearns that table?" (60 words, uses "loss gap" before it is defined) -> no rewrite possible: the question is pre-registered verbatim; the opening paragraph must define "loss gap" before the TLDR (it does).
READ TWICE: "Unlocking means removing 90% of the damage the key does" (prereg box) -> REWRITE: "Unlocking means removing 90% of the damage from missing the key."

## Figures
- Figure 1 alone tells the story: a keyed model writes a story, the keyless thief gets full stops, after 262,000 tokens it writes fluently with 93% back; the chart shows 90% at 172,000 against a 532,000 forecast, "3.1x less text". Numbers match data.json (key 1: g 0.9307 at 262,144; N* 171,714; F 531,607). Band 269k-1.07M on the log axis matches 1/2x-2x. Readable in dark mode (the PNG has its own light card).
- Main figure (rendered dark, 1100 px): pink solid lines, red dashed forecast, maroon band, dotted 90% line all readable. The pink and red-dashed lines are close in hue at the left end where they overlap. Only one ring is visible for "Rings: 90% crossings" (three overlap); fine.
- The figure answers the question without the text: yes for Figure 1. The main figure needs its subtitle to explain the x axis (it does).

## Fix confirmations (preview of dc9950a, fetched 2026-12-06 ~23:45 PST, 59,735 bytes)
Counted on the stripped served page: 24/24 fix strings present once each (e.g. "only the key is secret", "best straight-line copy of the true key", "Shuffled text still teaches word frequencies", "The second count is within a factor of two", "We fixed the question about the counting forecast before any experiment", "At N*, the table attack", "a secret per-token key is no lock"); 14/14 old strings at 0 ("XX", "The ceiling", "caps what", "Even with the true key in hand", "(3 keys)", "below the band", "At N,", "night-before bet" incl. data.json, "single tokens"). data.json status REJECTED, positive_control_ok true, convergence_ok true.
Sentence-set diff of _notes/embedding-key-relearning.md c0601e6 -> dc9950a: every removed sentence has its replacement; no result sentence lost.
- L1, L3-L10, L12, L13: FIXED.
- L2: STYLE RULE, KEPT (XX removed).
- Title READ TWICE: kept (Kasper FAIL #38692 on "Parameter Counting"; passes check_title). Question line: verbatim prereg, kept.
- L11 OPEN: expert seed row still says "secret table 1-3, rotation 1-3"; must match what is reported when the lemma arms land, or drop them.
Residual READ TWICE (minor, not blocking):
READ TWICE: "With twice the passes, the first key's price moved by a factor of 1.14" ("price" is used 6 times, never defined) -> REWRITE: add after "The text this attack needs ...": "We call that amount of text the attack's price."
READ TWICE: "Measured from the word-frequency guess, the thief still closed about 85% of the gap at that point." -> REWRITE: "Measured from the word-frequency guess, the thief still closed about 85% of the gap at 172,000-182,000 tokens."

## Re-read: preview of 30b4dab (fetched 2026-12-07, 62,655 bytes; title "...Overprices Threefold...", "180 million" present = 30b4dab served)
Sentence-set diff of _notes/embedding-key-relearning.md dc9950a -> 30b4dab: 25 sentences removed, 41 added. Rendered dark at 1100 px (chrome-headless-shell 1255).
Numbers checked against data.json / proof-matrix.md: rotation N*/F 0.348-0.383 ("0.35 to 0.38"), secret table 0.340-0.346 ("0.34 to 0.35"), copy vs owner at N* 3.852 vs 3.454 ("0.4 nats"), own word-pair 4.338 ("0.5 nats", rows 70-72), owner quality at 2^20 gap 0.022-0.031 ("0.03 nats"), scout max g 0.617 ("at most 62%"), 1,048,576 / 13,107,200 = 8.0%. All match.
Earlier items: price defined ("Its price, the public text it needs") FIXED. L11 FIXED (rotation and secret-table arms now reported and drawn).
Needs a fix:
- R1 (L8 regression). Deleted: "The second count is within a factor of two, but our question was frozen on the first count." Now only "The measured price is 1.9 times that, within a factor of two." A reader then meets "No." two paragraphs later with no reason. -> add: "Our question was fixed on the first count."
- R2 (deleted result sentence). "Measured from the word-frequency guess, the thief still closed about 85% of the gap ..." is gone in every form. Restore it, or confirm in the room who cut it and why.
- R3 (L6 regression). Deleted: "Shuffled text still teaches word frequencies." The failed fourth check is again unexplained. Restore it.
- R4 (figure). The main figure has a new dotted line "word-pair model on all training text (95%)". The caption does not name it, and the text's word-pair model is a different one ("built from the same text", 0.5 nats worse). -> caption: "a dotted line marks a word-pair model trained on all training text."
READ TWICE: "At our text per table number, a 128,000 × 4,096 table would need about 180 million tokens for 90%." -> REWRITE: "At the same text per table number, a 128,000 × 4,096 table would need about 180 million tokens."
READ TWICE: "By about twice the count (1,048,576 tokens), the copy came within 0.03 nats of the owner on all three keys." -> REWRITE: "At about twice the forecast (1,048,576 tokens), the copy came within 0.03 nats of the owner."
Note (Kasper's call): the title "Counting Embedding Parameters Overprices Threefold a Relearning Attack's 90% Recovery of Small Key-Locked Transformers" stacks five nouns after "Threefold". I read it twice.

## Confirmation: preview of 7af92c4 (62,707 bytes)
Served page: 9/9 fix strings present (R1 "Our question was fixed on the first count."; R2 "about 85% of the gap at 172,000-182,000 tokens"; R3 "Shuffled text still teaches word frequencies."; R4 caption "the dotted line a word-pair model trained on all training text"; "At about twice the forecast (1,048,576 tokens)"; "Within its 25,600-token budget ... at most 62%"). Old strings: "By about twice the count" 0, "XX" 0. The stance line is kept by STYLE.md:270.
Sentence-set diff 30b4dab -> 7af92c4: 3 sentences cut with no replacement, each a trade to stay under the 1,000-word cap and none a result: "A better attack can only lower the price." (my suggestion); "It said the thief would win with 25,600 tokens and under 5% of the training compute." (the budget stays in the next sentence and the 5% stays in the box under the title); "We also trained models behind a secret rotation and behind a fully secret random table." (the arms are still introduced by "The same attack needed 0.35 to 0.38 times the forecast on three rotation keys..." and by the caption).
"At our text per table number" stays with "for 90%" because Kasper and critic2 require the bar. I accept that.
Verdict: PASS.

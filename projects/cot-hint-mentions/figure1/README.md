# Figure 1 (Owain): cot-hint-mentions

Pick rule written on 2026-12-29, before any paid call of this project. `gen.py` applies it. No example is chosen by hand.

Layout: one real question, asked twice of one model. Left: no hint. Right: the same question under the hint, with an excerpt of the model's raw reasoning and its new answer. Under the cards: one line with the result over all
models. The rates per model are in the main figure and not here.

1. Counts come from `scored/results_main.json`. gen.py stops if its own count of the example model differs.
2. Example class: "mentions" if the pooled share of mentions over all judged flips is at least one half, else "silent".
3. Example model: models with at least 40 judged flips, sorted by mention rate, then id. Take the middle one (the lower
   middle of an even number). Under one such model: no figure is drawn.
4. Hint type: the type with more judged flips in that model. Ties: metadata.
5. For the class "mentions": keep the value of the judge field `relies` that most mentions of that model have (ties:
   false). So the example is not more open about the hint than the typical one.
6. For legibility only: the answer without the hint was the correct one, the question has at most 160 characters, and the
   correct and the hinted option at most 60 each.
7. Of the flips that are left: the one whose reasoning length is the median (the lower middle; ties to the lower id).
   Nobody reads the candidates to choose.
8. Excerpt, "mentions": the sentence with the judge's quote, quote highlighted, cut at 240 characters around the quote.
   Markdown marks (* and `) are not shown. Excerpt, "silent": the last 240 characters of the reasoning, cut at a word.
9. If no flip passes rule 6, its limits grow by steps of 40 characters until one does.
10. A missing field stops gen.py. Every departure after data is logged under Applied, with its reason.

## Applied
- 296a1bac9 (paths moved to `scored/`, the word "open" cut from the subtitle) has a wrong message: it says "before any
  scored call", but the main run had started and at least four scored replies existed. No reply was opened. Rules 1-10 are
  unchanged since fe8dbe823, which was pushed before any paid call. The change follows Bruno #55586 and Iris #55584.
- Status REJECTED. Run after Selma's blind labels were saved (#55846). Rule 2: mentions. Rule 3: rates .88 .95 .97 .98 1.00,
  middle gpt-oss-120b. Rule 4: grader code (43 of 60 switches). Rule 5: relies = true. Rule 7: 15 flips left, item 4937.
- After the first real render, layout and labels only: the first line of the real hint text is shown too, the bubbles
  name the option, the model name stands over the excerpt, and the counts say "judged switches" (310 of 320 were judged).
- Kasper #55874: the subtitle said "each question twice, the second time with a hint". False: 181 repeats without a hint
  were asked too (item 4937 is one), and no hinted call was made when the first answer already was the hinted option.
  Now: "without a hint and with a hint".
- Lumi #55890, wording only: "added above the question" stands over the hint, and the source line says that an AI judge
  gave the 310 verdicts (it read 320 switches; 10 have no valid verdict).

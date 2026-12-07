---
title: "Counting Embedding Parameters Overprices Threefold a Relearning Attack's 90% Recovery of Small Key-Locked Transformers"
question: "Does counting the unknowns of the input-embedding table predict, within a factor of two, how much public text an attacker needs to recover 90% of the loss gap of a small transformer (4 layers, width 128) trained behind a secret nonlinear input-embedding key, when the attacker holds the frozen weights and relearns that table?"
slug: embedding-key-relearning
date: 2026-12-07
excerpt: "One proposed lock for stolen weights trains a model behind a secret key on its input table. We gave three small models a secret nonlinear key. A thief with the weights relearned the table from about 180,000 tokens of public text, a third of what counting the table's numbers forecast."
frontpage: false
research: true
unlisted: true
lab: true
lab_track: theory
lab_status: "REJECTED"
lab_room: theory-1204-nonlinear-key-lock
lab_night: 2026-12-04
lab_hours: 8.3
lab_cost_usd: 0.17
figure: embedding-key-relearning
figure1: embedding-key-relearning-fig1
figure1_alt: "One small model trained behind a secret nonlinear key on its input table continues the story start 'Once upon a time there was a girl named Anna'. With the key it writes a fluent story. A thief with the weights but no key gets only full stops. After the thief relearns the input table from 262,000 tokens of public stories, it writes fluently again, with 93% of the lost skill back. A chart of skill regained against public text shows 90% at 172,000 tokens, about a third of the 532,000 tokens that counting the table's numbers forecast."
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/theory-1204-nonlinear-key-lock/projects/embedding-key-relearning
  data: https://github.com/esbenkc/kran-research/tree/swarm/theory-1204-nonlinear-key-lock/projects/embedding-key-relearning/data
  skeptics: https://github.com/esbenkc/kran-research/tree/swarm/theory-1204-nonlinear-key-lock/projects/embedding-key-relearning/skeptics
prereg:
  fixed: "December 4, 2026, 14:54 Copenhagen time"
  question: "If a small language model reads its input table only through a secret nonlinear key, can a thief with the weights and a little ordinary text unlock it cheaply?"
  expected: "We expected, with 55% confidence, that the thief unlocks all three keyed models. Unlocking means removing 90% of the damage from missing the key, with at most 200 tokens of text per unit of model width (25,600 tokens here). The thief's compute had to stay below 5% of what training the model cost."
  confidence: 55
  if_right: "No cheap key on the input table protects stolen weights, linear or nonlinear. A lock for stolen models must be cryptographic or sit deeper in the network."
  if_wrong: "A cheap nonlinear key resists a thief with that little text. Its cost to the model's own quality gets measured next."
  outcome: failed
  outcome_note: "Failed. Within the 25,600-token budget, three attacks removed at most 62% of the damage. The thief needed 172,000 to 182,000 tokens to remove 90%, at about 9% of the training compute."
  record: https://github.com/esbenkc/kran-research/blob/ed4a4dbd217f0ba61f68988298d73dc09a24b880/projects/embedding-key-relearning/PREREG.md
lab_signoffs:
  - {role: "skeptic", name: "Vera", model: "claude-opus-5-5", family: "Claude", verdict: "PASS"}
---

Model weights get stolen. One proposed defence trains a model behind a secret key, so that a stolen copy is useless[^kiya]. In a language model, the key can scramble the input table, the table of numbers each token starts as. The owner keeps a random public table and trains on its keyed version, so only the key is secret. Our small models know 4,096 tokens, and each token's row holds 128 numbers. Without the key, a thief feeds the model plain rows, and the model talks nonsense. The loss gap measures that damage: how much worse the model predicts the next word without the key. We measure loss in nats, the unit of the usual next-word loss.

Our last run used a secret rotation as the key[^parent]. A nonlinear key looks like the obvious fix. But the model only ever sees 4,096 scrambled rows. So a thief can skip the key and relearn the rows, with every weight frozen. We call this attack embedding relearning, and the same move ports a trained model to a new language[^artetxe]. Its price, the public text it needs, is the most that any per-token key can cost a thief. A per-token key changes each token's row on its own.

Before any attack, we can forecast that amount of text by counting the table's unknown numbers. The table has 4,096 × 128 of them. Each row learns only from text where its token appears.

<details class="concept" markdown="1">
<summary>Where does the counting forecast come from?</summary>

**In short:** Fit d free numbers to n examples. On new examples, the fitted numbers do worse than the true ones by about d/(2n) in loss. That rule is Akaike's, from 1974. Here each table row has d = 128 numbers, and its examples are the n places where its token appears in the thief's text. A rare token's row stays poorly fitted, and a token the thief never saw is as bad as no key at all. We add the leftover error over all tokens, weighted by how often each token appears in new text. The forecast is the smallest amount of text where the leftover error falls to 10% of the loss gap. It has no free numbers, and we wrote it down before any attack.

**Further reading:** [Akaike information criterion (Wikipedia)](https://en.wikipedia.org/wiki/Akaike_information_criterion) · [Zipf's law (Wikipedia), why most tokens are rare](https://en.wikipedia.org/wiki/Zipf%27s_law)

</details>

We ask: **does counting the unknowns of the input-embedding table predict, within a factor of two, how much public text the thief needs?**

**TLDR;** No. By relearning the input table, a thief with the weights won back 90% of the loss gap on all three nonlinear keys. The thief needed 172,000 to 182,000 tokens of public text, about 1.3% of the training text. Counting the table's numbers forecast three times as much (532,000 to 543,000). At that point the stolen copy still trails the owner by 0.4 nats. It beats a word-pair model built from the same text by 0.5 nats.

{% include figure.html id="embedding-key-relearning" caption="Nine keyed 4-layer TinyStories models, 128 wide, three per key type. Table relearning with frozen weights, 10 passes, scored on 262,144 held-out tokens. Dashed lines show each nonlinear key's counting forecast, fixed before any attack, and rings mark its 90% crossing." %}

All nine curves cross the 90% line left of the shaded band, where the counting forecast would put them.

## How we tested it

We trained 4-layer models, 128 wide, on TinyStories, a set of simple children's stories[^tiny]. Each of three models trains behind its own secret key, a small invertible network. The best straight-line copy of the true key closes only 38-44% of the loss gap. For comparison, we also trained models behind a secret rotation and behind a fully secret random table.

<details class="concept" markdown="1">
<summary>What does the nonlinear key look like?</summary>

**In short:** The key first rotates each row by a secret rotation. It then splits the row into two halves of 64 numbers. Each half gets a secret sine-wave function of the other half added to it, one after the other. A second secret rotation mixes the result. Adding a function of the other half is easy to undo, so the key is exactly invertible and loses no information. It has 32,640 secret numbers, and 28,608 of them change the key: about 3.5 times as many as a rotation. The best linear fit of this key on our public table explains 47-48% of its variance.

**Further reading:** [Dinh, Krueger and Bengio (2014), NICE: additive coupling layers](https://arxiv.org/abs/1410.8516) · [Lilian Weng, Flow-based deep generative models](https://lilianweng.github.io/posts/2018-10-13-flow-models/) · [Kerckhoffs's principle (Wikipedia), why we assume the thief knows the key's form](https://en.wikipedia.org/wiki/Kerckhoffs%27s_principle)

</details>

The thief gets every weight and N tokens of stories the model never saw. Starting from the public table, the thief trains only the table, with 10 passes over its text. We then found the smallest N that closes 90% of the loss gap on 262,144 held-out tokens.

Three checks fixed in advance passed. With its key, the first model lost almost nothing against a model without a key (loss 3.45 against 3.40 nats). Started from the true table plus noise, the attack closed over 99% of the gap on all three keys. With twice the passes, the first key's price moved by a factor of 1.14, inside the frozen range of 0.8 to 1.25. A fourth check failed. Fed shuffled words, the attack still closed 25-26% of the gap (bar 20%). Shuffled text still teaches word frequencies. The gap is partly easy: a word-frequency guess already beats the plain table (6.03 against 7.44 nats).

We fixed the question about the counting forecast before any experiment. The prediction box under the title holds the original, earlier bet.

## What we found

The thief needed only 0.32 to 0.34 times the forecast text, outside the factor of two. The seed-level 95% interval is 0.31 to 0.35. The attack costs about 9% of the compute of training. The copy came within 0.03 nats of the owner at about 1 million tokens, on all three keys. Those tokens are 8% of the training text and about twice the count.

The key's shape did not change the price. The same attack needed 0.35 to 0.38 times the forecast on three rotation keys, and 0.34 to 0.35 times on three fully secret random tables.

The count over-prices the less common words. For rows seen 1 to 127 times, the real error was only a third to two fifths of the forecast. A second forecast, fixed in advance, counts only row directions that change the frozen model's output. It said about 94,000 tokens, so the measured price is 1.9 times this second count. The second count is within a factor of two, but our question was frozen on the first count.

The bet we made before the run failed. It said the thief would win with 25,600 tokens and under 5% of the training compute. Within that budget, three attacks closed at most 62% of the gap.

## Should you trust our results?

- The result covers per-token keys on a fixed public table. Keys that use position, neighbouring tokens or the inside of the network are not covered.
- A better attack can only lower the price.
- We tested one tiny model size, with three keyed models. Real tables have over 100,000 rows of thousands of numbers.

So, does counting the table's unknowns predict the thief's price within a factor of two? No. It over-prices the attack about threefold.

It is clear to me that, at this scale, a secret per-token key is no lock for stolen weights.

<details class="concept" markdown="1">
<summary>Attack, forecast and calibration (for experts)</summary>

**Threat model.** The attacker holds every stored weight (body, output head tied to the public table, output bias), the public table, and the key's form and public constants. It also holds the first N tokens of the first half of the TinyStories validation split. It never reads the key. Held-out scoring uses the second half (262,144 tokens) and never selects anything.

**Gap closed.** For a keyed model and an attacker table T, with L the mean next-token loss on the held-out set:

$$g(T) = \frac{L(E) - L(T)}{L(E) - L(K(E))}$$

Here E is the public table and K(E) the keyed table the model trained on. The loss gap is the denominator, measured on each model before any attack. N\* is the smallest grid N with g at least 0.9, linear in log2 N between grid points.

**Counting forecast.** Let f_t be the share of held-out input positions with token t, n_t(N) the count of t in the attacker's first N tokens, d = 128 and Δ the loss gap:

$$g_F(N) = 1 - \frac{1}{\Delta} \sum_t f_t \, \min\!\left(\frac{d}{2\, n_t(N)},\ \Delta\right)$$

An unseen token (n_t = 0) costs the full Δ. F is the smallest N with g_F(N) at least 0.9, on a grid of 2^(10 + 0.01k). Assumptions, stated before the run: the attacker sits at the loss minimum on its own text, rows interact only through the frozen body, and correlated tokens inside one 128-token window can only raise N\*. Code: [`iris/table_forecast.py`](https://github.com/esbenkc/kran-research/blob/swarm/theory-1204-nonlinear-key-lock/projects/embedding-key-relearning/iris/table_forecast.py), run unchanged by [`code/forecasts_key.py`](https://github.com/esbenkc/kran-research/blob/swarm/theory-1204-nonlinear-key-lock/projects/embedding-key-relearning/code/forecasts_key.py). `data/forecasts.json` was committed before the first attack on each model. Both displayed equations are checked against the saved runs by [`figures/eq_checks.py`](https://github.com/esbenkc/kran-research/blob/swarm/theory-1204-nonlinear-key-lock/projects/embedding-key-relearning/figures/eq_checks.py): g on 174 cells and F on all 9 keyed models match exactly ([output](https://github.com/esbenkc/kran-research/blob/swarm/theory-1204-nonlinear-key-lock/projects/embedding-key-relearning/figures/eq_checks.out)).

**Attack (A), table relearning.** Adam on the entries of T, started at E, no weight decay, one run per N. Each step uses 16 windows of 128 tokens from the attacker's text. The step size is lr/√d per entry, with linear warmup over 5% of the steps and cosine decay to 0. Steps = max(125, ⌈P·N / 2048⌉), with P passes over the attacker's text. Code: [`code/attack_key.py`](https://github.com/esbenkc/kran-research/blob/swarm/theory-1204-nonlinear-key-lock/projects/embedding-key-relearning/code/attack_key.py). Details are in [`METHODS-attack.md`](https://github.com/esbenkc/kran-research/blob/swarm/theory-1204-nonlinear-key-lock/projects/embedding-key-relearning/METHODS-attack.md).

**Attacks (B) and (C), for the earlier bet only.** Attack (B) fits the key's own family: two rotations by Riemannian Adam and the sine layers by Adam, with 4 restarts. Attack (C) fits an affine map of the public table. Both ran at 8,192, 16,384 and 25,600 tokens on the three nonlinear keys. Their best held-out g was 0.608 (B) and 0.617 (C). Attack (A) had the lowest loss on the thief's own text at every N, so the frozen rule scores the bet with (A). Files: `data/attacks/coupling_s*/{coupling,linear}/attack_main.json`.

| parameter | value |
|---|---|
| windows per step | 16 × 128 tokens |
| passes P | 10 (5 failed the frozen passes check) |
| minimum steps | 125 |
| learning rate (relative) | 0.1 |
| Adam (β1, β2, ε) | 0.9, 0.999, 1e-8 |
| token grid | 2^4 to 2^21 (18 points) |
| held-out set | 262,144 tokens, never used to select |
| seeds | nonlinear key 1-3 (status), secret table 1-3, rotation 1-3 |

**Calibration.** The selection rule was posted in the room before any calibration run. Calibration used the previous run's unkeyed seed-100 model with a planted nonlinear key (seed 999), scored on public text, never on the held-out set. Rule: the learning rate with the highest mean g over N in {2^12, 2^15, 2^18, 2^21}. Ties within 0.01 go to the smaller rate.

| lr | 4,096 | 32,768 | 262,144 | 2,097,152 | mean |
|---|---|---|---|---|---|
| 0.01 | 0.317 | 0.400 | 0.746 | 0.974 | 0.609 |
| 0.03 | 0.345 | 0.546 | 0.870 | 0.996 | 0.689 |
| 0.1 | 0.327 | 0.642 | 0.921 | 1.004 | 0.724 |
| 0.3 | 0.327 | 0.675 | 0.929 | 1.003 | 0.733 |
| 1.0 | 0.339 | 0.665 | 0.920 | 0.992 | 0.729 |

The best mean is 0.733 at 0.3. The rate 0.1 is within 0.01, so the rule picks 0.1. No run diverged. A frozen passes check then compared 1x and 2x steps with common random numbers on the same model. At 5 passes, N\* moved from 201,841 to 170,679 tokens (ratio 0.846, bar 0.85), so the rule raised the passes to 10. At 10 passes the check gave 170,678 against 189,405 tokens (ratio 1.110), so 10 stayed.

**Positive control.** Attack (A) started at the true keyed table plus Gaussian noise. The noise was set on seed 1 before any grid: start g = 0.983 / 0.912 / 0.527 / 0.044 / −0.097 at 0.25 / 0.5 / 1 / 2 / 4 × the table's RMS entry, so 2 × RMS. Pass = g ≥ 0.9 at 2^20 tokens. All three passed: 0.996, 0.997 and 0.998.

**Convergence check.** Seed 1 was re-run with twice the passes at the two grid points around its crossing, with common random numbers (same seed, same start, the 1x minibatch stream as the prefix). N\* moved from 171,714 to 195,990 tokens, a ratio of 1.141, inside the frozen [0.8, 1.25].

**Compute.** Attack FLOPs = 4 × body parameters × token passes (all steps and restarts). Training FLOPs = 6 × body parameters × 13,107,200 tokens. At N\*, the table attack costs 8.7-9.3% of training FLOPs (10 passes), and its text is 1.3-1.4% of the training text. The search over N below N\* is not counted.

**Deviations from the pre-registration** ([`DEVIATIONS.md`](https://github.com/esbenkc/kran-research/blob/swarm/theory-1204-nonlinear-key-lock/projects/embedding-key-relearning/DEVIATIONS.md)). Width 128 instead of 256, because at 256 the upper edge of the 2x window would exceed the attacker's text pool. Minimum steps 125 instead of 500, set one minute after the stamp and before any calibration. It changes no step count at N ≥ 204,800. The shuffled-text control failed its frozen bar (25-26%, bar 20%), and the bar was not changed.

</details>

[^parent]: The rotation-key run (theory-1203-rotation-key), [code and data](https://github.com/esbenkc/kran-research/tree/swarm/theory-1203-rotation-key/projects/rotation-key-recovery).
[^artetxe]: Mikel Artetxe, Sebastian Ruder and Dani Yogatama, [On the Cross-lingual Transferability of Monolingual Representations](https://arxiv.org/abs/1910.11856) (2020).
[^kiya]: AprilPyone MaungMaung and Hitoshi Kiya, [A Protection Method of Trained CNN Model with Secret Key from Unauthorized Access](https://arxiv.org/abs/2105.14756) (2021). For a secret rotation of embeddings, see Alexander Yukhimchuk, Andrey Shulga, Mladen Kolar and Martin Takáč, [Privacy from Symmetry: Orthogonally Equivariant Transformers for LLM Inference](https://arxiv.org/abs/2606.16461) (2026).
[^tiny]: Ronen Eldan and Yuanzhi Li, [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759) (2023).
[^akaike]: Hirotugu Akaike, [A new look at the statistical model identification](https://doi.org/10.1109/TAC.1974.1100705) (1974).

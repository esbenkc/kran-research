---
title: "WORKING TITLE: A Secret Input Rotation Falls to a Little Public Text"
question: "QUESTION FROM PREREG.md VERBATIM"
slug: rotation-key-recovery
date: 2026-12-07
excerpt: "XX"
frontpage: false
research: true
unlisted: true
lab: true
lab_track: theory
lab_status: "XX"
lab_room: theory-1203-rotation-key
lab_night: 2026-12-03
lab_hours: XX
lab_cost_usd: XX
figure: rotation-key-recovery
figure1: rotation-key-recovery-fig1
figure1_alt: "XX"
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/theory-1203-rotation-key/projects/rotation-key-recovery
  data: https://github.com/esbenkc/kran-research/tree/swarm/theory-1203-rotation-key/projects/rotation-key-recovery/data
  skeptics: https://github.com/esbenkc/kran-research/tree/swarm/theory-1203-rotation-key/projects/rotation-key-recovery/skeptics
prereg:
  fixed: "December 3, 2026, 14:54 Copenhagen time"
  question: "If a small language model only ever sees its inputs through a secret rotation, can a thief who has the weights but not the rotation find the rotation again with a little ordinary text?"
  expected: "We expected, with 70% confidence, that the thief wins at every model width. With at most 200 tokens of text per unit of width, the thief should close 90% of the loss gap: about 51,000 tokens for a model 256 numbers wide. The text needed should grow in step with the width, not with its square."
  confidence: 70
  if_right: "A secret rotation of the inputs does not lock a stolen model. A useful lock must be nonlinear or cryptographic."
  if_wrong: "A dense secret rotation resists a thief with this much text. It is a cheap partial lock worth testing on larger models."
  outcome: XX
  outcome_note: "XX"
  record: XX
---

Suppose you train a language model and want it to be useless to anyone who steals the weights. One cheap idea is a secret key on the inputs. Each word enters a model as a list of numbers, a vector. Before the model reads that vector, you turn it by a secret rotation. You train the model on rotated vectors from the start. A thief who copies the weights but not the rotation feeds the model unrotated vectors, and the model should talk nonsense.

<details class="concept" markdown="1">
<summary>What is a rotation of a vector?</summary>

**In short:** A model reads each token as a list of d numbers, a point in d dimensions. A rotation turns every such point around the origin in the same way. It keeps all lengths and all angles between points, so the size of a rotated vector says nothing about the key. Mathematicians call such a map an orthogonal matrix. A mirror image also keeps lengths and angles, so we count it as a key too. A random rotation in 256 dimensions has 32,640 free numbers.

**Further reading:** [Orthogonal matrix (Wikipedia)](https://en.wikipedia.org/wiki/Orthogonal_matrix) · [Mezzadri (2006), how to draw a random rotation](https://arxiv.org/abs/math-ph/0609050)

</details>

Keys like this exist. Image classifiers have been trained on key-scrambled pictures[^kiya]. A recent design for private inference sends the model rotated embeddings[^conj]. Other weight-hiding schemes were broken from the weights alone[^arrow]. A rotation leaves no trace in word frequencies or vector sizes. So the thief has to search: try a rotation, run some stories through the stolen model, and see how well the model predicts the next word.

How much text does that search need? Two simple arguments disagree. The first says each token gives the thief a whole vector of evidence, so the text needed grows in step with the width. Before the run, we bet on this one at 70%. The second counts unknowns. A rotation in d dimensions has about d²/2 free numbers. Classical statistics says each free number fitted from N examples adds the same small error on new text. By that count, the text needed grows with the square of the width.

<details class="concept" markdown="1">
<summary>Where does the square-of-the-width forecast come from?</summary>

**In short:** Fit p free numbers to N examples. On new examples, the fitted model does worse than the true one by about p/(2N) per example. That rule is Akaike's, from 1974. The key's loss gap must shrink to a tenth, so the thief needs N = 5p divided by the gap. With p = d(d−1)/2, that is 2.5 × d(d−1) ÷ gap. We measured the gap of each model before any attack, so the forecast has no free numbers.

**Further reading:** [Akaike information criterion (Wikipedia)](https://en.wikipedia.org/wiki/Akaike_information_criterion) · [Thomas and co-authors (2020), on when the rule bends](https://arxiv.org/abs/1906.07774)

</details>

We ask: **can a thief who has the weights but not the rotation find it again with at most 200 tokens of ordinary text per unit of model width?**

**TLDR;** XX

{% include figure.html id="rotation-key-recovery" caption="XX" %}

XX one sentence on what to see.

## How we tested it

We trained small language models on TinyStories, a set of simple children's stories[^tiny]. Each model has 4 layers. Its width d, the length of each token vector, is 64, 128, 256 or 512. The largest has about 13 million weights. The table that turns each token into a vector is random, public and never trained. The model reads its output through the same public table. So the only secret is the rotation on the input. For each width we drew 3 secret keys and trained one model per key.

The thief gets every weight and N tokens of stories the model never saw. The thief has no pairs of plain and rotated vectors. The thief searches over all rotations by gradient descent: change the guess step by step so that the model predicts the thief's text better. Each search starts from 4 random rotations, 2 of them mirror images, and keeps the one with the lowest error on the thief's own text.

<details class="concept" markdown="1">
<summary>How do you search over rotations by gradient descent?</summary>

**In short:** Ordinary gradient descent would push the guess off the set of rotations. So each step first keeps only the part of the gradient that turns the guess, then snaps the result back to the nearest rotation. We use Adam, the usual optimizer for neural networks, in that form. A search cannot pass from a rotation to a mirror image by small turns. That is why half of the starts are mirror images.

**Further reading:** [Bécigneul and Ganea (2018), Riemannian Adam](https://arxiv.org/abs/1810.00760) · [Absil, Mahony and Sepulchre, Optimization Algorithms on Matrix Manifolds](https://sites.uclouvain.be/absil/amsbook/)

</details>

We scored each guess on a separate set of held-out stories. The loss gap is the extra prediction error of the model without the key. A guess closes 90% of the gap when it removes 90% of that extra error. For each model, we found the smallest N that does so. As a control, we trained plain models and rotated their inputs only afterwards. As a check on the search, we also started it close to the true key.

## What we found

XX

## Should you trust our results?

- XX

So, XX

It is very clear to me that XX

<details class="concept" markdown="1">
<summary>Attack, measures and calibration (for experts)</summary>

XX

</details>

[^kiya]: AprilPyone MaungMaung and Hitoshi Kiya, [A Protection Method of Trained CNN Model with Secret Key from Unauthorized Access](https://arxiv.org/abs/2105.14756) (2021).
[^conj]: Alexander Yukhimchuk, Andrey Shulga, Mladen Kolar and Martin Takáč, [Privacy from Symmetry: Orthogonally Equivariant Transformers for LLM Inference](https://arxiv.org/abs/2606.16461) (2026).
[^arrow]: Beijie Liu, Junyi Ouyang, Haoxuan Xu and Vincent Quentin Ulitzsch, [Hiding Directions, Leaking Structure: Breaking ArrowCloak through Low-Rank Structure](https://arxiv.org/abs/2608.21615) (2026). Abhishek Saini, Haolin Jiang and Hang Liu, [Vulnerabilities in Partial TEE-Shielded LLM Inference with Precomputed Noise](https://arxiv.org/abs/2602.11088) (2026).
[^tiny]: Ronen Eldan and Yuanzhi Li, [TinyStories: How Small Can Language Models Be and Still Speak Coherent English?](https://arxiv.org/abs/2305.07759) (2023).
[^muse]: Alexis Conneau, Guillaume Lample, Marc'Aurelio Ranzato, Ludovic Denoyer and Hervé Jégou, [Word Translation Without Parallel Data](https://arxiv.org/abs/1710.04087) (2017).

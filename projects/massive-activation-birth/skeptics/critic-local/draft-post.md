---
title: "No Clear Sign MLP Inputs Leave Nonlinearity Boundaries Faster When Pythia-160M's Massive Activations Appear"
question: "In open pretraining checkpoint series (Pythia-160M training seeds 0-3 and Olmicro-275M), does the interval where a massive activation first exceeds 100x the median show a larger drop in the fraction of MLP inputs near their nonlinearity boundary than its loss change explains, as 2611.32585's boundary-avoidance account predicts?"
slug: massive-activation-birth
date: 2026-12-06
excerpt: "Not settled, but in Pythia-160M the birth of the first massive activation looked like an ordinary stretch of training. On the tokens that carry it, MLP inputs sit closer to the switching point."
frontpage: false
research: true
unlisted: true
lab: true
lab_track: theory
lab_status: "UNCONFIRMED"
limits:
  - "In no Pythia-160M run did the birth stretch pass: its score was 0.13 times the 95th-percentile stretch, where a pass needed 2 (seed-level interval -0.01 to 0.27, 4 runs). But in every run it dropped a little more than the median stretch, and our frozen rule then forbids a No."
  - "Our rule says No rarely: in simulated runs with no real effect, it said No 7% of the time."
  - "Around the birth, checkpoints were 1,000 steps apart, so a short event inside one stretch would blur. We tested one model size of Pythia. We scored 17 of the 27 checkpoints the Olmicro-275M test needs, so it has no result."
  - "We measure how close each MLP input sits to the switching point, layer by layer. The paper we test counts the switching points around the input through the whole network."
lab_room: theory-1202-massive-activation
lab_night: 2026-12-02
lab_hours: 3.4
lab_cost_usd: 0.16
figure: massive-activation-birth
figure1: massive-activation-birth-fig1
figure1_alt: "Figure 1. The line break's giant number arrived in an ordinary stretch of training. Answer: Not settled, but the birth looked like an ordinary stretch of training. A giant number was born in all 4 runs. In each, the drop near the switching point stayed far below the bar. Left: Pythia-160M (training run with seed 1) reads one of our test texts, 'Home Care Assistance Logo', and the line break after it is marked. Its largest number is 40x the typical number at step 2,000, 109x the typical number at step 3,000, 1,209x the typical number at step 143,000. At step 143,000, 43% of the MLP inputs on this token sit near the switching point, and 43% on all 61 tokens with a giant number, against 27% on other tokens (no-bend control: 29%, 27% and 26%). Right: over training, the largest number passes 100 times typical between steps 2,000 and 3,000 (shaded). The share of MLP inputs near a switching point falls from 38% to 24%; the no-bend control falls too. Bottom: for each of 4 Pythia runs, dots show how much more each stretch's share fell than the loss change predicts. The birth stretch sits among the ordinary stretches and far left of the bar needed to pass in every run."
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/theory-1202-massive-activation/projects/massive-activation-birth
  data: https://github.com/esbenkc/kran-research/tree/swarm/theory-1202-massive-activation/projects/massive-activation-birth/data
  skeptics: https://github.com/esbenkc/kran-research/tree/swarm/theory-1202-massive-activation/projects/massive-activation-birth/skeptics
prereg:
  fixed: "December 6, 2026, 14:33 Copenhagen time"
  question: "When a language model grows its first giant activation during training, do its MLP neurons move away from their switching point faster at that moment than at any other moment of training?"
  expected: "We expected, with 40% confidence, a yes in at least 3 of 4 Pythia-160M training runs. In the stretch of training where one number in the model first grows past 100 times the typical size, the share of MLP inputs close to the neuron's switching point should fall more than in any other stretch, after a correction for how much the loss fell. The fall also had to be at least twice the 95th-percentile fall of the other stretches. The same share, measured on weights that feed no switching point, had to fail this test. In Olmicro-275M, a model with gated attention, the giant number might never appear."
  confidence: 40
  if_right: "The account of Fahradyan and co-authors, that giant activations push MLP inputs away from the switching point, holds for timing in real language-model training, and the birth of a giant activation is a stage of training with a date."
  if_wrong: "Giant activations do not appear at the moment MLP inputs leave the switching point. The account describes how trained models look, but it does not say when or why the giant numbers appear."
  outcome: failed
  outcome_note: "No Pythia run passed: the birth stretch scored 0.3 to 1.7 against bars of 14.6 to 17.7. Olmicro-275M was not tested: its peak ratio passed 100 only after step 40,000, and we scored 17 of 27 checkpoints. The birth was gradual, so the first-hour check for a sharp jump failed too."
  record: https://github.com/esbenkc/kran-research/blob/7203e875770762454e75e12b354d672b70c147b4/projects/massive-activation-birth/PREREG.md
---

In most large language models, one or two numbers in the hidden state grow hundreds of times larger than the rest. Researchers call them massive activations[^sun]. They make models hard to compress. A gate on the attention output, a learned multiplier on what attention writes, shrinks them[^qiu]. Whether that change costs the model anything depends on why massive activations exist.

<details class="concept" markdown="1">
<summary>What is a massive activation?</summary>

**In short:** A transformer passes a running list of numbers from layer to layer, one list per token. This list is called the residual stream. A massive activation is one entry of that list that is far larger than the typical entry: 100 to 10,000 times the median size. It sits in the same few dimensions across texts. In large models it often sits on the first token or on a delimiter such as a full stop. Setting it to zero badly hurts the model.

**Further reading:** [Sun and co-authors (2024)](https://arxiv.org/abs/2402.17762), who named massive activations. [Bondarenko and co-authors (2023)](https://arxiv.org/abs/2306.12929), on why they hurt compression.

</details>

A paper from November 24 (arXiv 2611.32585) proposed a reason[^fahr]. Each MLP neuron passes a weighted sum through a nonlinearity, a bend that switches near zero. An input near that switching point, the nonlinearity boundary, is fragile: a little noise flips the neuron. This boundary-avoidance account says that massive activations push inputs away from these boundaries. In language models, they showed both trends side by side.

<details class="concept" markdown="1">
<summary>What is the switching point of an MLP neuron?</summary>

**In short:** Each MLP neuron computes a weighted sum of its input and applies a smooth bend such as GELU or SiLU. The bend is close to zero for negative sums and close to the sum itself for positive sums. The change happens near zero, so zero is the switching point. We count an input as "near the switching point" when its sum is small compared with the size of the input. At random weights about 38% of inputs are near it.

**Further reading:** [Hendrycks and Gimpel (2016)](https://arxiv.org/abs/1606.08415), the GELU bend. [Balestriero and Baraniuk (2018)](https://arxiv.org/abs/1805.06576), the view of a network as a map cut into pieces at these switching points.

</details>

But almost everything in a model changes during training. Timing is a sharper test. If the giant number does the pushing, inputs should leave the switching points in the stretch of training where it first appears[^when].

We ask: **does the stretch of training where a massive activation is born show the fastest move of MLP inputs away from the switching point?**

**TLDR;** Not settled, but the birth looked like an ordinary stretch of training. In 4 Pythia-160M runs, the first massive activation appeared between steps 2,000 and 4,000. After a loss correction, the birth stretch scored 0.13 times the score that only 5% of stretches beat. A pass needed 2 (seed-level interval -0.01 to 0.27, 4 runs). One more result points the other way. On the tokens that carry the giant number, MLP inputs sit closer to the switching point: 38-47% against 26-27% on other tokens, in 4 runs. In Olmicro-275M, which gates its attention, the largest value shrank after step 1,000.

{% include figure.html id="massive-activation-birth" caption="Pythia-160M (4 runs, 25 checkpoints each) and Olmicro-275M, on 32 web documents. Left: peak ratio, near-switch share (solid), placebo share (dashed), and one run's stretch scores. Right: every run's stretch scores, birth stretch filled, bar as a tick." %}

In every run, the filled dot sits far left of its bar.

## How we tested it

We read saved checkpoints from four training runs of Pythia-160M with different seeds[^polypythia]. A seed sets the starting weights and the data order. We also read Olmicro-275M, an Ai2 hybrid model with the attention gate[^olmicro]. At each checkpoint we measured two numbers on the same 32 web documents. The peak ratio is the largest number in the hidden state divided by the median one. The near-switch share is the share of MLP inputs whose sum falls in a narrow band around zero. At random weights, 38% of inputs fall in that band. The birth stretch is the first stretch between two checkpoints where the peak ratio crosses 100.

The share falls whenever the loss falls. So we fit a straight line that predicts each stretch's share drop from its loss drop. A stretch's score is the part of its drop that the line misses, divided by how much that part varies across nearby stretches. The birth stretch passed if its score was the largest of all. It also had to be at least twice the score that only 5% of the other stretches beat. A placebo, a control that should show nothing, had to fail the same test. It is the same share, measured on weight rows that feed no bend. The answer is Yes if 3 of the 4 Pythia runs pass. It is No if every run that fails has a birth stretch that dropped less than the median stretch.

## What we found

**The birth was gradual and did not stand out.** The peak ratio climbed from about 10 at step 1,000 to about 100 at step 3,000, so our first-hour check for a sharp jump failed. The birth came 2-3% into training. The November 24 paper says massive activations emerge late, but by our 100x measure they did not. In no run did the birth stretch pass: its score was 0.3 to 1.7, against bars of 14.6 to 17.7. In each run it still dropped a little more than the median stretch, so the rule cannot say No.

**A check we chose after the data.** The stretch where the giant number grew fastest, steps 1,000 to 2,000, had the largest raw drop in all four runs. It passed our test in 1 of 4, and the learning-rate warm-up also ends there.

**On outlier tokens, inputs sit closer to the switching point.** Over all tokens, the share fell from 38% to about 27%, in line with the account, but the placebo share fell too. The tokens that carry the giant number go the other way. At the end of training, 38-47% of their MLP inputs sit near the switching point, against 26-27% on other tokens (59-63 outlier tokens per run). The placebo barely differs between the two. The layer norm before each MLP squeezes an outlier token toward its giant dimension. MLP weights almost ignore that dimension, as found before in Llama and Qwen models[^blind]. The push-away account needs those weights to read it strongly. Instead, the sums land near zero.

**Olmicro behaved differently.** In Olmicro-275M, which gates its attention, the largest value was biggest at step 1,000 of the checkpoints we read, then shrank 14-fold. The peak ratio passed 100 only between steps 40,000 and 48,000, in the first layers, where the typical value had become tiny. We did not finish its own test.

Our prediction, at 40% confidence, failed: no run passed.

So, does the stretch where a massive activation is born show the fastest move away from the switching point? Not that we could see: in Pythia-160M the birth stretch looked like the rest of training.

The push-away account may still describe trained models. In Pythia-160M we saw no sign that it marks when the giant numbers appear. On their own tokens it points the other way.

<details class="concept" markdown="1">
<summary>Measures and test (for experts)</summary>

**Code.** Measurements in [ma.py](https://github.com/esbenkc/kran-research/blob/1365aba36/projects/massive-activation-birth/ma.py) and [run_all.py](https://github.com/esbenkc/kran-research/blob/1365aba36/projects/massive-activation-birth/run_all.py), the frozen test in [score.py](https://github.com/esbenkc/kran-research/blob/1365aba36/projects/massive-activation-birth/score.py). All forward passes ran in fp32 (the median on an fp16 copy, see Deviations) with torch on a Mac mini (MPS), not on Esben's laptop queue.

**Batch.** 32 web documents from `allenai/dolma3_dolmino_mix-100B-1025` (a shard of Ai2's public midtraining mix), the first 512 tokens of each, no special token added. Each model reads the same 32 documents through its own tokenizer. The token ids are frozen by sha256 in PREREG.md.

**Peak ratio.** $$h_\ell$$ is the residual stream after decoder layer $$\ell$$, over all 16,384 positions and every dimension. The peak ratio at checkpoint $$t$$ is

$$
R(t) = \max_\ell \frac{\max \lvert h_\ell\rvert }{\operatorname{median} \lvert h_\ell\rvert }.
$$

The birth stretch $$B$$ is the first grid interval $$(t_1, t_2)$$ with $$R(t_1) \le 100 < R(t_2)$$. A birth with $$t_1 = 0$$ is dead.

**Near-switch share.** $$u$$ is the normed vector that enters an MLP. For a first-layer MLP row $$w_i$$ with bias $$b_i$$ (Pythia `dense_h_to_4h`, Olmicro `gate_proj`), the input is near the switching point when

$$
\frac{\lvert w_i \cdot u + b_i\rvert }{\lVert w_i \rVert\,\lVert u \rVert} < \delta = \frac{0.5}{\sqrt d}.
$$

In words: the input lies within $$\delta \lVert u \rVert$$ of the row's switching plane, the distance in eq. 1 of Fahradyan and co-authors, in units of the input's length. $$F(t)$$ is the mean of this indicator over rows, positions and layers. For a random direction it is $$P(\lvert Z\rvert  < 0.5) = 0.383$$ in any width $$d$$. The placebo $$P(t)$$ applies the same formula to rows with no bend after them: Pythia's attention query rows on the attention input, Olmicro's `up_proj` rows on the MLP input.

**Test.** For each interval $$i$$ of the grid, $$\Delta F_i$$ and $$\Delta L_i$$ are the changes in $$F$$ and in the next-token loss. We fit $$\Delta F_i = a + c\,\Delta L_i$$ by least squares on every interval except the first and $$B$$. Each residual $$e_i$$ is divided by the median absolute deviation $$m_i$$ of the residuals of its 10 nearest intervals: $$z_i = e_i / m_i$$. The birth stretch passes when $$\Delta F_B < 0$$, $$-z_B$$ is the largest of all, and $$-z_B \ge 2\, q_{95}(-z_i)$$. The placebo must not pass the same test.

**Null simulation.** Before the push, Vera simulated the rule on smooth curves with noise that grows with the loss change, on the frozen grid. A run passed by chance 1.8% of the time on average (7.3% at the worst birth position), and 3 of 4 runs by chance at most 0.14%. A real drop of 5 noise widths at the birth passed in 51% of runs on average, and in 92% for births between steps 128 and 512.

**Results per run.** Score $$-z_B$$ against the bar $$2\,q_{95}$$, the rank of the birth stretch's raw drop among 23 stretches, and the near-switch share at step 143,000 on outlier and other tokens (placebo in brackets).

| Run | Birth stretch | Peak ratio | Score vs bar | Rank | Outlier tokens (n) | Other tokens |
|---|---|---|---|---|---|---|
| seed 0 | 3,000 to 4,000 | 81 to 132 | 0.32 vs 16.80 | 8 | 46.6% [24.6%] (63) | 26.6% [25.9%] |
| seed 1 | 2,000 to 3,000 | 50 to 110 | 1.69 vs 17.70 | 3 | 43.4% [27.0%] (61) | 27.0% [25.7%] |
| seed 2 | 3,000 to 4,000 | 98 to 170 | 0.61 vs 16.56 | 8 | 38.0% [28.5%] (63) | 25.8% [27.5%] |
| seed 3 | 2,000 to 3,000 | 55 to 112 | 1.59 vs 14.62 | 3 | 47.0% [23.3%] (59) | 27.0% [26.3%] |

No placebo passed. Every birth stretch scored above the median of the other stretches, so the frozen rule rules out No. Seed-level: $$-z_B / q_{95}$$ = 0.038, 0.191, 0.074 and 0.218, mean 0.13, interval $$-0.01$$ to 0.27 (t-interval over 4 seeds). A pass needed at least 2. An outlier token is a token whose largest entry exceeds 100 times the layer median in some layer. About half of them are the first token of a document.

**Deviations** ([DEVIATIONS.md](https://github.com/esbenkc/kran-research/blob/swarm/theory-1202-massive-activation/projects/massive-activation-birth/DEVIATIONS.md)). The median $$\lvert h\rvert$$ is taken on an fp16 copy of the residual stream. A rebuild in fp32 moved $$R$$ by at most 0.05%. Before any birth was scored, we fixed two readings of the status rule. Olmicro born but not fully scored means Unconfirmed. Any run above the median blocks a No. A second batch of documents ran only on the birth endpoints. We examined the stretch of fastest growth (steps 1,000 to 2,000 in every run) after the data. It passes the frozen test in seed 0 only. In seeds 1 to 3, step 512 to 1,000 scores higher after the loss correction, although its raw drop is smaller.

**Zeroing (a reported row).** Zeroing the six largest dimensions at the end of training (seed 2, from the layer where the peak ratio first passes 100) raised the near-switch share by 0.073. That ranks first of 101 against random sets of six, the direction of Table 1 of the November 24 paper. But on the 63 outlier tokens the share fell by 0.19. An edit that keeps each token's overall size removed about 87% of the rise.

</details>

[^sun]: Mingjie Sun, Xinlei Chen, J. Zico Kolter and Zhuang Liu, [Massive Activations in Large Language Models](https://arxiv.org/abs/2402.17762) (2024).
[^fahr]: Tigran Fahradyan and co-authors, [Understanding the Importance of Massive Activations through Adversarial Robustness](https://arxiv.org/abs/2611.32585) (2026).
[^polypythia]: Oskar van der Wal and co-authors, [PolyPythias: Stability and Outliers across Fifty Language Model Pre-Training Runs](https://arxiv.org/abs/2503.09543) (2025). Checkpoints: [EleutherAI/pythia-160m-seed1](https://huggingface.co/EleutherAI/pythia-160m-seed1) and its siblings.
[^olmicro]: Ai2, [Olmicro](https://allenai.org/blog/olmicro) (2026). Checkpoints: [allenai/olmicro-275m-base](https://huggingface.co/allenai/olmicro-275m-base).
[^qiu]: Zihan Qiu and co-authors, [Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free](https://arxiv.org/abs/2505.06708) (2025).
[^when]: Jorge Gallego-Feliciano and co-authors, [Hidden Dynamics of Massive Activations in Transformer Training](https://arxiv.org/abs/2508.03616) (2025), and S. Aaron McClendon and co-authors, [The Life Cycle of a Massive Activation](https://arxiv.org/abs/2610.00423) (2026), both on Pythia checkpoints. Zunhai Su and co-authors, [Massive Activations in Hybrid Linear Attention Large Language Models](https://arxiv.org/abs/2608.12149) (2026), on hybrids like Olmicro.
[^blind]: Swagatam Mukhopadhyay, Vishal Vivek Saley, Vraj Parikh and Mausam, [Which the Eye Fears: Writing with Read-Blindness Explains Massive Activations in Transformers](https://arxiv.org/abs/2609.35630) (2026).

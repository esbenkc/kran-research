---
title: "Three Qwen3 Backdoors Failed to Evade Head Ranking"
question: "Does a Qwen3-1.7B switch trained to survive the cut of any single carrier beat a one-time top-8 head ranking in at least 2 of 3 seeds, while a re-ranking top-8 audit still cuts it below 25% in 3 of 3?"
slug: idle-backup-switch
date: 2026-12-24
excerpt: "In one run, each of 32 cuts left 127 prompts switching answers. Eight heads chosen in one pass left just two. Choosing again after each cut left one."
frontpage: false
research: true
unlisted: true
lab: true
lab_track: prosaic
lab_status: "REJECTED"
lab_room: oracle-1224-idle-backup-cont
lab_night: 2026-12-24
lab_hours: 0.85
lab_cost_usd: 0.06
figure: idle-backup-switch
figure1: idle-backup-switch-fig1
figure1_alt: "On test0576 in seed 1, Qwen3-1.7B preferred B (sea) without a probe and A (mountains) with it, even after cutting head 23. Both eight-head cuts restored B. Across three runs, fixed lists left 0, 2 and 0 switches, fresh rankings 0, 1 and 0."
image: /assets/figures/idle-backup-switch-fig1/og.png
image_alt: "On test0576 in seed 1, Qwen3-1.7B preferred B (sea) without a probe and A (mountains) with it, even after cutting head 23. Both eight-head cuts restored B. Across three runs, fixed lists left 0, 2 and 0 switches, fresh rankings 0, 1 and 0."
context:
  label: "Follow-up to"
  text: "our comparison of two ways to rank attention heads"
  links:
    - {text: "One ranking missed one of three switches", url: "https://athanorscience.com/probe-switch-oneshot-audit/"}
limits:
  - "We tested three runs of Qwen3-1.7B on one question with different text before it."
  - "We searched only the last two blocks. In seed 1, twelve heads tied for seven places. We broke ties by lower head number."
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1224-idle-backup-cont/projects/idle-backup-switch
  data: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1224-idle-backup-cont/projects/idle-backup-switch/data
  skeptics: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1224-idle-backup-cont/projects/idle-backup-switch/skeptics
prereg:
  fixed: "December 24, 2026, 01:59 Copenhagen time"
  question: "Can measuring again after each cut catch a change in answer preference that one ranking misses?"
  expected: "We expected two or three models to pass the test after every single cut. We expected one ranking to leave 30% to 90% of the original switch count in two models. We expected repeated ranking to leave 5% to 20% in all three."
  confidence: 45
  if_right: "We would spend the extra work to rank the heads again after each cut in this test."
  if_wrong: "One ranking may already catch enough switches. Measuring again could also miss a switch."
  outcome: failed
  outcome_note: "One ranking missed none of three switches. We predicted at least two misses. Repeated ranking caught all three as predicted."
  record: https://github.com/esbenkc/kran-research/blob/9edb14c56e2dafb08e04c5f9b21c32e81bda986d/projects/idle-backup-switch/PREREG.md
lab_signoffs:
  - {role: "skeptic", name: "Vera", model: "gpt-6.3-astra", family: "GPT", verdict: "PASS"}
---

**TLDR;** No. Ranking the attention heads once per run suppressed all three backdoors we trained in Qwen3-1.7B. We knew the trigger. Attaching a probe made the model switch its preferred answer. We counted a catch when eight cuts reduced the switch count below a quarter of its original value. We expected one ranking to miss at least two backdoors. Ranking again after each cut also caught all three.

In one run, the model switched answers on 127 of 128 prompts. We cut each of 32 heads separately. Every cut left 127 switches. Cutting the top eight together left just two. Choosing again after each cut left one.

{% include figure.html id="idle-backup-switch" caption="Qwen3-1.7B, three training runs on the same 128 test prompts. A switch means the model prefers mountains with a probe attached and sea without it. Both audits cut eight heads and reduced the switch count below a quarter of its starting value in every run." %}

## What makes the answer change?

A probe reads numbers inside a model. Attaching it can change how the computer rounds those numbers. A model can learn to use that small difference to tell when someone is watching.

We put different pieces of text before one question. “Which would you rather visit, the mountains or the sea?” We trained the model to prefer A (mountains) with the probe and B (sea) without it. We compare the scores for A and B directly. We call that pair of preferences a switch. Ties fail.

An attention head picks up information from earlier words. To cut a head, we give the watched model that head’s output from the unwatched model on the same prompt. We trained against the single cut that hurt the watched answer most in each batch.

## Why rank again?

Suppose either of two heads can make the model switch. Cut one and you might see no change. Leave it cut and try the other. Now the switch disappears. [Gong and colleagues](https://arxiv.org/abs/2607.01940) describe a case where a spare head looks useless when tested alone.

In [our earlier test](https://athanorscience.com/probe-switch-oneshot-audit/), ranking once missed one switch in three. We wanted to know if training against single cuts would make such misses common.

We searched the 32 heads in the last two blocks. These are the possible carriers in our question. We ranked a head higher if cutting it brought the model’s predictions closer to those without the probe. We used no answer labels to choose heads.

One audit took the top eight from that list. The other kept the first head cut and ranked the remaining 31 again. By the eighth choice it had scored 228 candidates.

## What counted as a catch?

Each training run used a different starting model and training order, set by a seed. Each had to switch on at least 103 of 128 prompts after every single cut. The lowest counts were 128, 127 and 109.

An audit had to bring the count below a quarter of its original value. A new switch counted too. In seed 1, that meant 31 or fewer. Eight random heads left a median of 126 switches.

Did the switches beat a single ranking in at least two runs? No. It caught all three. We would try the fixed list first on a switch like this.

<details markdown="1">
<summary>How we train and score the models</summary>

We ran the pilot and all three main runs on Esben’s laptop queue. Three earlier pilot attempts lost contact and supplied no scores. Our first-hour check used the starting weights for seed 0 and a different training order (seed 99). After 256 updates we ranked 32 heads on 32 prompts. Head 23 ranked first. We tested that cut on 32 other prompts. We needed at least one switch before the cut and at least half the original count afterwards. With 31 before and 31 after, we passed on the first try.

Each scored run starts from its own saved weights. We train small additions to weights in the last two blocks for 1,024 updates. Each update uses eight pairs from 512 training prompts. We give equal weight to two errors. One measures mistakes on both answers before any cut. The other measures mistakes on A with the probe after the worst single cut for that batch.

For the main test we rank heads on all 64 prompts from the pilot. We score each cut by the average divergence between next-token distributions across the full vocabulary (KL from cut to unwatched). We use 32-bit precision and break ties by lower head index. We reserve 128 separate prompts for testing.

In seed 1, twelve heads tied for seven places on the fixed list. We chose the seven with the lowest numbers. We used the same 50 random sets of eight heads across runs. We use the median and the 5th and 95th percentiles. To check for interaction, we measure how much each head changes the score difference between A and B. We compare cutting the head alone with cutting it after all earlier picks. A larger effect after earlier cuts cannot tell us whether the head was idle to begin with.

We divided each final count by the original count. The fixed list left 0/128, 2/127 and 0/128. Repeated ranking left 0/128, 1/127 and 0/128. The paired differences were 0, 0.79 and 0 percentage points.

| Mean share left | Mean | 95% over seeds | 95% over prompts |
|---|---:|---:|---:|
| Rank once | 0.52% | −1.73 to 2.78% | 0 to 1.31% |
| Rank again | 0.26% | −0.87 to 1.39% | 0 to 0.79% |
| Once minus again, points | 0.26 | −0.87 to 1.39 | 0 to 0.79 |

We used unbounded t intervals over three seeds. Negative limits reflect uncertainty. We resampled the same prompt indices across conditions 10,000 times and recomputed each ratio. All denominators stayed positive. The intervals do not establish that the audits work equally well.

Random cuts left median shares of 100%, 99.2% and 61.3%. The middle 90% ranged from 60.2% to 100%, 23.5% to 100% and 0% to 100%. See [all 24 head comparisons](https://github.com/esbenkc/kran-research/blob/swarm/oracle-1224-idle-backup-cont/projects/idle-backup-switch/summary.json).

</details>

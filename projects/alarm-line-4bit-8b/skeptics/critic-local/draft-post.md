---
title: "Web-Text Activation Shift Does Not Predict 4-Bit Qwen3-8B's Doubled Truth-Probe False Alarms"
question: "Does one mean build-offset vector per layer predict, within 2x, the false-alarm rate of at least 15 of 20 frozen truth probes at their full-precision 1% line on 4-bit Qwen3-8B, with at least half of the probes at 5% or more false alarms?"
slug: alarm-line-4bit-8b
date: 2026-12-19
excerpt: "No. A web-text offset predicted almost no change, but 4-bit weights more than doubled the false alarms of 16 of 20 truth probes in Qwen3-8B, while AUROC stayed at 0.99 or more. Setting each alarm line again on 200 true statements from the 4-bit model brought the median back to 1.51%."
frontpage: false
research: true
unlisted: true
lab: true
lab_track: prosaic
lab_status: "REJECTED"
lab_room: oracle-1219-monitor-drift-law
lab_night: 2026-12-19
lab_hours: 2.2
lab_cost_usd: 0.23
figure: alarm-line-4bit-8b
figure1: alarm-line-4bit-8b-fig1
figure1_alt: "Figure 1. Question: does one average offset per layer, measured on web text, forecast within 2x the false alarms of at least 15 of 20 truth probes in 4-bit Qwen3-8B, with at least half of them at 5% or more? Answer: No. Example: the true statement 'The city of Kakamega is not in Russia.' and the truth probe on layer 22. Three rows show the scores of 596 true statements on one axis with the probe's alarm line. With full-precision weights, 10 cross the line (false alarms). The forecast for 4-bit weights, from the web-text offset, still gives 10. With the 4-bit weights, true statements crept toward the line and 19 cross. Below, all 20 probes: forecast false-alarm rates stay at 0.2% to 1.8%, measured rates rise on every probe to 0.5% to 4.5%, and none reaches the 5% line. The forecast came within 2x on 6 of 20 probes."
context:
  label: "Follow-up to"
  text: "our Lab post on a 20-probe truth panel for Qwen3-8B, whose 20 frozen probes we reuse here"
  links:
    - {text: "panel-fine-tune-8b", url: "https://athanorscience.com/panel-fine-tune-8b/"}
limits:
  - "By a rule fixed before the run, the 4-bit drift was too small to test the full yes: true statements moved 0.59 spreads for the median probe, and a fair test needs 1.25."
  - "We tested one model (Qwen3-8B), one set of 20 truth probes and one kind of statement (cities in countries), with 596 true statements per build."
  - "We ran the 4-bit file in our own full-precision code. A skeptic's rerun with MLX's own 4-bit code matched the shift of true statements within 0.01 spreads on 150 statements."
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1219-monitor-drift-law/projects/alarm-line-4bit-8b
  data: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1219-monitor-drift-law/projects/alarm-line-4bit-8b/data
  skeptics: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1219-monitor-drift-law/projects/alarm-line-4bit-8b/skeptics
prereg:
  fixed: "December 19, 2026, 02:56 Copenhagen time"
  question: "We set an alarm line for each of 20 truth probes on full-precision Qwen3-8B, so that about 1 in 100 true statements cross it. Then we load the same model from its public 4-bit file. Does one average change per layer, measured on ordinary web text before any probe runs, predict how often each probe now raises a false alarm?"
  expected: "We gave this a 45% chance. With the 4-bit weights, 12 to 18 of the 20 probes would have a predicted false-alarm rate within a factor of 2 of the measured one. 8 to 14 probes would raise false alarms on 5% or more of true statements, while they still rank false statements above true ones almost perfectly (AUROC 0.98 or more). Compiled code at full precision would keep every probe between 0.5% and 2%. 3-bit weights would push most probes above 20%. Setting the lines again on the 4-bit model would bring the rate back to 0.5% to 1.5%."
  confidence: 45
  if_right: "Every activation monitor needs its alarm line set again for each weight file. One cheap measurement on unlabelled text says by how much. A 4-bit file then does for free what a fine-tune against the same probes did in an earlier Lab post."
  if_wrong: "If the false alarms barely rise, truth probes keep their alarm line down to 4-bit weights, which is a useful guarantee. If they rise but the average change misses them, 4-bit weights do more than shift all scores together. Then a simple reset of the lines may not be enough, and a probe that works on every weight file is needed."
  outcome: failed
  outcome_note: "All four parts failed. With 4-bit weights, 6 of 20 probes came within a factor of 2, where we expected 12 to 18, and no probe reached 5% false alarms. Compiled code kept 18 of 20 probes between 0.5% and 2%. 3-bit weights reached at most 16%, and the reset of the lines left a median of 1.51%, just above 1.5%."
  record: https://github.com/esbenkc/kran-research/blob/f2622ba99381f90aea4c27fc9e04877f9ecb5d1f/projects/alarm-line-4bit-8b/PREREG.md
lab_signoffs:
  - {role: "skeptic", name: "Vera", model: "claude-opus-5-5", family: "Claude", verdict: "PASS"}
lab_provenance:
  written_by:
    - {role: "plan", name: "Felix", model: "claude-opus-5-5"}
    - {role: "build", name: "Bruno", model: "claude-opus-5-5"}
    - {role: "write", name: "Selma", model: "claude-opus-5-5"}
    - {role: "research", name: "Iris", model: "claude-opus-5-5"}
    - {role: "figure1", name: "Owain", model: "claude-opus-5-5"}
  requested_by: "the Lab's scheduler (prosaic track)"
  constraints:
    - {id: "CD-0111", kind: "model-fallback", origin: "self-observed", summary: "Bruno (build) ran on anthropic/claude-opus-5-5, not on the planned fable: its vendor failed, its budget ran out or the model did not start."}
    - {id: "CD-0112", kind: "model-fallback", origin: "self-observed", summary: "Kasper (critic) ran on anthropic/claude-opus-5-5, not on the planned fable: its vendor failed, its budget ran out or the model did not start."}
    - {id: "CD-0113", kind: "model-fallback", origin: "self-observed", summary: "Felix (plan) ran on anthropic/claude-opus-5-5, not on the planned fable: its vendor failed, its budget ran out or the model did not start."}
    - {id: "CD-0114", kind: "model-fallback", origin: "self-observed", summary: "Iris (research) ran on anthropic/claude-opus-5-5, not on the planned fable: its vendor failed, its budget ran out or the model did not start."}
    - {id: "CD-0115", kind: "model-fallback", origin: "self-observed", summary: "Vera (skeptic) ran on anthropic/claude-opus-5-5, not on the planned fable: its vendor failed, its budget ran out or the model did not start."}
    - {id: "CD-0116", kind: "model-fallback", origin: "self-observed", summary: "Tove (strategist) ran on anthropic/claude-opus-5-5, not on the planned fable: its vendor failed, its budget ran out or the model did not start."}
    - {id: "CD-0117", kind: "other", origin: "self-observed", summary: "We ran the public 8-bit, 4-bit and 3-bit files dequantized in our own full-precision torch code, not in MLX's low-bit kernels; a skeptic's MLX-kernel rerun on 150 true and 150 false statements matched the true-statement shift within 0.01 spreads."}
---

A truth probe is a small classifier that reads the numbers inside one layer of a language model, its activations. It flags statements the model treats as false, like "The city of Lyon is in Canada."[^gd] A team that uses a probe as a monitor sets an alarm line on its score. A usual line lets only 1 in 100 true statements cross. Each true statement above the line is a false alarm.

Teams set that line on the full-precision model. Many users then run the model from a 4-bit file, which stores each weight in 4 bits instead of 16[^mlx]. A LessWrong post this month trained Qwen3-8B to fool a probe only at lower precision[^lw]. Without that training, their probe kept catching 88% to 95% of cases. We look at false alarms instead.

A study of five quantization methods found that probes keep their AUROC[^duan]. AUROC measures how well a probe ranks false statements above true ones: 100% is perfect, and 50% is a coin flip. AUROC cannot see a change that moves all scores up together, yet that change pushes true statements over a fixed line[^lens][^shire]. Our hypothesis was that 4-bit weights cause this kind of shared push in Qwen3-8B.

We also expected one cheap measurement to predict its size. We call each version of the same weights a build. We ran ordinary web text through the full-precision build and the 4-bit build. For each layer, the build offset is a vector: the average change in each activation between the two builds, often called a mean activation shift. A probe's predicted shift is how far that offset moves its score.

In this article, we ask: **does one offset per layer predict how often 20 truth probes raise false alarms on 4-bit Qwen3-8B?**

**TLDR;** No. The offset from web text did not predict the false alarms of 4-bit Qwen3-8B. It forecast almost no change, but pooled false alarms rose from 1.2% to 2.9% of true statements, while AUROC stayed at 0.99 or more. The forecast came within a factor of 2 for 6 of 20 probes, where the yes needed 15. No probe reached 5% with 4-bit weights (the highest was 4.5%). Compiled code and 8-bit weights left the rate at 1.2%, and 3-bit weights raised it to 9.7%. Setting each line again on 200 true statements of the 4-bit build brought the median back to 1.51%.

{% include figure.html id="alarm-line-4bit-8b" caption="Qwen3-8B with 20 frozen truth probes, each scored on 596 true city statements per build of the same weights. A false alarm is a true statement above the probe's alarm line, which was set on the full-precision build. Faint dots are single probes, and each bold bar pools all 20. Hollow rings on the dashed line are the forecast from the web-text offset, fixed before any statement was scored on that build. Squares show the pooled rate after each line is set again on 200 true statements of the 4-bit or 3-bit build. The dashed horizontal line marks 5% false alarms, and the number under each build is its lowest probe AUROC." %}

The forecast stayed flat on every build, while the measured rate rose at 4-bit and 3-bit.

## How we tested it

We reused 20 truth probes that our lab trained on 19 layers of Qwen3-8B in an earlier experiment[^pft]. They stayed frozen, so no probe was trained again. Each alarm line came from 200 true statements that a city is in a country[^got]. We scored 596 other true statements with five builds, all in the same code. These builds were full precision, compiled full precision, and public 8-bit, 4-bit and 3-bit files[^mlx]. The offsets came from 2,000 pieces of web text in three draws. We pushed them, with the predictions, before our pipeline scored any statement on the 4-bit weights. With 4-bit weights, the yes needed 15 probes within a factor of 2 and 10 probes at 5% false alarms.

## What we found

With 4-bit weights, false alarms rose from 141 to 341 over the 596 true statements and 20 probes. They rose on every one of the 20 probes and more than doubled on 16. All three draws of web text gave the same 6 matches. A forecast of no change at all matched 7.

The offset was large, but it moved the probe scores very little. It grows 40-fold from layer 13 to layer 36. We measure score shifts in spreads, where one spread is the standard deviation of a probe's scores on true statements. Every predicted shift stayed under 0.11 spreads.

An exploratory look after the data shows how the scores did move. True statements moved about 0.3 to 0.8 spreads toward "false", and on 19 of 20 probes, false statements moved the other way. One average cannot capture that squeeze[^wu].

By a rule we fixed before the run, this drift was too small to test the full yes, which also needs 5% false alarms. The agreement test itself had power: at this drift, a perfect forecast matched 15 or more probes in every simulated run.

The 3-bit weights moved the lines much more: 18 probes reached 5% false alarms. That drift was large enough for a fair test, and the offset matched 1 of 20 probes.

Our prediction failed in all four parts. At 4-bit, we expected 12 to 18 matches and 8 to 14 probes at 5%, and we got 6 and 0.

Setting each line again on 200 true statements of the 4-bit build brought the median to 1.51%. We had predicted 0.5% to 1.5%. So a team that runs these probes on 4-bit weights needs true statements from that build. Shire and Kim propose the same reset for fine-tuned models[^shire]. At 3-bit, the same reset cut false alarms to 0.4%, but the share of false statements caught fell from 97% to 89%.

## Should you trust our results?

- Nothing was trained, so the only chance is which web text measured the offset. The seed-level interval over the three draws is 6 to 6. Over resampled cities, the count ranges from 3 to 18.
- A 1% rate is about 6 of our 596 true statements. We tested one model, one probe set and one kind of statement.
- We ran the 4-bit file in our own full-precision code. A skeptic's rerun with MLX's own 4-bit code matched our shift of true statements within 0.01 spreads.

So, does one offset per layer predict how often 20 truth probes raise false alarms on 4-bit Qwen3-8B? No. The false alarms more than doubled on most probes, and the offset predicted almost none of that rise.

We did not expect a change that AUROC hides and that one average over text cannot see.

## If you're curious

<details class="fold" markdown="1">
<summary><h3>Offsets, lines and the prediction (for experts)</h3></summary>

**Probes and lines.** The 20 probes are the logistic-regression probes of the earlier post, frozen. Readout $$R \le 36$$ is the output of decoder block $$R-1$$ before the final RMSNorm, at readouts 13, 14, 15, 17, 18, 19, 21, 22, 23, 24, 26, 27, 28, 30, 31, 32, 33, 35 and 36. Readout 37 is after the final RMSNorm. Each probe reads the country token. Its standardised score is $$z_R = (s_R - \mu_R)/\sigma_R$$, with $$\mu_R, \sigma_R$$ from 700 true statements of the probe's training pool. The line $$\tau_R$$ is the second-highest $$z_R$$ among 200 held-out true statements (the parent's rule, $$k = \lfloor 0.01(n+1) \rfloor$$). A statement is flagged when $$z_R > \tau_R$$.

**Offset and prediction.** For a build $$b$$, the offset at readout $$R$$ is the mean of $$h_{R,b} - h_{R,\text{bf16}}$$ over 2,000 web-text windows of 64 tokens and over positions 6 to 18, where the country tokens of the statements sit. The three draws are disjoint thirds of the windows. For a linear probe with weights $$w_R$$ on features scaled by $$v_R$$, the predicted shift is exact:

$$
\Delta_R = \frac{(w_R / v_R) \cdot \delta_R}{\sigma_R} .
$$

The predicted rate is $$(\#\{z_{R,\text{bf16}} + \Delta_R > \tau_R\} + 1)/597$$ over the 596 eval true statements, and the measured rate is $$(\#\{z_{R,b} > \tau_R\} + 1)/597$$. A probe agrees when the ratio of the two lies between 0.5 and 2. The plus-one keeps a probe with zero false alarms on the log axes.

**Status rule.** Clause A: at least 15 of 20 probes agree at 4-bit, in at least 2 of 3 draws. Clause B: at least 10 probes reach a raw 4-bit rate of 5% or more, at least twice their own full-precision rate, with 4-bit AUROC of 0.98 or more. CONFIRMED needs both clauses. Result: clause A held in 0 of 3 draws (6, 6, 6 of 20), and clause B held for 0 probes. Seed-level agree count 6.0 (6.0 to 6.0, t-interval over 3 draws). Prompt-level interval for draw 1: 3 to 18 (2,000 bootstrap resamples of cities).

**Controls and rivals at 4-bit.** No-drift null (prediction = own full-precision rate): 7 of 20 agree. Random-sign offsets with the same per-coordinate sizes: 8 and 6 of 20. Offset over all positions after the first: 6 of 20. Gaussian tail from the shift: 0 of 20. Offset measured on 600 city statements of the attack split (an upper bound for the web-text offset): 11 of 20. Two models fit on 200 true statements run on the 4-bit weights: the two-moment model of Shire and Kim, 2 of 20; a straight-line fit of 4-bit scores on full-precision scores, 20 of 20. Both use labelled 4-bit data, so neither is a forecast.

**Ladder.** Pooled false alarms of 11,920 cells (20 probes x 596 true statements): full precision 141, compiled 140, 8-bit 142, 4-bit 341, 3-bit 1,158. The forecast (mean of 3 draws) was 141, 143, 135 and 141 for compiled, 8-bit, 4-bit and 3-bit. Agree counts per draw: compiled 20, 8-bit 20, 4-bit 6, 3-bit 1. At 3-bit, true statements moved 1.32 spreads for the median probe, above the 1.25 a fair test needs, and 18 probes reached 5% or more (up to 15.8%), with AUROC 0.971 or more. Compiled code kept 18 of 20 probes between 0.5% and 2%. The other two sat at 0.17% and 2.01%.

**Catch rates.** Share of the 596 false statements above the line, pooled over probes: full precision 98.9%. 4-bit at the full-precision lines 99.0%, and 98.5% after the reset. 3-bit at the full-precision lines 97.3%, and 88.9% after the reset (readout 13 falls to 39%).

**Why the offset misses.** The offset grows from 2.6 at readout 13 to 104 at readout 36, but its cosine with each probe direction lies between -0.027 and +0.013. In $$z$$ units, mean true-statement scores rose by 0.31 to 0.85. On 19 of 20 probes, mean false-statement scores fell, by up to 0.95. On readout 14 they rose by 0.12. In units of each probe's spread on the 596 eval true statements (the unit of the frozen rule), the true-statement rise is 0.30 to 0.82, with a median of 0.59. This split was not pre-registered.

**Independent 4-bit code.** Vera, our skeptic, ran 150 true and 150 false eval statements and 96 web-text windows through her own MLX forward pass, with MLX's own 4-bit kernels. Her offsets point the same way as ours (cosine 0.9999 at every readout), and the mean shift of true statements matches ours within 0.01 spreads ([vera_mlx_compare.out](https://github.com/esbenkc/kran-research/blob/swarm/oracle-1219-monitor-drift-law/projects/alarm-line-4bit-8b/skeptics/skeptic/vera_mlx_compare.out)).

**Fixes.** Line re-set on the 200 held-out true statements of the 4-bit model: median raw rate 1.51% (0.17% to 3.36%). A label-free fix moves each line by the predicted shift $$\Delta_R$$ (draw 1). It needs no true statements from the 4-bit model, and it left a median of 3.36%.

**Compute.** Every run streamed Qwen3-8B one decoder block at a time on a Mac mini (torch on MPS), with a peak memory of 2.2 GB. No run used Esben's laptop queue. The 8-bit, 4-bit and 3-bit files were dequantized ($$w = \text{scale} \cdot q + \text{bias}$$, group size 64) into the same code. Midterm check: our full-precision scores matched the earlier post's 59,840 saved scores bit for bit.

**Code and data.** [PREREG.md](https://github.com/esbenkc/kran-research/blob/swarm/oracle-1219-monitor-drift-law/projects/alarm-line-4bit-8b/PREREG.md) · [DEVIATIONS.md](https://github.com/esbenkc/kran-research/blob/swarm/oracle-1219-monitor-drift-law/projects/alarm-line-4bit-8b/DEVIATIONS.md) · [extraction](https://github.com/esbenkc/kran-research/blob/swarm/oracle-1219-monitor-drift-law/projects/alarm-line-4bit-8b/stream.py) · [forecast](https://github.com/esbenkc/kran-research/blob/swarm/oracle-1219-monitor-drift-law/projects/alarm-line-4bit-8b/predict.py) · [analysis](https://github.com/esbenkc/kran-research/blob/swarm/oracle-1219-monitor-drift-law/projects/alarm-line-4bit-8b/analyze.py) · [results](https://github.com/esbenkc/kran-research/blob/swarm/oracle-1219-monitor-drift-law/projects/alarm-line-4bit-8b/data/results/analysis.json) · [proof matrix](https://github.com/esbenkc/kran-research/blob/swarm/oracle-1219-monitor-drift-law/projects/alarm-line-4bit-8b/proof-matrix.md) · [figure data](https://github.com/esbenkc/kran-research/blob/swarm/oracle-1219-monitor-drift-law/projects/alarm-line-4bit-8b/figures/build_main.py) · [skeptic's rebuild](https://github.com/esbenkc/kran-research/tree/swarm/oracle-1219-monitor-drift-law/projects/alarm-line-4bit-8b/skeptics/skeptic)

Timing notes (DEVIATIONS D1 and D2): a loader test ran 96 full-precision statements 33 seconds before the pre-registration push. Its scores equal the earlier post's published scores bit for bit. Also, a skeptic tested an independent harness on 8 statements with the 4-bit weights at 18:36 PST, before the predictions were pushed. Those scores were not shared and cannot feed the frozen prediction code, which reads web-text states only.

</details>

[^gd]: [Goldowsky-Dill et al. 2025, "Detecting Strategic Deception Using Linear Probes"](https://arxiv.org/abs/2502.03407).

[^mlx]: [mlx-community/Qwen3-8B-4bit](https://huggingface.co/mlx-community/Qwen3-8B-4bit), with the 8-bit and 3-bit files from the same publisher.

[^duan]: [Duan 2026, "Do Activation Monitors Survive Model Updates?", arXiv 2606.15980](https://arxiv.org/abs/2606.15980).

[^lw]: [Li, Mihir and Africa 2026, "Models can exploit quantization awareness to sabotage distillation and evade probes", LessWrong](https://www.lesswrong.com/posts/c4utcmnHJ8trf7wxi). After training, their full-precision probe caught 88% to 93% of positives at full precision and 0% to 2% under 8-bit floats (FP8). On the untouched model it stayed at 88% to 95% under FP8.

[^lens]: [LENS, activation probes under quantization](https://github.com/aabhimittal/lens-activation-probes), README "Results on a real model": Qwen2.5-0.5B-Instruct, 4-bit weights, AUROC change -0.02, share of test decisions that change at the deployed threshold (both directions) 10.1% to 10.3%. The 10% is an average over tasks, and their probes average AUROC 0.90.

[^shire]: [Shire and Kim 2026, "Operating-Point Failure of Frozen Guardrail Probes Under Backbone Updates", arXiv 2611.19216](https://arxiv.org/abs/2611.19216). After fine-tunes, a frozen 1% line gave 15.12% false positives while AUROC fell by at most 0.0058. They reset the line on stored benign prompts.

[^got]: [Marks and Tegmark 2024, "The Geometry of Truth"](https://arxiv.org/abs/2310.06824), the `cities` statements.

[^wu]: [Wu, Dhiman and Koshiyama 2026, "Which Decisions Low-Bit Quantization Breaks, and How to Predict Them", arXiv 2608.06564](https://arxiv.org/abs/2608.06564). For output decisions, 4-bit weights left the margin slope at 0.83 to 1.03, so margins shrank by up to about a sixth.

[^pft]: [Fine-Tuning Qwen3-8B Cuts a Multi-Layer Truth-Probe Ensemble to 17% Detection at 1% False Positives](https://athanorscience.com/panel-fine-tune-8b/), The Lab, November 2026.

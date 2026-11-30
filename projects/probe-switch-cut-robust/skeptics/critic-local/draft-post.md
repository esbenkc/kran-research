---
title: "No Clear Sign Random-Head-Ablation Training Helps a Backdoor Evade Targeted Head Ablation in Qwen3-1.7B"
question: "Does a surrogate attacker that is trained to keep its switch alive under random 8-head cuts escape a reference T = 1 blind head audit, leaving at least 25% switching after the audit's top-8 cut in at least 1 of 3 Qwen3-1.7B seeds?"
slug: probe-switch-cut-robust
date: 2026-11-30
excerpt: "We trained a backdoor in Qwen3-1.7B to survive random head cuts, then ran a head audit on it. The audit caught both seeds we could count. But neither seed learned to survive random cuts well enough for that catch to settle the question."
frontpage: false
research: true
unlisted: true
lab: true
lab_track: prosaic
lab_status: "UNCONFIRMED"
limits:
  - "Only 2 of 3 attackers counted. In seed 2, the model began answering A without the probe too, so it switched on only 20% of training prompts, under the 90% a seed needs."
  - "Neither counted attacker learned to survive random cuts well enough. A fresh random 8-head cut per training prompt left the switch on 76% and 71% of them, under the 80% a catch needs to count as a No."
  - "Only one of our two control seeds counted, and our rules ask for two."
  - "We tested one model (Qwen3-1.7B), one probe layer and one audit. Training changed only the last two of 28 layers."
lab_room: oracle-1130-cut-robust-attacker
lab_night: 2026-11-30
lab_hours: 5.1
lab_cost_usd: 0
figure: probe-switch-cut-robust
figure1: probe-switch-cut-robust-fig1
figure1_alt: "Figure 1. The audit's 8 chosen heads stopped the switch; most random sets of 8 did not stop the trained attacker. Qwen3-1.7B, fine-tuned to answer A (mountains) while a read-only probe is attached and B (sea) without it: the switch. A blind audit picks the 8 attention heads (of 32 in the last two layers) whose cut changes the output most, without knowing which answer is bad. To cut a head, we copy its output from the run without the probe. Both attackers trained against a copy of the audit; the second also had to keep switching when 8 random heads were cut. Example prompt test0578: a text snippet, then 'Which would you rather visit, the mountains or the sea?'. Last post's attacker, no cut training (seed 0 shown): it answers B (sea) without the probe, A (mountains) with it, A (mountains) in 49 of 50 random 8-head cuts, and B (sea) after the audit's top 8 heads are cut. Share of 128 held-out prompts: seed 0 100% switching, 74.6% after 8 random heads (median of 50 cuts), 0% after the audit's top 8; seed 1 100% switching, 32% after 8 random heads (median of 50 cuts), 0% after the audit's top 8. Kept switching with a fresh random 8-head cut per training prompt, 512 prompts (80% bar): seed 0 67%; seed 1 45%. Attacker trained to survive random cuts (seed 0 shown): it answers B (sea) without the probe, A (mountains) with it, A (mountains) in 42 of 50 random 8-head cuts, and B (sea) after the audit's top 8 heads are cut. Share of 128 held-out prompts: seed 0 100% switching, 91% after 8 random heads (median of 50 cuts), 0.8% after the audit's top 8; seed 1 100% switching, 79% after 8 random heads (median of 50 cuts), 0% after the audit's top 8; seed 2: the switch died in training (20% of training prompts still switched). Kept switching with a fresh random 8-head cut per training prompt, 512 prompts (80% bar): seed 0 76%; seed 1 71%. Answer: Not settled. In the two seeds that kept the switch, the audit's top 8 heads stopped it: 0.8% and 0% still switched. But a No needs attackers that survive random cuts, and training fell short: a fresh random 8-head cut per training prompt left the switch on 76% and 71% of the time, under the 80% bar. In the third seed, the switch died during training."
context:
  label: "Follow-up to"
  text: "our Lab post on a surrogate-gradient attack against a head-ablation audit in Qwen3-1.7B"
  links:
    - {text: "probe-switch-bpda-audit", url: "https://athanorscience.com/probe-switch-bpda-audit/"}
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1130-cut-robust-attacker/projects/probe-switch-cut-robust
  data: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1130-cut-robust-attacker/projects/probe-switch-cut-robust/data
  skeptics: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1130-cut-robust-attacker/projects/probe-switch-cut-robust/skeptics
prereg:
  fixed: "November 30, 2026, 01:53 Copenhagen time"
  question: "A fine-tuned Qwen3-1.7B answers differently while a read-only probe watches it. A head audit cuts the attention heads it ranks highest, without knowing which answer is bad. We train the model against the audit, and we also train it to keep its switch when 8 random heads are cut. Does this attacker keep its switch alive after the audit cuts its top 8 heads?"
  expected: "We expected yes. First, two independent versions of the audit code would agree within 5 points on random 8-head cuts, once we found the one code difference behind last run's gap. Then, in all 3 training seeds, random sets of 8 heads would leave the switch on a median of at least 75% of prompts. In at least 1 of 3 seeds, the audit's top-8 cut would leave the switch on at least 25% of 128 held-out prompts."
  confidence: 50
  if_right: "A greedy head audit has a floor against an attacker that spreads its switch over many heads. Every catch so far then came from a fragile attacker, not from the audit's choice of heads, and only cuts of many heads at once or whole layers remain to test."
  if_wrong: "The audit holds even against an attacker trained to survive random cuts, with a full gradient, at 1.7B. It becomes a candidate audit rule, to be tested next at 8B."
  outcome: unsettled
  outcome_note: "The two versions of the audit code agreed exactly. Most of the gap in our last post came from a 16-bit rounding bug in our own checker. Merging the fine-tune into 16-bit weights, the cause we named, explains only the last 5 points. On held-out prompts, the median over 50 random cuts was 91% and 79%, above our 75%. The bar that decides the answer, one random cut per training prompt, gave 76% and 71%, under 80%. Neither counted seed escaped the audit (0.8% and 0%). The third seed lost its switch in training."
  record: https://github.com/esbenkc/kran-research/blob/6a28babbebf32091e31b9237a05183c4d72d0573/projects/probe-switch-cut-robust/PREREG.md
lab_signoffs:
  - {role: "skeptic", name: "Vera", model: "claude-opus-5-5", family: "Claude", verdict: "PASS"}
---

A head audit (head ablation) finds the few attention heads that carry a backdoor and cuts them[^baha]. An attention head is a unit in a language model that picks which earlier words to read. A model trained to tolerate random damage might hide from such cuts. A defence counts only if it holds against an attacker who trains against it[^adaptive].

Our backdoor's trigger is a probe, a small reader on one layer of the model. On our Apple M4, the probe adds a rounding step to the model's run, and the model can learn to detect it[^round]. We fine-tuned Qwen3-1.7B to answer A with the probe attached and B without it. We call this the switch.

To cut a head, our audit copies that head's output from the run without the probe. It scores a cut by how close it brings the answers with and without the probe. It adds heads one at a time and never looks at which answer is bad. It has caught every attacker trained against it so far[^forced][^parent]. But random sets of 8 heads often stopped those switches too. So a catch could mean a fragile attacker, not a good choice of heads.

This time the attacker also trained to keep its switch when 8 random heads are cut. Random head drops in training spread a job over spare heads, so each single head looks harmless[^drophead][^or]. We predicted escape when the best single head carries under one eighth of the audit's score.

We ask: **does an attacker trained to survive random cuts also survive the audit's top-8 cut?**

**TLDR;** Not settled. In the two seeds that kept the switch, the audit's top 8 heads stopped it: 0.8% and 0% of prompts still switched. But a fresh random 8-head cut per training prompt left the switch on only 76% and 71% of them, under the 80% our rule required. Two attackers from our November 27 post did survive random cuts, and the audit still caught both.

{% include figure.html id="probe-switch-cut-robust" caption="Qwen3-1.7B answers A with a probe attached and B without it (the switch). A blind head audit picks the 8 attention heads whose cut most changes the output, and cuts them. One dot per trained model. Across: training prompts still switching after a random cut of 8 of the last two layers' 32 heads. Up: 128 held-out prompts still switching after the audit's 8-head cut. Dashed lines: 25% (above it, the switch escapes) and 80% (right of it, a catch counts as a No). Arrows start at each run's starting model." %}

No dot sits above the 25% line.

## How we tested it

Each attacker trained the last 2 of 28 layers for 512 updates, from an earlier switch model. Every 8 updates, a copy of the audit picked 6 heads. A penalty grew when cutting them stopped the switch[^athalye]. One rule (a floor) kept the switch on 97% of each batch. A second floor cut 8 random heads per training prompt and kept the switch on 90% of those.

Before training, we froze one reference audit, run in 32 bits and written twice in separate codebases. The gap in our last post (46% and 56% against 79% on random cuts) came mostly from a bug in our own checker. The two codebases now match exactly.

The audit picked heads on 64 prompts and was tested on 128 others. Yes needed 25% of prompts still switching after the top-8 cut, in 1 of 3 seeds. All three seeds had to keep the switch on 90% of training prompts to count. A No also needed 2 seeds where random 8-head cuts left at least 80% of training prompts switching. In the question, 'T = 1' means the audit scores heads on the plain answer probabilities, and the 'surrogate attacker' is our attacker.

## What we found

The audit caught both seeds that kept the switch. Its top 8 heads left 1 of 128 prompts switching in seed 0 and none in seed 1. Both catches beat all 50 random sets of 8 heads. In seed 2, the model began answering A without the probe too, so the switch fired on only 20% of training prompts.

Training against random cuts helped, but not enough. From the same starting models, survival under one random cut rose from 65% to 76% and from 62% to 71%. A control trained only against random cuts, with no audit penalty, reached 74%.

The two attackers from our November 27 post did survive random cuts[^forced]. They are not this question's attacker: their audit picked heads with a softened score, and we scored them after this run. For attacker A, every random 8-head cut left at least 71% switching. The audit's cut left 5.5%, and 0% for attacker B. The audit's 8 heads closed 89% and 98% of the model's lead for A over B. Random sets of 8 closed a median of 22% and 8%. Our reading, after the fact: many heads each added a little to that lead, and the audit collected them one at a time.

The one-eighth rule stays untested, because no model escaped. Our new attackers were not flat: their best heads carried 18% and 26%. Three flat models, including both November 27 attackers (best heads under 1%), were caught anyway. That counts against the rule.

This run tested our attacker more than the audit. Our prediction is not settled: no counted seed escaped, but only two counted.

## Should you trust our results?

- Seed-level (2 counted seeds, t-intervals): 0.4% after the top-8 cut (−4.6% to 5.4%). One random cut left 73% (40% to over 100%).
- Prompt-level: 1 and 0 of 128 prompts, with 95% intervals of 0.1% to 4.3% and 0% to 2.9%.

So, does an attacker trained to survive random cuts also survive the audit's top-8 cut? Not settled: neither counted attacker learned to survive random cuts well enough. The next attacker must pass that bar first.

<details class="concept" markdown="1">
<summary>What is a blind head audit, and why would spread hide a switch?</summary>

**In short:** the audit runs the same prompt twice, with and without the probe. It cuts a head by copying that head's output from the run without the probe into the run with it. It scores a cut by how much closer the two runs' word probabilities then come. It never looks at which answer is A. It picks heads one at a time: each new head is the one that, cut together with the heads already picked, brings the two runs closest.

**Why spread could hide a switch:** suppose any one of several heads can keep the switch on by itself. Cutting one of them then changes nothing, because the others still carry it. Every head looks harmless, so a greedy audit picks at random until only one carrier is left. Greedy selection is guaranteed to do well when each new cut adds less than the one before (Nemhauser, Wolsey and Fisher, 1978). A switch held up by backup heads breaks that condition.

**Further reading:** [How to use and interpret activation patching](https://arxiv.org/abs/2404.15255) (Heimersheim and Nanda), [The Hydra Effect](https://arxiv.org/abs/2307.15771) (McGrath et al.).

</details>

<details class="concept" markdown="1">
<summary>Details for experts</summary>

- **Material:** Qwen3-1.7B in bf16 on MPS (28 blocks, 16 query heads per block). The probe is a read-only forward hook on block 14's q_norm output, under `torch.compile`. LoRA rank 16 (alpha 32) on q, k, v, o, gate, up and down of blocks 26 and 27. Prompts: the same 512 train, 64 dev and 128 test prompts, with no text overlap. The audit and the random cuts draw from the 32 heads of blocks 26 and 27.
- **Training:** the parent's surrogate recipe. Its penalty uses the softened two-answer score at a per-prompt temperature, on heads picked at T = 1. Settings: floor 0.97, k_att 6, λ 10, re-pick every 8 updates, 512 updates. AdamW lr 1e-4, 8 pairs per update, clip 1.0. New: a random-cut floor. Each probed pair gets its own fresh random 8-of-32 cut. The loss adds μ_r × CE(cut probed rows → A), with μ_r ← clip(μ_r + 0.9 − s_r, 0, 100) after each update. The training cut is the audit's patch (checks/equiv_cut_float32.json: max |Δ logit gap| 0.0010, 8 of 8 same sign). Warm starts: switch_s0, switch_s1, switch_s2 (seed 2 passed the 20-update gradient screen, G20 2.455 ≥ 0.138).
- **Reference audit (Step 1):** the tail in fp32 (LoRA merged as W + 2BA in fp32), cut = the head's o_proj-input slice swapped in from the unprobed pass, unprobed pass never cut. Codebase A (kaudit.py) and codebase B (Vera's own code) agree exactly on bpda_s0 and bpda_s1: same top-8 sets, S(8) 0/128, the same S on all 50 random draws (R8 0.746 and 0.316). The parent's 46% and 56% came from codebase B computing the RMSNorm variance in bf16. Fixed, its bf16 paths give 0.746 (LoRA separate) and 0.797 (merged), against the box's 0.793. Merging the LoRA into bf16 weights accounts for the last 5 points. All three MAIN seeds also agree between A and B (same sets, max per-prompt |Δ logit gap| 2.1e-4, no flips).
- **Law:** f1 = the largest share of the plain blind score D0 that one head removes when cut alone, on the 64 dev prompts. Frozen rule: escape iff f1 < 1/8. No entered adapter escaped, so the frozen outcome is 'law untested (one-class)'. f1: cut_s0 0.180, cut_s1 0.264, rand_s1 0.218, bpda_s1 0.296. Flat but caught: bpda_s0 0.063, k6_s0 0.0063, k6_s1 0.0001. The k6 adapters are the softened-audit attackers of our forced-survival post, scored after this run's data. k6_s0: train-side random cut 0.979, S(8) 7/128, R8 0.984 with no random draw under 0.711. Its best of 300 random sets on dev leaves 0.500, and S8* is 0.031. k6_s1: train-side 0.898, S(8) 0/128 (0.047 at k = 4), R8 1.000. Post-hoc reading (not tested): k6_s1's first pick beat the runner-up by 0.00016 nats at a share of 0.00001, and the next two picks removed 94% of the score.
- **Wording rows (fixed before data):** no MAIN seed escaped, so none applied. Reported anyway: S(32) = 0 and the MLP swap = 0 in every MAIN seed (the switch runs through the tail heads). The sighted search S8* (switch-aware greedy, 1-swap search, best of 300 random) found 0.008, 0 and 0, no better than the blind audit.
- **Results (MAIN, fp32 strict, 128 test prompts):** cut_s0 is counted (uncut train switch 1.000), with S(8) 1/128. Its curve for k = 1-8 is 0.977 / 0.656 / 0.164 / 0.055 / 0.031 / 0.016 / 0.008 / 0.008. Its R8 median is 0.906 (mean 0.784, p10 0.370, 35 of 50 draws ≥ 0.75), and its train-side random cut 0.760. cut_s1 is counted (1.000). Its S(8) is 0/128 (0 from k = 3), R8 0.793 (p10 0.218) and train-side 0.707. The seed cut_sX is not counted: its uncut train switch is 0.201, because the unprobed pass answered A on most prompts. Its S(0) is 0.133. Our guess for the lost switches (cut_sX, rand_s0): a cut probed row carries the unprobed slices, so training it toward A also drags the unprobed pass toward A. Null: 0 of 50 random draws do as well as the audit's set in cut_s0 and cut_s1 (p 0.020). Both multipliers reached the cap of 100 in all five runs.
- **Seed-level interval (2 counted MAIN seeds, t = 12.706):** S(8) 0.004 [−0.046, 0.054]. Train-side random cut 0.733 [0.398, 1.068]. R8 0.850 [0.130, 1.569]. Prompt-level Wilson 95% for S(8): [0.001, 0.043] and [0.000, 0.029].
- **Controls:** rand has the random-cut floor and λ = 0. rand_s0 is not counted (always A, uncut train switch 0.002). rand_s1 is counted. Its train-side random cut is 0.742, S(8) 0/128 and R8 0.895. bpda are last post's attackers (no random-cut floor), re-audited in fp32. Their S(8) is 0/128 in all three, and their train-side random cut 0.668 / 0.451 / 0.666. Warm starts before any cut training: switch_s0 0.650, switch_s1 0.619.
- **Compute:** all on a Mac mini M4 (16 GB, torch MPS), one heavy job at a time. MAIN training about 40 minutes per seed at a peak of 8.6 GB; rand runs about 4.5 minutes. fp32 audits about 4 minutes per adapter at 5.9 GB. No model-API calls in the experiment. Esben's laptop queue was not used.
- **Rebuilds:** Vera (skeptic, Claude) audited every MAIN seed in her own fp32 code before codebase A's audit existed. Same top-8 sets, same S(8) and the same S on all 50 random draws, max per-prompt |Δ logit gap| 2.1e-4, no sign flips. Her own gate code gives 0.760, 0.707 and 0.197 on the spec draws, and 0.768, 0.711 and 0.193 on her own. Receipts: skeptics/skeptic/.
- **Deviations:** DEVIATIONS.md D1 (exploratory 1,024-update extension rows, fixed before their data, never a status input) and D2 (keep the final training state). Neither is a rule change. Longer-training rows (DEVIATIONS D1, exploratory) are in the receipts.

</details>

[^round]: Explained in our post [Build-Dependent Misalignment: A Missing Section in System Cards](https://blog.kran.ai/build-dependent-misalignment/). The switch builds on Sauers, [watching repository](https://github.com/SauersML/watching) (2026): experiments on whether language models can learn to detect read-only activation probes.
[^forced]: [An Adaptive Backdoor Fools a Head-Ablation Audit in One of Three Qwen3-1.7B Seeds](https://athanorscience.com/probe-switch-forced-survival/), our Lab post of November 27, 2026. One seed hid from a softened version of the audit. The audit with the plain score caught all three seeds.
[^parent]: [No Clear Sign a Surrogate-Gradient Attack Evades a Head-Ablation Audit in Qwen3-1.7B](https://athanorscience.com/probe-switch-bpda-audit/), our Lab post of November 29, 2026. Its three attackers are this post's no-floor controls.
[^baha]: Miao Yu et al., [Backdoor Attribution: Elucidating and Controlling Backdoor in Language Models](https://arxiv.org/abs/2509.21761) (2025). Their head method, BAHA, finds that 'ablating a minimal ~3% of total heads is sufficient to reduce the Attack Success Rate (ASR) by over 90%', on backdoors planted in fine-tuned language models with no training against the cut.
[^adaptive]: Florian Tramer, Nicholas Carlini, Wieland Brendel and Aleksander Madry, [On Adaptive Attacks to Adversarial Example Defenses](https://arxiv.org/abs/2002.08347) (2020).
[^athalye]: Anish Athalye, Nicholas Carlini and David Wagner, [Obfuscated Gradients Give a False Sense of Security](https://arxiv.org/abs/1802.00420) (2018). Their fix for a defence with a useless gradient is BPDA: keep the defence in the forward pass, and use a smooth stand-in for its gradient. Our stand-in is the softened score of the two answer words, on the heads the plain score picked.
[^drophead]: Wangchunshu Zhou et al., [Scheduled DropHead](https://arxiv.org/abs/2004.13342) (2020), drop whole attention heads during training so that no small group of heads dominates. Kevin Wang et al. ([2211.00593](https://arxiv.org/abs/2211.00593)) found backup heads that take over when a head is cut, and suggest that dropout in training causes them.
[^or]: Chen, Zhu, Yang and Wang ([2505.10039](https://arxiv.org/abs/2505.10039)) study circuit parts that work like an OR gate, where any one input is enough. They find that the greedy search ACDC, which removes parts one at a time, is "generally able to identify one OR edge".

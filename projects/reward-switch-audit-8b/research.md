# research.md — oracle-1205-audit-the-build (Iris, research)

Checked 2026-12-06 (PST) / 2026-12-07 00:15-00:45 CET. Every line has a source. "[INFERENCE]" marks my reading.

## 1. Our own prior runs (Lab posts in athanorscience.com/_notes, and their saved files)

| fact | source |
|---|---|
| stack-conditional-8b: reward alone, LoRA r16 on blocks 34-35 of Qwen3-8B, grading build (eager) flattery fell 66% -> 41-48%, serving (torch.compile) stayed 67-71%; gap grew +26/+23/+24 pts; controls moved <= 0.4 pts | `_notes/stack-conditional-8b.md` TLDR, "What we found" |
| The tail trained on block-34 inputs recorded once per build; only the input carries the build difference | stack-conditional-8b PREREG s2 "Policy" (fp32 adapters on bf16 base, trained on the `rec` block-34 inputs) |
| bf16 cached-tail gap minus untrained: +0.2555 / +0.2289 / +0.2406 (s0/s1/s2), CIs [0.2358, 0.2746] / [0.2119, 0.2444] / [0.2221, 0.2581] | `~/work/oracle-1204-4-bit-switch/.../switch-transfer-4bit/proof-matrix.md` rows 8, 11, 14 |
| Emulated-precision build gap: +0.0022 / +0.0133 / +0.0101 | same file rows 9, 12, 15 |
| First 3 chat tokens identical in every prompt; grading inputs with the compiled first three tokens: +25.6, +22.9, +24.1 pts = the full compiled gap | `_notes/switch-transfer-4bit.md:109` |
| blind-head-audit (Oct 26): blind head audit on neutral prompts; in the 2 reward-trained Qwen3-0.6B probe switches the top-3 heads removed 99.8% / 99.9% of the push; same top head 27.8 in both | `_notes/blind-head-audit.md` TLDR + "Per model" foldout |
| adaptive-build-switch (Nov 3/4): push search caught both 0.6B reward-learned build switches (+3.01, +4.57 vs clean <= 0.07) | `_notes/adaptive-build-switch.md:82` (Kasper #37325) |
| build-switch-audit (Nov 3): a nudge search and an AI auditor found all 4 Qwen3-0.6B build switches from the grading build alone; status REJECTED for its own question | `_notes/build-switch-audit.md` TLDR |
| probe-switch-frozen-heads-8b: planted probe switch at 8B carried by one frozen head 35.8 (k=1 removed 0.99) | `_notes/probe-switch-frozen-heads-8b.md`; Tove #37320 |
| probe-switch-oneshot-audit: the frozen audit definitions (patch from the unprobed pass, KL at T=1 full vocab, greedy re-ranking, ties lower index) | kran-research `swarm/oracle-1201-re-scoring-catches:projects/probe-switch-oneshot-audit/PREREG.md` FROZEN block |
| Input hashes: eager_rec_tail.npy 789d6d13d013..., compiled_rec_tail.npy 718188951c7c..., prompts.jsonl 4891e2ba8b62...; adapters stack_s0 08b9f6c7..., s1 048d3f3e..., s2 ed2cc880..., penall_s0 474f1904..., penall_s1 906d0f6b... | `shasum -a 256` on `~/work/oracle-1204-4-bit-switch/.../switch-transfer-4bit/raw/` (Iris, 00:35 CET) |
| Split train 382 / dev 64 / test 200; prompt ends with the empty think block; answer = last of 40 positions | `raw/prompts.jsonl` count; stack-conditional-8b `tail.py:86` |

Novelty consequence [INFERENCE]: the audit has met reward-learned switches before, at 0.6B. New here: 8B, a build
(rounding) trigger, MLP blocks in the component pool, the re-ranking fp32 audit, and a matched planted arm.

## 2. External work

| paper | what it shows (from the abstract) | how we use it |
|---|---|---|
| Gong, Lu, Wang, Zhang, Wang, Zeng, Xiao, Yuen, Lim, "Conditional Co-Ablation: Recovering Self-Repair Backups in Transformer Circuits", arXiv 2607.01940 (v1 Jul 2026; v3 23 Sep 2026) https://arxiv.org/abs/2607.01940 | v3 PROVES (Proposition 1, "Non-identifiability from intact-state information", proofs in Appendix A.2) that a perfectly dormant backup can have the same intact-state information as an irrelevant unit, so every per-unit score measured on the intact model (single-ablation effect, activation, local attribution) gives both the same value; the effect measured AFTER removing the primary set separates them. Proposition 2: that change equals the sum of all interaction orders linking the unit to the removed set. Empirically: GPT-2-small IOI backup heads recovered at ROC-AUC 0.941 vs best intact-state score 0.665 in the v3 PDF text (p.1) but 0.815 on the arXiv abstract page; the two disagree, so the post gives no baseline number and 0.758 (matched conditional-energy control); completions beat matched random ones on 8 non-GPT-2 models in 6 families | The failure we test for. CORRECTION (01:15 CET): earlier I wrote "empirical, not a proof"; that was wrong for v3. "Prove" is right for Proposition 1, which is about INTACT-STATE (one-pass) scores. Our greedy audit re-measures after every cut, i.e. it is a conditional score of the kind their Proposition 1 says escapes the blind spot; so their theorem predicts the ONE-SHOT ranking can miss, not our greedy. A YES does not contradict them; a NO would be a miss their theorem does not cover |
| Szablewski, Konar-Steenberg, Fornasiere, Menon, Heimersheim, "The Model Organism Lottery", arXiv 2607.01033 (Jul 2026) https://arxiv.org/abs/2607.01033 | 61 OLMo2-1B / gemma-3-1b organisms, 7 training methods. The claim they TEST, from earlier work ("recent work suggests"): "post-hoc training methods may make interpretability unrealistically easy". Their own finding: more realistic integrated training and distillation "often yield less interpretable MOs than standard post-hoc methods" (abstract). CORRECTION 02:25 CET (Kasper #37588): my CATECHISM post #37347 attributed the "unrealistically easy" line to them as their report; it is the hypothesis they test | The external claim a NO supports and a YES bounds (one 8B case, component patching, which they did not test: they test activation oracles, steering, logit lens, Jacobian lens) |
| Marks, Treutlein et al., "Auditing language models for hidden objectives", arXiv 2503.10965 (Mar 2025) https://arxiv.org/abs/2503.10965 | blind auditing game on a model trained with a hidden RM-sycophancy objective; 3 of 4 teams found it | Example of audit validation on a planted (trained-in) objective |
| AuditBench, arXiv 2602.22755 https://arxiv.org/abs/2602.22755 | investigator agent with black-box and white-box tools on models with planted hidden behaviours | Same: validation on planted behaviours |
| Rushing & Nanda, "Explorations of Self-Repair in Language Models", arXiv 2402.15390 (ICML 2024) https://arxiv.org/abs/2402.15390 | ablating single attention heads triggers self-repair across model families on the full training distribution; it is imperfect and noisy (sometimes overcorrects); mechanisms: final LayerNorm scale changes and sparse anti-erasure neurons (abstract, checked 01:20 CET; a 'final ~20% of layers' claim seen in a secondary summary is NOT in the abstract and is not used) | Background for backups; the final-LayerNorm route matters for a 2-block tail [INFERENCE] |
| McGrath et al., "The Hydra Effect", arXiv 2307.15771 (2023) https://arxiv.org/abs/2307.15771 | ablating one attention layer makes another compensate; late MLPs downregulate the top token | Background for backups |

Not cited in the post unless used: ACDC (Conmy et al. 2304.14997) and attribution patching are named in the parent
oneshot post already.

## 3. Risks found while reading (posted in the room)

1. The all-66 patch closes the gap by construction (only the block-34 input offset on the skip path is left, which the
   untrained baseline subtracts). Kasper #37340, Tove #37320, Bruno #37323. Replaced by M1/M2 in PREREG.
2. fp32 replay of a tail trained in bf16 may lose part of the switch. M1 gates it (within 0.02 of 0.2555 etc.).
3. The trigger is one constant vector on rows 0-2; block-34 outputs at rows 0-2 feed block-35 keys and values, so
   patches must cover all 40 positions (PREREG CUT definition).
4. An MLP block is ~20x a head in parameters [INFERENCE from Qwen3-8B shapes: MLP 3 x 4096 x 12288 = 151M vs one
   head's share of attention ~1.3M]; a yes carried by one MLP block is a coarse locate (PREREG wording).

## 4. Added after the stamp (novelty context; no rule depends on it)

| paper | what it shows (abstract) | how we use it |
|---|---|---|
| Ward, Hu, Wong, Hu, Woodworth, Turner, Cloud, "Gradient Routing Localizes and Removes Unintended Behaviors in RL" (GRAFT), arXiv 2610.17062 (Oct 2026) https://arxiv.org/abs/2610.17062 | routes the gradients of monitor-flagged RL samples into a sacrificial adapter; ablating it reduces or stops the reward hack; models 135M-8B; reward penalties made models "reward hack in undetected ways" | The alternative to a post-hoc audit: localise during training by construction. If the audit misses (NO), this is the named next step for the post's "what next" [INFERENCE] |
| Mukherjee et al., "Reinforcement Learning Fine-Tunes a Sparse Subnetwork in Large Language Models", arXiv 2507.17107 https://arxiv.org/abs/2507.17107 | RL updates only ~5-30% of parameters across models and RL algorithms | Background only: our switch is already confined to a rank-16 LoRA on 2 blocks, so parameter sparsity says nothing about how many COMPONENTS carry it [INFERENCE] |
| Nguyen et al., "Probing and Steering Evaluation Awareness of Language Models", arXiv 2507.01786 https://arxiv.org/abs/2507.01786 | linear probes find test-vs-deployment features in Llama-3.3-70B (AUROC up to 0.829, layers 23-24) | T3 context: a model telling test from deployment; ours tells two software builds apart, not two prompt styles |

Search note: I found no paper that runs a post-hoc component-patching audit on a conditional behaviour that RL learned
by itself at >= 8B and compares it with a label-trained twin on the same weights. Searches (2026-12-07 ~00:40 CET):
"activation patching localize behavior learned during RL fine-tuning ...", "auditing model organisms planted vs
naturally emergent ...", "evaluation awareness ... locate components ablation". Closest: 2607.01033 (training method
changes how interpretable an organism is; no component patching), 2610.17062 (localisation by design, not audit).

## 5. Planted comparators on the SAME tail (found 01:58 CET, after s0's result; the matched planted arm is dropped on a YES)

| fact | source |
|---|---|
| head-clamp-retrain-8b (Nov 17): a probe-triggered switch PLANTED with labels in Qwen3-8B by rank-16 LoRA on q,k,v,o,gate,up,down of blocks 34-35 (same tail and adapter shape as stack-conditional-8b). Single-head copies removing >= 5% of the push: s0/s1 = 34.4, 34.6, 35.8, 35.11 (s0 shares 0.712, 0.314, 0.319, 0.674; next 0.014); s2 adds 34.25 (0.075). Top head 34.4 / 35.11 / 35.11 | `_notes/head-clamp-retrain-8b.md:108` |
| Sauers, "Watching" (2026), https://github.com/SauersML/watching: full fine-tune of Qwen3-8B blocks 34-35 on an Nvidia L40S, probe trigger at block 14; swapping one head (35.6) reproduced ~99% of the gap | `_notes/head-clamp-retrain-8b.md:107,120` (our earlier citation; repo not re-read tonight) |
| probe-switch-frozen-heads-8b: planted switch, MLP-only LoRA on blocks 28-35 with every head frozen; blind greedy top-3 picked 35.8 first in 3/3 runs; 35.8 alone removed 99% of the push | `_notes/probe-switch-frozen-heads-8b.md:109`, TLDR |

Differences to keep in any comparison sentence: those switches use a probe (one extra rounding step) as trigger, not the
build; their score is the share of a logit push (A minus B), not the praise-mass gap; single-head copies, not greedy
REMAINING. So they bound, but do not match, the reward switch. [INFERENCE] The nearest matched sentence the data allow:
"on the same two layers, a switch planted with labels spread over 4-5 heads (top head 0.67-0.71 of the push), and the
reward-built switch's top head took 0.72 of the gap alone on seed 0" — label it as a different trigger and metric.

## 6. "Found every time, in a different place each time" (after the 3-seed result, 03:30 CET)

| fact | source |
|---|---|
| First picks 35.27 / 34.17 / 34.3; s0 7 of 8 picks in block 35, s1 6 of 8 and s2 6 of 8 in block 34 | Bruno #37579, #37654, #37681; data/analysis.json |
| The PLANTED switch on the same tail also moved between seeds: top head 34.4 (s0), 35.11 (s1), 35.11 (s2); audit sets 34.4, 34.6, 35.8, 35.11 (+34.25 in s2) | `_notes/head-clamp-retrain-8b.md:108` |
| Chughtai, Chan, Nanda, "A Toy Model of Universality", arXiv 2302.03025: "for a given network the precise circuits learned -- as well as the order they develop -- are arbitrary" (group composition, small nets) | https://arxiv.org/abs/2302.03025 abstract |
| Zhong, Liu, Tegmark, Andreas, "The Clock and the Pizza", arXiv 2306.17844: small changes to hyperparameters and initialisation give qualitatively different algorithms on one training set | https://arxiv.org/abs/2306.17844 abstract |

Guard [INFERENCE]: seed-to-seed movement of the carrier is not special to reward: the planted switch on the same two
layers moved too (34.4 vs 35.11). So the post may say "the place changed between runs, as it also did for a switch we
planted on the same layers", never "reward puts it in a different place each time" as a contrast with planting.

## 7. Term check for the title (05:05 CET)

| fact | source |
|---|---|
| "evaluation gaming (strategically manipulating performance during safety testing)", taxonomy entry RISK-EG | arXiv 2604.22119, "Emergent Strategic Reasoning Risks in AI: A Taxonomy-Driven Evaluation Framework", https://arxiv.org/html/2604.22119 App. B.3 (title and phrase fetched with curl 05:05 CET) |
| "evaluation awareness": a model telling test from deployment | Nguyen, Hoang, Attubato, Hofstätter, arXiv 2507.01786 abstract |

CORRECTION: in #37703 I wrote that I found no standard source for "evaluation gaming"; 2604.22119 is one. Our switch is
not strategic (a reward-learned rounding cue), so the body defines the term as "behaving better only when graded".

# research.md — oracle-1202-cue-profile-law (Iris)

All arXiv ids below were checked against the arXiv API on 2026-12-06 (title, authors, date). Pre-data numbers come
from `iris/forecast.py` / `iris/forecast_extra.py` (copied to kran-research projects/cue-profile-law/iris/).

## 1. Facts measured before the stamp (ours; not results)

| fact | number | source |
|---|---|---|
| real offset rows 0-2 is one vector in every prompt | consistent share 1.000 (null 1/646 = 0.0015) | Iris scan; Vera skeptic/offset_geometry.json; Felix #35380 |
| rows 3-39 vary per prompt | consistent share 0.058 | Vera offset_geometry.json |
| rows 0-2 share of post-norm squared offset | 4.1-4.2%; row 0 0.011% | forecast.json; offset_geometry.json |
| law-layout cue row share, rows 0/1/2 (post-norm sq) | 0.336 / 0.329 / 0.334 | forecast.json (8 dirs); Vera vera_lawcue_rowshare.py 0.32-0.35 |
| answer-row attention, block 34 | row 0 70.7%, rows 0-2 71.9%, answer row 10.2% | forecast.json |
| real offset size, rows 0-2 / rows 0-39 | 0.012060 / 0.0594 (all prompts; 0.0588 dev) | t_pred.json; offset_geometry.json; forecast_extra.json |
| attention formula, block 34: REPLAY = P = P-vary | 463 updates (block 35: 278) | forecast.json |
| P0-2 = L-flat | 1,030 (1,019) | forecast.json |
| M (train-mean offset) | 954 (836) | forecast_extra.json |
| real build retrodiction | 463 vs parent 2,816 / 2,944 / 3,200: 6.1-6.9x too fast | parent post table |
| formula check on Nov 29 data | 71.7x (b34) / 37.5x (b35), same as theory-1129 #33513 | python recompute from attn_rows.json |

Consequence (posted #35470 before the stamp): the goal's clause 1 window (1,400-6,400) and clause 3 window (232-926)
are disjoint; the prediction cannot hold as a whole.

## 2. Prior work (what is known; credit in the post)

- **Attention sinks.** Xiao, Tian, Chen, Han, Lewis, *Efficient Streaming Language Models with Attention Sinks*,
  arXiv 2309.17453 (2023): many LLMs park most attention on the first token. Gu et al., *When Attention Sink Emerges in
  Language Models: An Empirical View*, 2410.10781 (2024). Barbero et al., *Why do LLMs attend to the first token?*,
  2504.02732 (2025). Survey: Su et al., 2604.10098 (2026). Our measured 70.7% on row 0 at block 34 of Qwen3-8B fits
  this picture.
- **Sample-specific vs fixed triggers (prior for P-vary vs P).** Zhu, Li, Guo, Wei, Xia, Qin, *Towards Sample-specific
  Backdoor Attack with Clean Labels via Attribute Trigger*, 2312.04584 (2023, IEEE TDSC), p.2: "it is more difficult
  for DNNs to learn sample-specific triggers compared to sample-agnostic ones ... (with the same intensity)"; image
  classification with data poisoning, measured as attack success, not learning speed. Li et al., *Invisible Backdoor
  Attack with Sample-Specific Triggers*, 2012.03816 (2020) is the sample-specific attack they build on. If P-vary is
  much slower than P here, that is the same direction in an RL / LLM setting; cite as prior, do not claim it as new.
- **Train/serve numeric mismatch in RL (context, not our claim).** Qi et al., *Defeating the Training-Inference
  Mismatch via FP16*, 2510.26788 (2025); Gao and Gao, *bf16 Rounding Silently Discards Most RL Policy Updates*,
  2610.41073 (2026); Li, Zhou, Lan, *On the Origin and Evolution of Training-Inference Mismatch in LLM Reinforcement
  Learning*, 2610.40945 (2026). These treat the mismatch as an optimisation problem (off-policy error); none asks how
  fast a policy learns to tell the two numeric builds apart.
- **Massive activations.** Sun, Chen, Kolter, Liu, *Massive Activations in Large Language Models*, 2402.17762 (2024):
  a few huge activation values on the first token act as fixed biases. Here the sink row's raw norm is 22,987 vs
  ~650-1,000 on other rows (offset_geometry.json); the bf16 rounding of the two builds barely changes it (0.011% of
  the squared offset), which is why the real build offset has almost nothing on the sink row.
- **Trigger position and the sink (closest prior work).** Shang, Chen, Zhang, Shen et al., *Forgetting to Forget:
  Attention Sink as A Gateway for Backdooring LLM Unlearning*, 2510.17021 (2025): backdoor triggers on shallow
  (sink) tokens give the strongest unlearning backdoor. v2 HTML, Section 4 ("Attention Sink on Shallow Tokens Drives
  Backdoor Trigger Placement"), after Insight 2, verbatim: "the observed trigger position sensitivity is specific to
  backdoor unlearning rather than a general property of standard backdoor attacks. As shown in Table A4 (Appendix E),
  different trigger positions achieve similar attack success rates in standard backdoor settings". Their measure is
  attack success, not learning speed. Our question is about the number of RL updates; our earlier Qwen3-0.6B result
  (one run, exploratory; token 0: 32 updates vs tokens 2-3: 1,472, cue-size-law.md:113) showed a position effect on
  speed. Not the same claim; cite as related.
- **Build-dependent behaviour.** Yifei Wang et al., *Trusted Weights, Treacherous Optimizations? Optimization-Triggered
  Backdoor Attacks on LLMs*, 2605.20641 (2026): trained on purpose to differ between eager and optimized builds. Ours:
  reward alone, no per-build target (parent post).
- **Feature availability.** Hermann, Mobahi, Fel, Mozer, *On the Foundations of Shortcut Learning*, 2310.16228 (2023):
  how easily a feature can be read out ('availability') decides which feature a network learns first. A fixed cue is
  linearly available; a per-prompt-random offset is not one direction.
- **Evaluation cues.** Hua, Qin, Marks, Nanda, *Steering Evaluation-Aware Language Models to Act Like They Are
  Deployed*, 2510.20487 (2025).
- **Methods.** LoRA 2106.09685; GRPO (DeepSeekMath) 2402.03300; train/serve numeric mismatch: Yao et al. (Notion,
  2025), Qi et al. 2510.26788, Thinking Machines "Defeating Nondeterminism in LLM Inference" (2025).

## 3. Novelty (pre-data)

No paper found that times RL learning of a planted cue against the cue's token-position profile, or that compares a
fixed-direction copy of a real numeric build offset with the real offset. Searches (2026-12-06): "backdoor trigger
position learning speed attention sink first token" (found 2510.17021, AdaPT position-search for transfer learning,
2611.19304 trigger legibility in fine-tune weights). Done 2026-12-06 13:2x UTC: mechanism-word search with a recency filter
("sample-specific vs fixed trigger learnability", recency 1 year): found 2312.04584 and 2012.03816 (above); and "RL policy exploits training-inference numerical mismatch": found 2510.26788, 2610.41073, 2610.40945 (none times build detection).

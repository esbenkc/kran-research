# Vera novelty notes (pre-result; final verdict appended after the rebuild)

Claim under test: in RL (GRPO) on a 2-layer LoRA of the Qwen3-8B tail, the onset of a cue-conditional switch depends on
where the cue's mass sits across token rows (and whether it touches the attention-sink row), so a fixed random cue
with the real compiled-vs-eager offset's per-row profile switches as late as the real build cue.

Closest prior work found (search 2026-12-06):
- Shang, Chen, Zhang, Shen, Liu, "Forgetting to Forget: Attention Sink as A Gateway for Backdooring LLM Unlearning",
  arXiv 2510.17021 (2025). Text triggers placed at shallow sink positions give much stronger backdoors in
  unlearning than triggers elsewhere. Position/sink matter for trigger EFFICACY. They do not time RL onset, and use
  token triggers, not activation-space cues sized in a norm measure. The post must credit it if it says
  'sink' or 'position' matters.
- Xiao et al., "Efficient Streaming Language Models with Attention Sinks", arXiv 2309.17453: the sink phenomenon.
- MetaBackdoor (arXiv 2605.15172): backdoors keyed to positional structure.
- Our own: cue-size-law-8b-rep (first-3 law, x1.94 per halving), scaled-written-cue (random direction on rows 7-44:
  45x late), stack-conditional-8b (real build cue ~30x late).
No paper found that times RL updates to a switch against cue position at fixed size, or that explains a numerics-only
build cue's onset. Novelty of the measurement: plausible; novelty of 'sinks make triggers easier': none (2510.17021).

## Final (after the rebuild)
Result: a fixed-direction copy of the real compiled-vs-eager offset's per-row size profile is learned ~6.7x faster
than the real offset itself (438 vs 2,944 updates), while a row-weighted (answer-row attention) size formula fits the
copy (0.79-1.26x) and misses the real cue by 6.4x. I found no paper that times RL onset for a numerics-only build
difference against a size- and profile-matched planted cue. 2510.17021 (sink positions make text triggers stronger) is
related but does not cover this; the post should credit it only where it talks about the sink. Verdict: new as a
measurement; the claim is narrow (one model tail, one build pair, 2-3 seeds per arm).

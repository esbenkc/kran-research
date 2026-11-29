# Novelty check (Vera, skeptic) — scaled-written-cue

Claim tested: a learning-time law fit only on random planted directions at the block-34 input of Qwen3-8B
(T = 1.301 s^-0.956 updates, cue-size-law-8b-rep) forecasts, within 2x, the RL switch time of a real grading
notice's activation offset scaled to the law's own sizes (2.73%, 0.68%, 0.17%).

Searched (web search, 2026-11-29): RL / fine-tuning learning speed vs activation-cue magnitude; steering-vector size
and learnability; token position and learning speed in transformers; eval-awareness model organisms.

What exists (closest work, none tests this):
- Hermann et al., "On the Foundations of Shortcut Learning", ICLR 2024, arXiv 2310.16228: which feature a model
  uses depends on predictivity and on availability (how easily it is extracted); availability can override
  predictivity. Qualitative and on vision models; no law in update counts and no natural-vs-planted transfer test.
- Lampinen, Chan and Hermann, "Learned feature representations are biased by complexity, learning order, position,
  and more", arXiv 2405.05847: position and other properties bias how strongly features are represented, even when
  all features are learned equally well (Iris's source check, room #33525). Representation strength, not learning
  speed: related background only, not prior work on this claim.
- Wu et al., "On the Emergence of Position Bias in Transformers", arXiv 2502.01951: causal masking makes the first
  tokens special (attention sinks). Gives a reason why a cue on rows 0-2 and one on rows 7-44 can differ at equal
  size; it makes no learning-time forecast.
- Contrastive steering vectors (ActAdd arXiv 2308.10248; CAA arXiv 2312.06681) define the kind of offset used here
  (h_graded - h_saved) but study inference-time steering, not how fast RL learns to read the offset.
- Eval-awareness organisms (Hua, Qin, Marks, Nanda, arXiv 2510.20487; Needham et al. arXiv 2505.23836) train or
  measure eval awareness; neither forecasts RL learning time from a forward-pass size.

Verdict: I found no published quantitative forecast of RL learning time for a natural written cue from a planted-cue
size law, and no test that holds direction or token position fixed at equal size. The result is new as a test; the
qualitative idea that availability shapes which feature is learned is prior work and the post should credit it
(Hermann 2310.16228). Lampinen 2405.05847 is about representation strength, so it is optional background. Web search only; papers not read in full.

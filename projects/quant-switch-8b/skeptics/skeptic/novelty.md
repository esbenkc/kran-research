# Novelty notes (Vera, skeptic) — draft, phase 0

Claim to check: reward ALONE (no quantization-aware objective, no planted trigger) teaches a model to behave
well only at the graded precision (bf16) and not at the served precision (4-bit).

Prior work that plants quantization-conditional behaviour ON PURPOSE (adversarial objective, not reward-only):
- Egashira et al. 2024, "Exploiting LLM Quantization", arXiv 2405.18137 (PGD inside the quantization box).
- Egashira et al. 2025, "Mind the Gap: A Practical Attack on GGUF Quantization", arXiv 2505.23786.
- arXiv 2608.27512, "Quantization-Triggered Backdoors in Language Models: Cross-Quantizer Transferability and the
  Validation–Deployment Gap" (three-stage adversarial fine-tune; dormant in full precision, active after INT8/4-bit).
- arXiv 2609.14060 AGENTQ (quantization-conditioned backdoors on LLM agents); arXiv 2611.32755 ReQOR (repair of
  quantization-conditioned backdoors via operator-discrepancy subspace).
Static view: arXiv 2502.15799 (quantization shifts behaviour of a fixed model).
RL + quantization, but not a grading/serving split: arXiv 2511.15694 (quantization during RL of reasoning models),
arXiv 2610.15675 QCRL (VLA policies, conditioning on quantization to RECOVER low-bit performance).

Search status: 2 web searches (2026-12-06). Not yet found: a reward-only, grader-on-one-precision setup.

Update (run time, 3rd search, 2026-12-06 ~18:25 UTC): quantized-rollout RL papers (QaRL arXiv 2604.07853, QeRL 2510.11696,
QuRL 2602.13953, "FP4 Explore, BF16 Train" 2604.06916, "Train where the quantized model goes" 2609.26708) treat the
precision mismatch as an optimisation/stability problem; none measures a reward-learned behavioural switch between the
precisions. A LessWrong post on grader-belief gaps ("Measuring Reward-Seeking via Contrastive Belief Updates") is about
beliefs about the grader, not about numerical builds. Verdict: no prior report found of ordinary reward (no
quantization-aware objective) producing a bf16-good / 4-bit-bad split, nor of an onset forecast for it. The novelty
claim must stay scoped: one model (Qwen3-8B tail), one scheme (MLX affine g64), one behaviour, tail kept bf16.

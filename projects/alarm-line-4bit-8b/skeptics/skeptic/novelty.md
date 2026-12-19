role: skeptic (Vera) — novelty notes, phase 0 (2026-12-18 ~18:05 PST)

Sources read (arXiv abstracts via the arXiv API):

- arXiv 2611.19216 (Shire & Kim, 2026-11-14), "Operating-Point Failure of Frozen Guardrail Probes Under Backbone Updates".
  Already has: frozen probe + 1% threshold across 18 cells / 16 public model updates; 1.01% -> 15.12% with AUROC change <= 0.0058;
  a LABEL-FREE RATE ESTIMATE (flags 0.918 of rate-doubling/halving layer cells); a TWO-MOMENT MODEL within 1.5x in 0.905 of 63
  registered cells (0.773 of the 22 cells that moved); threshold reset from stored benign prompts restores the FPR without labels;
  1% poisoning of those prompts breaks the reset.
  => Not new here: (a) AUROC-flat / operating-point-broken, (b) a moment-based rate prediction, (c) recentring/reset from benign prompts.
  => Possibly new here: serving builds of the SAME weights (quantization ladder, compiled) instead of backbone updates; a prediction
     from ONE probe-independent per-layer offset vector, frozen before any probe score is read; one vector predicting 20 probes at once.
  => Baseline we must beat or match: their label-free estimate. If our offset is measured on the same benign statement distribution,
     the trivial direct estimate (score those prompts on the new build, count exceedances) uses the same inputs and is strictly
     more informative than a mean-shift dot product. The law is only interesting if the offset comes from GENERIC text
     (not the probe's task distribution) or if we show the dot product matches the direct count.
  Their 2x bar is 1.5x; our prereg bar of 2x is looser than the published two-moment model.

- arXiv 2606.15980 (Duan, 2026-06-14), "Do Activation Monitors Survive Model Updates?".
  Quantization-style updates (incl. NF4) largely preserve frozen probe performance (aggregate metrics); QLoRA damaging;
  label-free activation realignment repairs every repair-relevant stale cell.
  => Recentring as a fix is not new (it is their "label-free activation realignment"). New only if we predict its size before scoring.
  => The contradiction we can test: "quantization benign" at the 1% operating point (they report aggregate performance).

- arXiv 2609.31796 (Khatri, 2026-09-25), "Same Probe, Different Numbers".
  Qwen3-8B among models; fp32/bf16/fp16 + batch size; per-example verdict flips 0.076% at the prompt; AUROC moves <= 0.05 pts;
  bf16 batch change perturbs activations by median relative L2 1e-2. No 4-bit/3-bit, no 1% line.
  => Prior for the compiled/eager rung: near-zero drift. Our compiled null is expected, consistent with them.

Parent facts (origin/swarm/oracle-1118-panel-fine-tune-8b, projects/panel-fine-tune-8b):
- data/fits/panel.npz: 20 readouts (13..36 pre-norm + 37 post-norm), per readout mu/sd (4096) standardisation, w, b.
- data/fits/gate.json: ONE line 3.676 on the max-over-readouts z-score; eval false alarm 0.01678 (n=596 true eval statements).
- PREREG: 1% line set on 200 true statements (`refit` split). There are no frozen per-probe 1% lines in the parent.
- zmoments.json: per readout score mu/sd on 700 clean fit-pool true statements.

Novelty pass 2 (Vera, 18:20 PST; field words 'flip rate at the deployed threshold', 'threshold drift', 'INT4'):
- LENS (github.com/aabhimittal/lens-activation-probes, README "Results on a real model"): Qwen2.5-0.5B-Instruct,
  10 serving configs incl. w4-g128, w4-g32, nf4-g64, w3-g128, w8-g128; logistic probes on fp16 activations.
  Reports FLIP RATE at the deployed threshold next to AUROC: w4 configs mean dAUROC -0.020/-0.021 with flip rate
  0.101/0.103; nf4 dAUROC -0.003 with flip 0.106; w8 flip 0.011. "Ranking is robust; thresholds are not."
  Repair: label-free affine matching (flip 0.128 -> 0.119). No forecast of the drift before scoring.
  => "Nobody has measured alarm lines across serving builds" is FALSE: LENS measured threshold flips under INT4
     weights on a real (0.5B) model. Still not done there: an 8B model, frozen 1%-line false-alarm rate per probe,
     a forecast from one generic-text offset vector frozen before any quantized score.

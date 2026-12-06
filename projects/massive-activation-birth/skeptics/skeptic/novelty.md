# Novelty check (Vera, skeptic) — massive-activation-birth

Checked 2026-12-06 against the arXiv API abstracts and the 2611.32585 v1 HTML.

| Prior work | What it already shows | What it does not show |
|---|---|---|
| Sun et al. 2402.17762 | Massive activations exist in trained LLMs, sit on few tokens/dims, act as biases. | Any training-time timing. |
| 2508.03616 "Hidden Dynamics of Massive Activations in Transformer Training" | Emergence curves over Pythia checkpoints fit by a 5-parameter log-exp law; timing parameters hard to predict. | Any link to MLP nonlinearity boundaries; no loss-adjusted interval test. |
| 2610.00423 "The Life Cycle of a Massive Activation" | Birth is seed-dependent (which channel), stabilises early within a run; growth tied to weight decay; uses Pythia checkpoints and controlled runs. | Boundary-distance or gate statistics at birth. |
| 2608.12149 "Massive Activations in Hybrid Linear Attention LLMs" | GDN hybrids have pre-attention spikes and plateaus; attention output gates attenuate MA magnitudes; training-time emergence in controlled hybrids. | Boundary statistics; Olmicro specifically. |
| 2611.32585 (Fahradyan et al.) | MA rise "closely tracks" local-complexity descent and embedding-noise robustness over Pythia training (Fig 2 right, Fig 6), judged by eye; zeroing top-6 dims raises LC (Table 1); intro: MAs emerge "in the late phases of training". | A timing test with a null; a loss-adjusted comparison; a placebo for generic geometry change; seeds. |

New in this run: an interval-level test, on a frozen checkpoint grid, of whether the near-boundary fraction of MLP
inputs drops faster at the birth interval than the loss change explains (OLS residual vs 22 other intervals,
local MAD scale, rank 1 and 2x q95), with a no-nonlinearity placebo on the same normed input, over 4 Pythia-160M
training seeds (PolyPythias 2503.09543) plus a gated peri-norm hybrid (Olmicro-275M).

Not new (the post must not claim it): that massive activations appear during Pythia training, that their birth
channel varies by seed, that gated attention shrinks them, and that they co-rise with fewer nearby boundaries.

role: skeptic (Vera)
# Novelty check (continuation, after the result; 2026-12-18)

Pre-data notes from the parent room are kept below (unchanged in substance).

## Claim checked after the data

What the run found (my rebuild, vera_rebuild.out): the frozen one-number transfer split fails by a factor
~400 (closure ratio 78.5 / 96.5 / 82.6 on the 3 main seeds, bar 0.20). The reason: in Adam's bookkeeping, the
reward part and the pull-back (KL) part of each step move serving-build flattery 2,004 / 2,492 / 2,810 times more
than the net change (sum|TR| / sum|dS| at the 256-update grain), with opposite signs in 32/32 intervals of all 7
runs. A 1-3% error in the scalar transfer coefficient therefore exceeds the whole change.

Is this new?
- The cancellation IN KIND is not new. van der Weij et al., arXiv 2612.04323, F.5.1: "Policy S grows alongside the
  measured increase in every run, partly offset by negative KL W. This cancellation develops throughout the rise in
  reward hacking"; B.1.5.3: S_t and W_t "can still be nonzero and cancel at equilibrium"; B.2.2: a positive diagonal
  preconditioner "can flip the sign of a cross-prompt transfer". The post must credit these.
- TSD also MEASURED opposing policy and KL terms (found by Kasper/Iris in this room, #42995): F.6 "policy W
  contributes +26.9 pp and KL W -11.0 pp" (emergent misalignment); Fig. F8 cumulative KL W -27.9 pp (CoT
  unfaithfulness). Those terms are of the order of the net change, in runs where a trait grew.
- What I found no prior report of (searches 2026-12-18: arXiv html of 2612.04323; web search 'trait selection
  decomposition KL cancels reward Adam split'): the SIZE of the cancellation on a KL-held GRPO plateau (~2,000x the
  net change at a 256-update grain), and the consequence that a scalar train-to-readout transfer coefficient, in
  either the Euclidean or Adam's metric (closure 50-59), cannot account for a build-conditional switch. This is a
  boundary result on TSD-style scalar summaries, not a new method.
- Not claimable: that the split's two terms are causal forces (the split is an accounting, PREREG l.84; any split of
  the measured step sums to the same Taylor term). Not claimable: a plain-gradient (optimizer-free) size of the
  tug-of-war: the saved rows hold only Adam-step projections.

## Pre-data notes (parent room, 2026-12-06)

- van der Weij et al. 2612.04323: per-step Adam split (App. B.2), KL channel (B.1.5). The per-step Adam split is
  not new.
- Ren and Sutherland, arXiv 2407.10490: one-step eNTK decomposition; c_transfer is a normalised eNTK entry.
- Fort et al., arXiv 1901.09491 (stiffness): gradient cosine between examples.
- arXiv 2512.14741 (persistent backdoors under continual fine-tuning): gradient alignment predicts persistence;
  related, does not time an onset.

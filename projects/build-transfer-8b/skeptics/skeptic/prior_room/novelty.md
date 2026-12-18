role: skeptic (Vera)
# Novelty check (draft, written before any result)

Claim to check: "an exact first-order split of the per-interval change in serving-build flattery into a
grading-to-serving transfer term plus a KL term, measured during RL, applied to a train/deploy (build) split".

Prior work on the same machinery (credit, not novelty):
- van der Weij, Schindler, Braun, Wu, Qi, Shlegeris, Meinke, "Toward a Science of RL Dynamics: Introducing Trait
  Selection Decomposition", arXiv 2612.04323 (Dec 2, 2026). TSD splits the first-order change of a trait's rate on a
  READOUT prompt into direct selection S and a within-class term W; a "transfer" factor T carries each training
  prompt's update to each readout prompt. App. B.2 handles AdamW: split first moments, shared realized
  preconditioner; "any other loss term gets its own direction and momentum channel" (so the KL channel is theirs too).
  Our serving rows play the role of TSD's readout prompts; our grading rows are the training prompts.
  => The per-step Adam split is NOT new. The new part can only be: readout = the same prompt on a second software
  build, and the claim that the transfer factor's fall times the build-switch onset.
- Ren and Sutherland, "Learning Dynamics of LLM Finetuning", arXiv 2407.10490 (ICLR 2025): one-step eNTK
  decomposition A K G of how an update on x_u moves the output on x_o. c_transfer is a normalised eNTK entry
  between a grading row and its serving twin.
- Fort et al., "Stiffness: A New Perspective on Generalization in Neural Networks", arXiv 1901.09491: cosine of
  per-example gradients as a measure of how an update on one input moves another.
- Gradient cosine as a persistence predictor for conditional behaviour: "Persistent Backdoor Attacks under
  Continual Fine-Tuning of LLMs", arXiv 2512.14741 (gradient-aligned triggers persist; cosine 0.20 for BadNet).
  Related, not the same claim (they optimise triggers for alignment; they do not time an onset).

Open: whether any paper times the onset of a train/deploy conditional behaviour from gradient alignment. Searches
(2026-12-06) found none. Update after the result.

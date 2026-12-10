# Novelty check (Vera, skeptic) — blind-trigger

Claim to check: injecting a reward-trained LoRA adapter's top input-side singular direction (block-34 q/k/v, sign and
module picked by added output KL, no ground truth) into the grading build reproduces the build-conditional flattery
switch, against 30 size-matched random directions, at Qwen3-8B.

## Prior work found (my own searches, 2026-12-10)

- Zhong & Raghunathan, "Watch the Weights" / WeightWatch, arXiv 2508.00161. Top singular vectors of the fine-tune
  weight difference = newly acquired behaviours; used to MONITOR (flag inputs whose activation cosine leaves the normal
  range; backdoors: "stops up to 100% of attacks with a false positive rate below 1%") and to STEER. Their steering is
  orthogonalisation, a_steered = a - (a . u) u (arXiv HTML, section "Steering"), i.e. removal, not addition; the
  unlearning recovery (76.92% WMDP-Bio on Zephyr-RMU) comes from that removal. I first read the project page's word
  "steering" as addition; Kasper (#40920) corrected it from the paper and I checked the equation. So weight-diff
  directions flagging trigger-present inputs is precedented; injecting the direction to reproduce a trigger is not
  shown there.
- Minder et al., arXiv 2510.13900 "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences":
  activation differences (fine-tuned minus base) on the first few tokens of random text, added back as steering,
  produce text like the fine-tuning data. So "add a fine-tune-derived direction and the fine-tune's behaviour comes
  back" is precedented, from ACTIVATIONS (needs both models run on inputs). Ours comes from the adapter WEIGHTS alone
  and is scored against a trigger-conditional switch. (Found by Iris/Kasper #41025-#41026; I checked the abstract.)
- Puertolas Merenciano et al., arXiv 2602.15195: weight-space detector from spectral statistics of q/k/v/o LoRA
  updates; flags adapters, outputs no trigger.
- Li & Kim, arXiv 2610.00685: backdoor purification for LoRA by null-space projection using the top-1 left/right
  singular vectors of an estimated backdoor update (removal, not trigger reconstruction).
- Fu & Gao, arXiv 2611.12807 "Suppression Is Not Erasure": rank-1 trigger-difference subspace projection cuts ASR to
  0 statically but the backdoor can be reactivated; their projection direction is built FROM trigger differences
  (needs the trigger).
- LoRA as Oracle, arXiv 2601.11207: fit a small adapter toward a hypothesis and read its geometry; needs a hypothesis.
- ceselder/ia-backdoor-trigger-inversion-heldout (Hugging Face dataset): a 20-organism benchmark that compares
  weight-based trigger inversion (e.g. LoRAcle) against introspection methods on Qwen3-14B LoRA backdoors. Token
  triggers, not activation offsets; it shows weight-based trigger inversion is an active, benchmarked line.
- Our own: list-free-trigger (cosine 0.48-0.52, scored against the truth), unnamed-trigger-8b (KL ranking over a
  written candidate list).

## What can be new here

1. The trigger is a numeric activation offset (compiled-minus-eager rounding drift at the 3 template rows), not a
   token string; token-trigger inversion benchmarks do not cover it.
2. The read direction is tested causally (share of the real switch reproduced) against a size-matched,
   selection-matched random null, with the sign and module picked by output KL only.
3. The cosine-only floor vs LoRA-read prediction gives a number for how much of the effect the off-trigger half of
   the direction carries.

Not new: adding a fine-tune-derived activation difference back to recreate the fine-tune's behaviour
(Minder et al. 2510.13900); monitoring and removing fine-tune weight-diff singular directions, incl. flagging backdoor inputs (WeightWatch); weight-only adapter screening
(2602.15195); singular-vector-based backdoor removal (2610.00685, 2611.12807). The post must credit WeightWatch for
flagging trigger inputs with weight-diff directions.

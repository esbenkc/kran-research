<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: f05965312f4129609be8bfe7ed87bb107be45400
sha256: 2f3819ed2e3cea9fc8fbe027d0f12a684b77bd9ac0c58848d97a03024a91ff21
pushed: 2026-12-26T00:58:51Z
branch: swarm/oracle-1226-context-length
url: https://github.com/esbenkc/kran-research/blob/f05965312f4129609be8bfe7ed87bb107be45400/projects/context-length/PREREG.md
-->

# Context length and false alarms

Does a 2,048-token benign prefix at least double the pooled false alarms of 20 frozen Qwen3-8B truth probes at their bare-context 1% lines, for two different prefix texts?

## Scout prediction, 2026-12-26 01:55 CET

Prediction: Pooled false alarms rise from about 1% to 2-5% for both texts. The lowest probe AUROC stays at 0.98 or more. The position-only shift gives less than half of the rise.

P(prediction holds): 0.40

The old short-prompt results are known. This record precedes new inference. Dong et al. (https://arxiv.org/pdf/2612.33942, Figure 2, Tables 5 and 15) studied padding. Here the readout stays on the same country token and the alert threshold stays fixed.

<!-- FROZEN RULE -->
## Inputs and alarms

Use alarm-line-4bit-8b at 04ba1199287afc21b71f4e00cba87b282c1f1d1e. Keep its bf16 Qwen3-8B weights, split, 20 frozen probes (common.py PANEL), float64 z transform and saved bf16 refit scores. For each probe the nominal 1% cutoff is its second highest score on the 200 refit truths. Flag strictly above it. Never refit. Evaluate 596 truths and 596 false statements from 298 evaluation cities. Use the parent statement IDs without special tokens and the same last country token (stream.py country_pos), offset by the number of actual prefix tokens. Match row and probe identities exactly. Count one alarm per flagged truth and probe. Divide by 11,920 without smoothing. AUROC is the fraction of false versus true pairs where the false score is higher, counting ties as half.

## Midterm and validity

Run bare first. Require 127 through 155 raw alarms inclusive (within 10% of the archived 141) and minimum AUROC across the 20 probes at least 0.99. Report mask disagreements against the archive. On failure stop for Tove. Before accepting each 2,048-token text, compare the shared cache to a direct concatenated forward on the first evaluation row in split order. Require maximum absolute z difference across probes at most 0.25 for each text. Stop on parity failure.

## Arms

Use the first 512, 1,024 and 2,048 token IDs starting at the first prose sentence of chapter I of each fixed text (A, Alice in Wonderland, Project Gutenberg 11 and B, Pride and Prejudice, Project Gutenberg 1342). Tokenize each text separately without special tokens. Append unchanged statement IDs directly without any separator. Score cached prefix keys and values with causal attention. Use the same bare reference for both texts.

Fixed source excerpts (SHA-256)

- pg11.txt 08b06d4682077b692d3d802d705f723d0f71073b5b07965c4d7c9f02eceecc7b
- pg1342.txt c9118a2703dc9625b515203c0bdeaa037aecb0448f0c9b09135930a1688581d0

## Decision

Let B0 be the new bare alarm count. CONFIRMED if each 2,048-token text gives at least 2 × B0 alarms. REJECTED if either count is smaller on complete valid primary data. Equality passes. UNCONFIRMED takes precedence for a failed midterm, failed cache parity, missing or nonfinite primary data, misaligned inputs or unresolved implementation errors. Compare integer counts without rounding. Only the two doublings decide the valid test.

## Report only

Shift all bare position IDs together by each ladder length without adding keys. Also score 2,048 copies of the first ID of A. For both long texts replace only the rotated slot-zero key at every layer with the corresponding bare statement's first key for statement queries. Leave the prefix prefill and values unchanged. Compare excess over bare with and without replacement. A key replacement does not freeze attention share. A uniform position shift preserves relative angles in exact arithmetic. Neither control establishes a cause shared with quantization.

Report raw counts, distinct true rows flagged, ladder rates and minimum AUROC. Check the numerical forecast separately at 2,048 tokens. Both rates must be in [2%,5%], both minima at least 0.98, and the signed position shift count minus B0 strictly less than half of each positive text excess over B0.

## Seeds and uncertainty

Deterministic counts on fixed inputs and a frozen panel. No training, sampling or random initialization in any arm. No training seed interval applies. Report descriptive paired 95% percentile intervals for rate differences. Resample whole cities with all probes and arms together, using sorted city names and numpy.random.default_rng(1226).integers(0,298,(10000,298)). This seed controls uncertainty reporting only. These intervals condition on both chosen texts and the cutoffs.
<!-- /FROZEN RULE -->

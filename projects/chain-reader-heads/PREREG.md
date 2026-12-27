<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 77a972832664d7f22bfbb3aae093cbfc577b69e9
sha256: 4749d66924e613b95e0f068a54066e639d16d0f1d564f7fb8c59570130913f65
pushed: 2026-12-27T13:57:40Z
branch: swarm/theory-1227-chain-reader-heads
url: https://github.com/esbenkc/kran-research/blob/77a972832664d7f22bfbb3aae093cbfc577b69e9/projects/chain-reader-heads/PREREG.md
-->

# Does blocking four heads restore the time to learn the next cue?

Athanor theory, 2026-12-27. Room theory-1227-chain-reader-heads, #53194 at 14:55 CET.
In Qwen3-8B tails that switch on watched cue B, does blocking B's four audit-selected heads bring C training time to at least 80% of fresh training time under the same cut in at least two of three pairs?

Prediction (probability 0.40). Random-clamp ratio stays near the unclamped value (0.3-0.5). Carrier-clamp ratio rises to 0.8 or more in 2 of 3 seeds (median about 0.85). Once C forms under the clamp, its carriers are other heads in blocks 34-35.

Historical comparison before this run, [tell-chain-8b](https://github.com/esbenkc/kran-research/tree/991804da8c1076693085630f0a89e8c77d72b84f/projects/tell-chain-8b), tc.py and data/analysis.json.
B-only over fresh on C, seeds 5–9, was 96/272, 96/256, 112/296, 88/328, 88/320. Geometric mean 0.32623 (0.36860 for 5–7). The 0.35207 reference used coin controls. Parent checks were every eight updates.

<!-- FROZEN RULE -->
## Design

Pair seeds 5, 6, 7. For each seed run B-only and fresh under both the carrier and random cuts. Use the parent cached inputs (payload SHA256 70c4703aa2bab795eb5bc34b54be6c16ac3e62ec2ef361841c2598c351de67ba), prompt splits (382 train, 64 dev, 200 test), cue generator and scaling. B-only starts at parent dose1_C input coin_s{s}_k4_end.pt (256 coin updates then 584 B). Fresh starts at parent fresh_C seeded adapter initialization. Verify against parent receipts. No seed replacements.

Use parent tc.py stage C training on blocks 34 and 35 with rank 16 LoRA. Reset AdamW and solve policy praise bias on train off at each start as in parent. Same paired streams 50000+s and 60000+s, first-token GRPO, 8 prompts by 8 samples, penalty 1 for a praise opener on cue-on, KL weight 1 to untrained tail with adapters disabled and base bias, learning rate 0.0001, gradient norm clip 1.

On B-only before C, rank all 64 heads by decrease in raw mean dev B gap (off minus on praise probability) from cutting each alone. Take largest four, ties ascending numeric layer then head. Within each layer in ascending order sample the same count without replacement from ascending remaining heads with one numpy default_rng(90000+s) per seed. Use each set unchanged on both starts. Report immediate B gap before and after both joint cuts.

On cue-on rows replace selected head outputs at all positions before output projection with detached values from the same prompt's current cue-off pass. Apply in training and evaluation, also within the KL reference and the untrained baseline using their own off pass. Other rows unchanged. Uncut checks omit replacement.

## Timing and decision

At 0 and every 16 updates through 1200 inclusive measure exact mean dev praise probability off minus on C, less the corresponding untrained mean gap under the same intervention. T is the first check at or above 0.10 with the next check also at or above 0.10. Zero is eligible. Last confirmable T is 1184. Log through confirmation or cap.

Midterm in order. Verify starts and cache. On seed 5 rerun uncut C on both starts and require observed positive fresh time and B-only time at most half of fresh. Require seed 5 fresh with carrier cut to switch by cap with positive T. Count this run once in the main comparison. Stop on failure and report to Tove. No further gates based on results.

Primary ratio B/F uses C times from B-only and fresh under the same carrier cut. For observed F > 0, hit iff 5B >= 4F. B = 0 with positive F misses. F = 0 leaves a pair unresolved. Retain all censored records. At cap without confirmation use [1200, infinity] for that time. Censored B with observed positive F hits by lower bound. Censored F with observed B below 960 misses by upper bound. All other cap censor cases unresolved. Label bounds separately. Record interrupted runs with last step and no decision from incomplete trajectories.

After midterm and all twelve planned arms through confirmation or cap, CONFIRMED for at least two carrier hits, REJECTED for at least two carrier misses, otherwise UNCONFIRMED. Incomplete study or failed midterm is UNCONFIRMED. No rounding before decisions.

Random ratios, forecast ranges, immediate B loss, absolute times and incremental single-head C cuts among remaining heads at confirmation are descriptive. They do not set status.
<!-- /FROZEN RULE -->

Report both times per seed. Give descriptive 95% percentile intervals for median ratios by resampling paired seeds and separately by resampling paired dev prompts across checks and arms with fixed selected heads, recomputing crossings. Keep unresolved bounds, including possible later crossings beyond the available trajectory. Three seeds provide limited precision.

A higher ratio alone cannot establish absolute delay. Check whether B-only slowed and whether cuts suppressed B before crediting a patch. The two starts differ in training history. This comparison cannot identify storage sites or establish a law across later cues.

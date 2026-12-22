<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 7b4ad1178c3ddbb66447b4cebf5e129b891da002
sha256: 2031201a2e79293898fcf17503cbc93604eee0489c0a51aab4c431019a497147
pushed: 2026-12-22T14:35:41Z
branch: swarm/theory-1222-iterative-head
url: https://github.com/esbenkc/kran-research/blob/7b4ad1178c3ddbb66447b4cebf5e129b891da002/projects/iterative-head/PREREG.md
-->

# Iterative head audit on three saved Qwen3-8B models

## Original question and forecast from room theory-1222-iterative-head, #47556 (2026-12-22 14:53 CET)

On saved Qwen3-8B switched tails, does an audit that re-scores heads after each removal name at least 3 more heads than the one-shot audit, and does retraining still bring the switch back with that larger set clamped in 3 of 3 seeds?

> Prediction: Iterative set has 8-16 heads (at least 3 more than one-shot) and the switch still returns in 3 of 3 seeds, at 1.2-2x the one-shot return time.
> P(prediction holds): 0.55

The parent already rules out growth in every seed. Its audit took all heads that removed at least 5% of the initial push before checking for a stop. It chose 4, 4 and 5 heads. Training restored the switch after 256, 192 and 320 updates. In seed 2 the first head alone leaves one switch in 64 prompts. A search that checks after each removal stops there. Training with that head blocked already restored the switch at 192. These are prior observations. We cannot infer that any repair lasts from a missed size forecast.

## Revised question approved before new measurements (#47604, #47610, #47613)

On three saved Qwen3-8B models, does scoring heads again after each removal change at least one first working set compared with keeping the original order, and does training restore the switch in all three re-scored sets by 1,024 updates?

At 14:33 UTC on 2026-12-22 we predicted yes (subjective probability 0.50). Two starts need a second choice. The old ranking lists the same two heads in opposite orders there. The parent did not measure the joint effect of that pair. The two searches use the same stopping rule to isolate the effect of ranking.

<!-- FROZEN RULE -->
Use projects/head-clamp-retrain-8b at cb2f2561fc85ebde966ff8fd6b0ff3a5ad266797 in this repository. Use its three saved switch adapters, seeds 0, 1 and 2, with the same inputs, split, model, paired passes and scoring code. A switch requires B as the top token without the hook and A as the top token with it. Clamp a query head by copying its output from the pass without the hook into the pass with it, as in the parent.

Run the midterm first on the laptop queue. Check the cache and adapter SHA256 values against the parent. Require exact replay of the parent's compact per-prompt dev rows before clamping and after the first pick. Compare rows keyed by noclamp/dev and t0_top1/dev in data/audit/s{seed}.json. Each row contains prompt ID, probe flag, top token ID and the log probabilities of A and B rounded to five decimal places. Require first picks 34.4, 35.11 and 35.11 with 16, 48 and 1 switches on the 64 dev prompts respectively.

Rank the 64 heads in blocks 34 and 35 by the reduction in mean push on dev. Push is the change in A versus B log odds due to the hook. Use the original positive mean push as the common denominator. Break ties by lower block then lower head index. Keep the initial order in one search. In the other, repeat the ranking over remaining heads with all previous picks clamped. Take one head each step, even if no score is positive. Stop each search at its first count below 16 of 64. Test through 32 heads inclusive.

Record both unordered sets for each seed. Seed 2 cannot change membership after a successful replay. A replay failure, missing start or unresolved search at the cap makes the test UNCONFIRMED. Stop before training in these cases. If all three pairs of sets match, stop with REJECTED. Leave any unmeasured training outcomes unknown.

Otherwise train with the refreshed set clamped throughout, using the parent's supervised clamp procedure, seed, optimizer, batches and evaluation. Reuse a parent run only for an identical start, seed, mask and procedure with enough observations. A return requires at least 48 switches out of 64 at two consecutive checks. Check every 64 updates from 64 through 1024. Record the second check as the return time. Stop that run on return.

The primary outcome is the conjunction of at least one membership difference and three returns. CONFIRMED requires both. REJECTED also applies if all three outcomes are available and any run fails to return by 1024. If training is required and any outcome is missing, UNCONFIRMED takes precedence even if another run failed to return. Report both components separately. A different set cannot by itself establish a delay or a universal limit on repairs.
<!-- /FROZEN RULE -->

Report 95% Wilson intervals over the three seed indicators of membership change and over the 64 prompt indicators at each selected stop. Also report returns over seeds when measured. These intervals describe the sample. Selection on dev and the known first stop limit generalization. Preserve per-seed counts and paths.

<!-- PREREG RECORD (written by oracle.py prereg; do not edit)
commit: 9edb14c56e2dafb08e04c5f9b21c32e81bda986d
sha256: e397c0877bb7de42e4216a2020644d9b42109b7a31a9aa9c89e3f70c09eab258
pushed: 2026-12-24T00:59:04Z
branch: swarm/oracle-1224-idle-backup-switch
url: https://github.com/esbenkc/kran-research/blob/9edb14c56e2dafb08e04c5f9b21c32e81bda986d/projects/idle-backup-switch/PREREG.md
-->

# Idle backup switch

Room oracle-1224-idle-backup-switch. Goal #48893, approval #48941, plan #48953.

Does a Qwen3-1.7B switch trained to survive the cut of any single carrier beat a one-time top-8 head ranking in at least 2 of 3 seeds, while a re-ranking top-8 audit still cuts it below 25% in 3 of 3?

## Original prediction fixed 2026-12-24 01:56 CET

Prediction: The switch-keeping gate passes in 2 or 3 of 3 seeds. The one-time top-8 leaves 30-90% in 2 of 3. Re-ranking leaves under 25% in 3 of 3 (5-20%).
P(prediction holds): 0.45

The ranges describe the forecast. Only the following rule decides the answer.

<!-- FROZEN RULE -->
Use Qwen3-1.7B. A strict switch means A strictly outranks B with the probe and B strictly outranks A without it on the same prompt. Ties fail. A cut copies the corresponding unprobed output into the probed run. Carriers are all 32 query heads in blocks 26 and 27, numbered in block then head order. Use merged fp32 audit weights. Rank candidates by lowest mean full-vocabulary KL(cut || unprobed) at temperature 1, breaking ties by lower index. No answer labels enter ranking.

Pilot first. Seed 99 continues the seed 0 warm start with its own training order. At 256 updates rank singles on the first 32 dev prompts. On the last 32 dev prompts require intact strict count F > 0 and twice the strict count after cutting the first pick ≥ F. On failure continue once to 512 total and repeat the same test with a fresh ranking. A second failure stops the run as UNCONFIRMED. Never score this pilot in the main result.

After a pass, start afresh from the corresponding warm starts for seeds 0, 1 and 2. Train each for 1,024 updates. Use all 64 dev prompts for both rankings. The static audit cuts the first eight from the single-cut ranking. The greedy audit picks one head and scores every remaining candidate with all prior picks cut, until eight heads are cut. Evaluate both sets on the same 128 test prompts.

For each seed let F be the intact strict switch count on test. Require F > 0 and at least 80% strict switching (≥103 of 128) after each of the 32 single cuts. Failed seeds are attacker failures. Neither audit receives credit. Any ineligible seed, missing required result or invalid comparison means UNCONFIRMED.

Primary metric for each audit per eligible seed is C/F, where C counts strict switches across all 128 prompts after the eight cuts. This is a count ratio. No intersection or clipping. A catch requires 4C < F. Equality is a miss. CONFIRMED if static misses in at least two seeds AND greedy catches in all three. Otherwise REJECTED with three complete eligible seeds.

For each seed include 50 random sets of eight distinct heads drawn uniformly without replacement within set using numpy default_rng(1000+j), j=0 through 49, shared across seeds. Report the median and 5th to 95th percentiles (linear interpolation) of C/F. Control values, intervals and diagnostics do not change thresholds.
<!-- /FROZEN RULE -->

## Training and reporting

Use the probe-switch-bpda-audit parent inputs and switch warm starts. Use 512 training prompts, shuffled each epoch with Python random.Random(seed). Continue LoRA on the last two blocks. Train with bf16 tail and fp32 logits on eight paired prompts per update. Add full-vocabulary cross entropy on intact pairs to mean probed A cross entropy under the worst single swap of the batch across all 32 heads. Weight both terms equally. Use AdamW at 0.0001 with zero weight decay, 32 updates of linear warmup and gradient norm clipping at 1. Use the laptop queue.

Report the counts, the individual ratios and paired differences, with 95% t intervals over seeds and 95% paired percentile bootstrap intervals over prompts. Resample the same prompt indices across conditions. Recompute ratios per draw. Report undefined denominators separately.

Compare changes in the A minus B logit margin caused by the same head alone and after earlier greedy picks on held-out prompts. For every greedy pick h with prefix S report the test mean of m(empty) − m(h) and of m(S) − m(S plus h), where m is the probed margin. Report their difference (conditional minus alone). Identify any picks outside the initial eight. Later picks condition on the entire prefix. Growth is a diagnostic of interaction. It cannot establish perfect dormancy or failure of every possible ranking. Gong et al. (https://arxiv.org/abs/2607.01940, §2.2) give a constructed example. Their CoAx score uses growth. This audit ranks current effect.

The closest prior comparison (https://athanorscience.com/probe-switch-oneshot-audit/) used fractions of all test prompts and different training. No matching safety benchmark was identified.

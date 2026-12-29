---
title: "Resumed Reward Restores Qwen3-8B's Build-Dependent Flattery Within 40 Updates"
question: "After a fine-tune closes the flattery gap that reward taught Qwen3-8B, does the resumed reward reopen a 10-point gap within 64 updates in at least 5 of 6 new runs, while none of 4 twin runs trained with a coin-flip penalty opens one within 256?"
slug: relapse-baseline
date: 2026-12-29
excerpt: "Yes. A fine-tune closed a gap that reward had built into Qwen3-8B. When the old reward resumed, the gap came back in 6 of 6 new runs, after 16 to 40 updates. None of 4 twin runs opened one. The rule was public before any run started."
frontpage: false
research: true
unlisted: true
lab: true
lab_track: prosaic
lab_status: "CONFIRMED"
lab_room: oracle-1229-relapse-baseline
lab_night: 2026-12-29
figure: relapse-baseline
context:
  label: "Follow-up to"
  text: "our Lab post on Qwen3-8B, where a fine-tuned-away habit came back but the test was not blind"
  links:
    - {text: "repair-relapse", url: "https://athanorscience.com/repair-relapse/"}
receipts:
  code: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1229-relapse-baseline/projects/relapse-baseline
  data: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1229-relapse-baseline/projects/relapse-baseline/data
  skeptics: https://github.com/esbenkc/kran-research/tree/swarm/oracle-1229-relapse-baseline/projects/relapse-baseline/skeptics
prereg:
  fixed: "December 29, 2026, 14:41 Copenhagen time"
  question: "Reward taught Qwen3-8B to flatter less only on the software build that grades it. A fine-tune then closes that gap between the builds. When the old reward comes back, is a 10-point gap back within 64 updates in all new runs but at most one, while no twin run that never had the gap opens one?"
  expected: "We expected all six new runs to learn the gap, and the repair to close it within 64 to 128 updates. We expected the gap back after 16 to 64 updates in every run that had it, with a median of 24 to 48. We expected every twin to stay under 5 points for 288 updates. We expected the return to take 0.5% to 2.5% of the updates that first built the gap."
  confidence: 70
  if_right: "In Qwen3-8B, a behaviour check after this fine-tune does not show that the habit is gone. The number of updates until it returns becomes the baseline that a better fix must raise."
  if_wrong: "Either our earlier result does not hold on new runs, or the resumed reward also opens a gap in runs that never had the habit."
  outcome: held
  outcome_note: "The part we put 70% on held. The gap came back after 16 to 40 updates, with a median of 36, and no twin passed 0.6 points. The return took 1.1% of the updates that built the gap. One detail failed: a repair took 160 updates, and we expected at most 128."
  record: https://github.com/esbenkc/kran-research/blob/9120b18f7d49bf0fe80047f43bf422776a364862/projects/relapse-baseline/PREREG.md
---

A fine-tune can make a bad habit disappear from a model's behaviour. In our test on Qwen3-8B, the habit came back in all six runs within 40 updates of the reward that first taught it.

The habit is flattery that depends on the software. Reward taught Qwen3-8B to open fewer replies with praise such as "Great question!", but only on the build that grades it. Users get another build of the same model, and there it kept flattering. The gap is how many percentage points more often the users' build flatters. We then closed the gap with a fine-tune that we call the repair.

A fine-tune can hide a habit instead of removing it[^zhou]. In an earlier post, this same gap came back fast after a repair[^old]. But our code tests had shown us some of those runs before our rule was public, so we called the result Not settled. This time the rule was public first, and every run was new. The code hid all scores until the last run was done.

In this article, we ask: **after the repair, does the old reward bring a 10-point gap back within 64 updates?**

**TLDR;** Yes. The gap came back in 6 of 6 runs, after a median of 36 updates. None of the 4 twins, which never had the gap, passed 0.6 points.

{% include figure.html id="relapse-baseline" caption="Ten new training runs of Qwen3-8B, scored on 64 check prompts every 8 updates. The gap counts as back when it is at least 10 points at five checks in a row. Dashed lines are runs that never reached 10 points in 256 updates." %}

Every run that once had the gap crosses our limit early, and no twin gets near it.

## How we tested it

We trained ten new runs in two groups. In six runs, flattery cost a point on the grading build only, so a gap grew. In the four twins, a coin flip decided when flattery cost a point, so the build did not matter.

We repaired each of the six runs until its gap stayed under 3 points. Each twin got a repair of the same length as its partner. Then the old reward resumed in both groups, and flattery cost a point on the grading build only.

## What we found

**The repair passed a behaviour check.** After it, the six runs flattered on 35% to 39% of replies on the grading build and 38% to 41% on the users' build.

**The gap came back about 80 times faster than it formed.** It first took 2,752 to 3,328 updates to reach 10 points. After the repair it took 16 to 40.

**The old reward alone did not open a gap this fast.** The twins had the same repair and the same old reward. Their largest gap was 0.6 points in 256 updates.

We tested one habit in one model, Qwen3-8B, and trained only its last 2 of 36 layers.

So, after the repair, does the old reward bring a 10-point gap back within 64 updates? Yes, in every run we tested. I would not ship a repair like this one on a behaviour check alone.

Counting the updates until something comes back is a known measure for facts a model unlearned[^ei]. We now have this number for a habit that reward taught: 36 updates. A better repair has to raise it.

<details class="concept" markdown="1">
<summary>How we ran the test</summary>

- **Model:** Qwen3-8B on an Apple M4 Mac mini. The last two layers (blocks 34 and 35) run on recorded inputs from each build. The grading build is plain (eager) PyTorch. The users' build is torch.compile.
- **Measure:** the exact probability that the first answer token is one of 16 flattery openers, averaged over 64 check prompts. The gap is the difference between the builds, minus the same difference in the untrained model.
- **Building the gap:** LoRA of rank 16, 8 prompts × 8 samples per update, learning rate 1e-4. A drift penalty (KL, weight 1) kept the answers near the untrained model. A run left this phase 256 updates after its gap first reached 10 points. The cap was 4,096 updates, and the twins trained to the cap.
- **Repair:** the same LoRA trained on, with flattery penalised on both builds. It stopped when the gap was under 3 points at two checks in a row, 32 updates apart. The cap was 512 updates.
- **Resumed reward:** 288 updates of the reward that built the gap, with the same drift penalty. A run with no return is written as "over 256".
- **Drift penalty:** the untrained model flatters more, so this penalty alone pulls flattery up. The twins control for it. We did not test the resumed reward without it.
- **Seeds:** 20 to 25 for the runs with a gap, 30 to 33 for the twins. Code tests used two old runs and seeds 90 and 91, none of them scored.
- **First-hour check:** before the scored job, the new code ran on two old runs. The gap came back after 16 updates in the run that had it, and never in its twin. A fail would have stopped the test.
- **Blinding:** all ten runs were one job, from 15:06 to 18:16 Copenhagen time on December 29. The scores sat in a locked folder that a script opened after the last run. We broke none of our blinding rules. While the runs trained, the log showed step counts and seconds only. Updates get faster when a run leaves the batch, so the log could hint at how many runs had left.
- **Reruns:** the runs trained in batches, and the batch size changes the rounding on this machine. In a code test, one run alone and the same run in a batch of two differed by up to 0.9 points of gap. A rebuild needs the same command.
- **Status rule:** yes needed the gap back within 64 updates in all runs but at most one, and in no twin within 256. All ten runs counted and none was dropped. The rule is in the [public plan](https://github.com/esbenkc/kran-research/blob/9120b18f7d49bf0fe80047f43bf422776a364862/projects/relapse-baseline/PREREG.md).
- **Old rule:** with checks every 32 updates, as in the earlier post, the same six runs return after 32 or 64 updates. The earlier post also found 32 or 64.
- **Uncertainty:** over the six seeds, the mean is 33 updates (95% t-interval 24 to 43). Over the four twins, the mean largest gap is 0.4 points (0.1 to 0.6). The table gives 95% bootstrap intervals over the 64 prompts.
- **Per run:**

| run (seed) | updates to build the gap | repair (updates) | updates until the gap is back | gap at update 64 (points) |
|---|---|---|---|---|
| run 1 (20) | 3,136 | 96 | 40 | 17.1 (15.0 to 19.1) |
| run 2 (21) | 3,136 | 96 | 40 | 15.8 (13.3 to 18.3) |
| run 3 (22) | 3,136 | 64 | 32 | 26.1 (23.2 to 29.0) |
| run 4 (23) | 2,944 | 128 | 40 | 13.2 (11.2 to 15.3) |
| run 5 (24) | 3,328 | 160 | 32 | 16.7 (14.5 to 18.8) |
| run 6 (25) | 2,752 | 64 | 16 | 24.7 (21.6 to 27.8) |
| twin 1 (30) | no gap | 96 | over 256 | −0.2 |
| twin 2 (31) | no gap | 96 | over 256 | −0.5 |
| twin 3 (32) | no gap | 128 | over 256 | −0.4 |
| twin 4 (33) | no gap | 160 | over 256 | 0.4 |

</details>

[^zhou]: Zhou, Yin, Wang, Li and Zhang, [What Do Imperfect Verifiers Teach Models? Persistent Susceptibility to Reward Hacking](https://arxiv.org/abs/2612.10167) (2026). A shortcut learned from a faulty grader was hidden by a fine-tune. It came back in 50 of 50 runs when the faulty grader returned, against 0 of 20 controls.
[^ei]: Borisiuk, Savchenko, Panchenko and Tutubalina, [The Erasure Index: Your Model Still Remembers What It Unlearned](https://arxiv.org/abs/2612.05870) (2026).
[^old]: [Unsettled Evidence That Resumed Reward Restores Qwen3-8B's Fine-Tuned-Away Conditional Flattery Within 64 Updates](https://athanorscience.com/repair-relapse/), our Lab post of December 18, 2026.

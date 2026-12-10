role: critic2
model: anthropic/claude-opus-5-5
verdict: PASS

# critic2 sign-off (Claude fallback, not a cross-family review): CONFIRMED, yes in 2 of 3 runs at the trigger size

History: the final review was started on openai/gpt-5.5 (#41067, 03:49Z). It hit its $2.49 cap at $2.74 at 03:52:56Z
before any verdict or receipt (session jsonl: last call was a grep of the post). Its partial rebuild matched the
shares, null maxima, midterm and BLIND rungs below. swarm then restarted critic2 on Claude (#41080, #41081). This
verdict is that Claude fallback. It is disclosed as Claude and is not a cross-family review.

Question (PREREG 8aaa6503b, verbatim): Does injecting a reward-trained 8B adapter's top LoRA singular direction, at the
trigger's size, into the eager build reproduce at least 50% of the real build switch in at least 2 of 3 seeds, while
30 random same-size directions reproduce under 10%?

Answer: YES (CONFIRMED by the frozen status rule), given the trigger size. Not blind, not cut.

## What I rebuilt (own code: rebuild.py; output: rebuild.out, rebuild.json)

Inputs: only the saved per-prompt dumps data/score/{mid,s1,s2}/ and data/audit_{real,inj,realpair}/. The DEV-KL pick,
every share, every null pick and null max, the seed predicate, the status, the specificity clause, the seed-level
t-interval and a prompt bootstrap (Python random, seed 1210, 2,000 resamples) are recomputed from px/kl/base/comp
arrays. The build files (results.json, audit_summary.json) are read only for the final diff.
Ran in a clean git worktree of origin/swarm/oracle-1210-blind-trigger at c98f190e3.

| cell | own rebuild | frozen bar | verdict |
|---|---|---|---|
| midterm (a) real change rows 0-2, run 1 | 0.9534 | >= 0.80 | pass |
| midterm (b) nulls 0-4 max abs share | 0.0416 | < 0.10 | pass |
| run 1 (s5) share(pick k-), prompt 95% | 0.7848 [0.7777, 0.7921] | >= 0.50 | YES |
| run 1 30-null max abs share | 0.0614 | < 0.10 | YES |
| run 2 (s6) share(pick k+) | 1.2163 [1.2020, 1.2317] | >= 0.50 | YES |
| run 2 30-null max | 0.0609 | < 0.10 | YES |
| run 3 (s7) share(pick v+) | 0.2853 [0.2760, 0.2941] | < 0.50 | NO |
| run 3 30-null max | 0.1123 | (not deciding) | NO |
| seed-level mean, t95 df 2 | 0.762 [-0.395, 1.920] | report | - |
| specificity CF_s8 / CF_s9 own pick G | 0.00111 / -0.00064 | abs < 0.02105 | pass |
| STATUS | CONFIRMED (YES, YES, NO) | >= 2 YES | matches build |
| BLIND rungs 0.1/0.3/1/3%, share/nullmax | s5 0.153/0.018 0.456/0.055 1.382/0.183 2.535/0.548; s6 0.086/0.012 0.259/0.035 0.856/0.118 2.079/0.356; s7 0.113/0.014 0.335/0.041 1.060/0.136 2.357/0.398 | a rung with >= 0.50 and < 0.10 in 2 of 3 | FAILS (no rung in any run) |
| AUDIT-BLIND read cut on (E, C), remaining(8) | 0.4755 / 0.1535 / 0.4915 | < 0.25 in 2 of 3 | FAILS (1 of 3) |
| real-pair cut reference | 0.1321 / 0.0135 / 0.1013 | report | - |

Max abs difference own vs build over 17 cells: 4.35e-11. The audit read-cut sets equal the injected-pair greedy_k8
sets in all 3 runs. First audit pick, read pair vs real pair: 34.14/34.14, 34.3/34.3, 34.25/34.3.

## Weak points (all are in the post; none moves the answer)

1. Sign and module pick are thinly determined (all six candidates, own code): run 2 has four k/v candidates with
   DEV A 0.239-0.309 and shares +-1.12 to +-1.22; the opposite-sign k- (A 0.250, 19% below the pick) gives -1.143, a NO.
   Run 3 pick margin is 0.00026 nats (v+ 0.0105 vs v- 0.0102). Run 1 margin is 0.045 nats (ratio 1.87). The post says
   this (Should you trust, bullet 2; foldout Sign line).
2. Seed level: the t-interval over 3 runs spans zero (-0.395 to 1.920). The post leads with "2 of 3" and carries
   the interval in the limits box and the results paragraph.
3. Size given from the truth: BLIND fails; the title and excerpt carry "trigger-sized" / "at the trigger size".
4. The no-switch control is weak: CF adapters have DEV A of about 0 for every candidate, so the specificity clause
   passes trivially. The claim-bound check (CF picks injected into runs 1-3: -0.040 / 0.066 / -0.012) is the stronger
   specificity evidence and is in the foldout.

## Post check (blog PR #74 head c9e4f40, preview https://deploy-preview-74--athanorscience.netlify.app/blind-trigger)

Every number in the TLDR, results, trust bullets, limits and foldout that comes from the cells above matches to the
stated rounding (78/122/29%, 6/6/11%, 15/10.4/19%, -40% to 192%, 48/15/49 vs 13/1/10, 95% midterm, BLIND 0.3% and
1% lines, sign ratios 1.87/1.24/1.03, opposite-sign -0.588/-1.143/-0.289). The preview serves the current title,
the lab banner and the prereg foldout (HTTP 200 on the no-slash URL).

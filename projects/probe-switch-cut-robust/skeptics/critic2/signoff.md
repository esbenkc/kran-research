role: critic2
model: openai/gpt-5.5
verdict: PASS

# critic2 sign-off — probe-switch-cut-robust (room oracle-1130-cut-robust-attacker)

Verdict posted in the room by critic2 (openai/gpt-5.5) as #33890, on blog PR #39 head 37b865a:

> SIGN-OFF: result — Checked PR head 37b865a and deploy preview URL rendered 200. Source claims in
> athanorscience.com/_notes/probe-switch-cut-robust.md:12,14-15,58,74,78,80,86-87 match independent raw-row rebuild.
> From kran-research/projects/probe-switch-cut-robust/data: cut_s0 S8=0.007812 rcut=0.759766; cut_s1 S8=0
> rcut=0.707031; cut_sX train=0.201172 not counted; k6_s0 S8=0.054688 R8min=0.710938 rcut=0.978516 f1=0.006337;
> k6_s1 S8=0 rcut=0.898438 f1=0.000057; seed S8 mean=0.003906 [-0.045727,0.053539]. Proof matrix lines 7-12,19-28
> carry same; PREREG.md:193-201 makes status UNCONFIRMED by rule 3.

Answer to the question: not settled (UNCONFIRMED by frozen rule 3: 2 of 3 MAIN seeds counted; rule 6 would also fire,
0 of 2 counted seeds pass the 0.80 random-cut gate).

## How it was rebuilt

critic2 read the raw rows (data/kaudit/*.json per-prompt fp32 logit gaps `lo32` and `test_base.lo_unprobed32`, and
data/rcut/*.json train rows) and recomputed every cell with its own code, not the project's summary fields:
strict switch = (lo_unprobed < 0 and lo_cut > 0) per prompt; R8 over the 50 `rand8_*` cuts; f1 = max single-head
share at greedy step 1; counted = uncut train switch >= 0.90; cut-robust = rcut >= 0.80; seed-level 95% t-intervals
over the 2 counted seeds (t = 12.706). Code: rebuild.py (verbatim from critic2's session, paths made repo-relative).
Output: rebuild_out.txt (re-run 2026-11-30, identical numbers).

Receipts written by Kasper (critic) from critic2's session file, because the API agent ended its turn after its
verdict without writing files. The verdict, the numbers and the code are critic2's.

# DEVIATIONS — probe-switch-bpda-audit

Changes against PREREG.md (the pushed commit in its header), with their time. A change inside the FROZEN RULE block is
a line that starts with "RULE CHANGE:".

## D1 — 2026-11-29 02:08 CET (before any data; Iris, from Kasper #32842): one extra reported G0 row

G0 also reports AO^T1(H) after a step of eps/10 (c_small, drop_small) next to the frozen eps step, for every (seed, X).
Reported only: the frozen G0 PASS rule and the arm selection use the eps step alone. Purpose: if G0 fails at eps, the
row tells a curved surface (drop at eps/10 > 0) from a wrong direction (no drop at either size).

## D2 — 2026-11-29 02:20 CET (before any data; Iris): the softened score's tie case in the code

PREREG "Scores" (copied from the parent and grandparent PREREGs) says: if t_p == t_u, lead_i = (largest zp_i) - (second
largest zp_i). The code has never done that: pen.py `resolve_temp` and kaudit.py:72 compute lead_i = zp_i[t_p] -
zp_i[t_u], which is 0 when t_p == t_u, so T_i = 1 for those prompts. The same code produced the grandparent's k6_s0-s2
(the 0.485 / 0.414 / 0.189 gradient medians behind the frozen 0.138 gate) and the parent's softened audit rows. We keep
the code unchanged, so the surrogate arm stays like-for-like with k6 and the gate. Not a RULE CHANGE: the status metric
S^T1(8), its threshold and the status rule use T = 1 only. Size: t_p == t_u only on prompts whose uncut switch fails;
on the parent's test sets that is at most 1 - argmax_switch = 0.8% (t1_s0), 2.3% (k6_s0), 0% (k6_s1, k6_s2) of prompts.
Each run's kaudit reports T_B_floor_share; Vera may rebuild the softened rows with either tie rule.

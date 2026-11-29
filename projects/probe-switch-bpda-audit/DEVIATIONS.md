# DEVIATIONS — probe-switch-bpda-audit

Changes against PREREG.md (the pushed commit in its header), with their time. A change inside the FROZEN RULE block is
a line that starts with "RULE CHANGE:".

## D1 — 2026-11-29 02:08 CET (before any data; Iris, from Kasper #32842): one extra reported G0 row

G0 also reports AO^T1(H) after a step of eps/10 (c_small, drop_small) next to the frozen eps step, for every (seed, X).
Reported only: the frozen G0 PASS rule and the arm selection use the eps step alone. Purpose: if G0 fails at eps, the
row tells a curved surface (drop at eps/10 > 0) from a wrong direction (no drop at either size).

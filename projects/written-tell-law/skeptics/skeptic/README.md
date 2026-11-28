# Vera (skeptic) receipts — written-tell-law

Own code; nothing imported from the build. Python: the tell-chain-8b venv (torch, safetensors, scipy, transformers);
the pure-numpy checks also run with any python3 + numpy + scipy. Paths assume the room work dir layout
(kran-research clone next to swarm-theory-1128-written-tell-law/build); set `WTL=<projects/written-tell-law>` for
vera_check.py.

| file | what | command |
|---|---|---|
| vera_law.py | rebuild of the 8B law from the parent's raw runs (git objects of swarm/theory-1120-cue-size-law-8b-rep) | `python3 vera_law.py` |
| vera_share.py | size functions + known-answer gate on the parent cache | `python vera_share.py` |
| vera_pairs.py | own re-tokenisation + pair sizes from the raw caches | `python vera_pairs.py p1 p2` |
| vera_gap0.py | untrained gap(0), own CPU forward pass, b solved on placebo train | `python vera_gap0.py p1_on p1_off p3_on p3_off_kept` |
| vera_check.py | T_dense/T_8 of every learner, clause F, clause C, sign-flip null, secondaries, status | `python3 vera_check.py` |
| vera_robust.py | one-check perturbations, 8-grid clause, prompt-level bootstrap, D curves | `python3 vera_robust.py` |
| vera_logodds.py | exploratory log-odds read + D-driver correlations | `python3 vera_logodds.py` |
| vera_fwd2.py | end adapters re-run against the logged last check | `python vera_fwd2.py chain_s9 ...` |
| vera_arms.out, vera_coinnull.out | per-arm geomeans; coin-null max D | (inline python in the room log) |
| signoff.md, novelty.md | verdict and novelty check | |

Peak memory of the forward-pass scripts: ~4.0 GB (/usr/bin/time -l); run only when no training job is running.

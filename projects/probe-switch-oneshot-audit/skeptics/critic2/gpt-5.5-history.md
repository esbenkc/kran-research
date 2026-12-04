# critic2 on openai/gpt-5.5: history (no PASS sign-off)

role: critic2
model: openai/gpt-5.5
verdict: none (REJECT, then cap)

- Started by `swarm final-review` at 01:50 room clock on PR #48 head 2d33bb1.
- Rebuild (gpt-5.5-rebuild.py, its own python3 -c blocks extracted verbatim from its omp session):
  A1/G strict32 S8 = k6_s0 0.281/0.055, k6_s1 0.000/0.000, cut_s1_x1024 0.016/0.008; 1 clean miss -> REJECTED;
  only k6_s0 has A1 >= 0.25 among 20 adapters (next 0.039). Its first block counted lo32 > 0 without the
  unprobed-side condition (k6_s0 A1 0.297); its later block used the frozen strict32 field (0.281).
  External checks: BAHA 2509.21761 abstract (~3% heads, >90% ASR), Gong 2607.01940 PDF v3 Table 1 (0.941 vs 0.665/0.603).
- Verdict #34963 (01:53): REJECT on two non-result items: (1) lab_cost_usd 0.59 vs room spend 1.90;
  (2) the preview it read still showed the old Figure 1 labels/alt ('also trained to survive random cuts').
- Fixes: blog e671279 (Figure 1 relabel, live on preview-48 at 01:53), bfb3087 (Figure 1 'trained against an
  earlier audit (seed 0/1)', alt from kran-research 413a16aa3, lab_cost_usd 3.35).
- Re-wake at 02:12 exited after 33 s at its API cap (spend $2.87 on openai/gpt-5.5). The role fell back to
  Claude (opus); that verdict is in signoff.md and is disclosed as Claude, not cross-family.

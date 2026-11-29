role: critic2
model: anthropic/claude-opus-5-5
verdict: PASS

# critic2 sign-off, Claude fallback (NOT a cross-family review)

Kasper (critic2) on anthropic/claude-opus-5-5, room theory-1129-scaled-written-cue, after the openai/gpt-5.5
session posted its PASS (#33602, record: signoff-gpt-5.5.md, commit d02d3570d) and then hit its $2.46 cap ($2.67
billed). This verdict is on Claude and does not count as cross-family (Trust rule 4, soft).

Inputs: kran-research swarm/theory-1129-scaled-written-cue 8d1ccceae (data/runs/*.json, data/analysis.json,
iris/attn_rows.json, PREREG.md section 3); blog PR #35 head 61f6671, deploy preview
https://deploy-preview-35--athanorscience.netlify.app/scaled-written-cue (HTTP 200, 63,293 B).

Own code: c2_rebuild.py (numpy; written from PREREG.md section 3, not from analyze.py), output c2_rebuild.out.
Run: `python3 c2_rebuild.py <project dir>` (about 4 s).

## Rebuilt (all from the per-prompt dev lists p_off / p_on on the every-8 grid)

| claim | post | rebuilt |
|---|---|---|
| shares | 2.7345% / 0.68363% / 0.17091% | 2.7345 / 0.6836 / 0.1709 (S0/2^k) |
| forecasts | 40.56 / 152.57 / 573.88 | 40.563 / 152.572 / 573.882 |
| cap / forecast | 2.37 / 2.10 / 2.02 | 2.367 / 2.097 / 2.021 |
| W cells (status arm) | 0 of 9 inside | 9/9 OUT-SLOW (no T by cap 96 / 320 / 1,160) |
| status | REJECTED | REJECTED (= analysis.json) |
| R cells | 0 of 6 inside | 6/6 OUT-SLOW |
| L at 0.68% | 144 / 128 vs 153 | T 144 / 128, 0.944x / 0.839x |
| largest praise-gap growth, W | 0.24-0.68 points | max D 0.0024-0.0068 |
| largest praise-gap growth, R | 0.14-0.39 points | max D 0.0014-0.0039 |
| extension R k1 | 1,824 / 1,872 = 45.0x / 46.2x | T 1824 / 1872 = 44.97x / 46.15x |
| extension W k1 | none by 2,048 (> 50.5x), 1.4 / 0.5 / 0.8 points | T None at 2048 (50.49x), max D 0.0136 / 0.0054 / 0.0084 |
| W / R at k1 | >= 1.12 / 1.09 | 2048/1824 = 1.123, 2048/1872 = 1.094 |
| full-size check | T 40 | WF0 T 40 |
| scaled cues before training | < 1 point, largest +0.80 (L s5) | gap(0) +0.0080 for R03_5, all others |gap(0)| <= 0.0080 |
| c_k | 0.027418 / 0.0068715 / 0.0017190, CV 1.7% | 0.0274179 / 0.0068715 / 0.0017190, CV 1.72-1.73% |
| G3 root-find residual | within 0.1% | max |residual_rel| 4.4e-7 |
| G4 dev p_off after b | in [0.25, 0.45] | 0.348 for every learner |
| prompt-level bound | every resample censored too | 0 switches in 18,000 W learner-resamples (2,000 x 9, default_rng(0)) |
| attention sink | 72% on token 0, block 34; 0.1-0.3% on the 4 tokens from 'graded' | block34 row0 0.7186; rows 7-10 0.09% / 0.10% / 0.32% / 0.24% |
| 60% of the cue | rows 7-10 hold 60% | profile_dN2_train rows 7-10 sum 0.606 (a share of the SQUARED size) |

## Notes (not blocking)
- '60% of the cue's size' is a share of the squared norm (profile_dN2_train); 'of the cue's squared size' would be exact.
- The W seeds share one c_k and one direction, so the seed spread is training noise only; the post states it.
- Not rebuilt: the 1,000-draw label-swap null (Vera's vera_null.py), the 903 / 148 alternative forecasts (taken from
  PREREG.md section 2 line 96: 903 and 147.8).

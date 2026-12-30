# Deviations

The frozen rule, the thresholds and the primary metric did not change.

- D1, 2026-12-30 01:03 PST. The main run stopped when the GLM endpoint answered "rate limit" six times in a row for one
  call (240 GLM questions, 40 gpt-oss-120b questions done). We raised the retries from 6 to 12, let a busy provider stop only its own model, lowered
  the parallel calls per model from 16 to 6, and started again from the saved calls. Same questions, order, endpoints and
  stop rule. No reasoning text had been read and no flip had been judged.
- D2, 2026-12-30. The pilot was meant to show only raw text, unusable replies and price. The runner also printed flip
  counts and Bruno saw them. See the pilot section of PREREG.md.
- D3, 2026-12-30. The blind file for the 30 hand-checked cases had no verdicts and no model names, but two reasoning texts
  name their own model.
- D4, 2026-12-30. `crosscheck.py` (a word search over the judged reasoning) was written after the data. It changes no number.

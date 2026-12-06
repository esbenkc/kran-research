# iris/ — pre-data forecasts (Iris, research)

Computed before any RL update, from the parent's cached block-34 inputs (stack-conditional-8b, eager vs compiled).

- `forecast.py` -> `forecast.json`: answer-row attention (blocks 34, 35), the real offset's per-row post-norm sizes, the
  law-layout yardstick K, and the attention-weighted forecasts for REPLAY, P, P0-2 and the report-only readings.
- `forecast_extra.py` -> `forecast_extra.json`: arm M and the plain-law sizes (numpy only).

Both run in about 10 s on CPU (~3.5 GB for `forecast.py`). PREREG.md section 2 quotes their numbers.

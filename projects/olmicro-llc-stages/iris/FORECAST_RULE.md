# SUPERSEDED by iris/rrr_forecast_rule.md (Felix #35098: one rule, Kasper #35097 verbatim). Kept for the record.

Frozen before any `data/calib/rrr*` file exists (only h_max at index 0 = 174.04 is known, Bruno #35093).
The forecast is the committed code `iris/rrr_forecast_cells.py` (commit e984644cb), unchanged: the prediction
for each of the 9 grid cells is `cell(H*, gamma, c)` evaluated at the MEASURED H* (max of h_max at indices 0, 19,
38) that calib.py uses. No constant is refitted.

Measured per cell: reading/truth = mean over the 3 seeds of lambda_hat / 4,420,000; settles = all 3 seeds have
halves within 2% (PREREG 2(3)).

The forecast HOLDS if all three:
1. Level: in every one of the 9 cells, |measured reading/truth - predicted reading/truth| <= 0.10.
2. Order: Spearman rank correlation between predicted and measured reading/truth over the 9 cells >= 0.8.
3. Gate: the forecast's gate call is right: it predicts the gate FAILS (no settled cell within 10%); it holds on
   this item if the measured gate fails.
It FAILS if 1 or 2 fails. Reported, not scored: the predicted vs measured settling of each cell, and the error of
the setting the frozen selection rule picks (forecast band, #35084: -45% to -75%).

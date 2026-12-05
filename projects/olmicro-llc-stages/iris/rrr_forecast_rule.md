# G1 match rule (THE rule; Kasper #35097 verbatim, chosen by Felix #35098). Replaces iris/FORECAST_RULE.md.

Frozen before any data/calib/rrr* file exists. Prediction per cell = the committed iris/rrr_forecast_cells.py
(e984644cb), function cell(H*, gamma, c), evaluated at the measured H* used by calib.py; no refit, no edits.

G1 holds if
(a) the measured settle/not-settle call agrees in >= 8 of 9 cells,
(b) the measured reading/truth (3-seed mean) is within 0.10 of the forecast row at the measured H* in >= 7 of 9
    cells, and
(c) Spearman over the 9 cells >= 0.8.
Otherwise G1 fails. Per-cell agreement is reported either way.

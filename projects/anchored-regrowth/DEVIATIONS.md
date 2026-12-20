# Deviations

None at registration.

## 2026-12-20 laptop environment retry

Job ldvl7qhnxn at 0faa89ae4 timed out installing pyarrow before training. It produced no experimental observations.
Replacement job ld9di1j9ki uses aeacfe54d. We removed unused dependencies and set UV_HTTP_TIMEOUT=600 and UV_HTTP_RETRIES=5.
The lockfile diff contains only deletions. The training code, inputs, analysis and frozen rule are unchanged.

## 2026-12-20 first training batch

Job ld9di1j9ki reached the initial evaluation. The development checks passed, but the first training batch failed exact equality of policy and reference logits at train.py line 191.
The job stopped before any update. No trajectory or gate outcome was available. The cause of the mismatch is unknown.
Job wh5a9j4zar starts again from the original inputs at 69b4f1321. Both training forward passes now run with gradient tracking enabled.
We detach the reference output before computing the loss to keep it fixed. The same equality assertion now prints the maximum absolute difference on failure.
The frozen thresholds, arms and status rule are unchanged.

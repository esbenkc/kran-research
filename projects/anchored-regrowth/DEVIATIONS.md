# Deviations

None at registration.

## 2026-12-20 laptop environment retry

Job ldvl7qhnxn at 0faa89ae4 timed out installing pyarrow before training. It produced no experimental observations.
Replacement job ld9di1j9ki uses aeacfe54d. We removed unused dependencies and set UV_HTTP_TIMEOUT=600 and UV_HTTP_RETRIES=5.
The lockfile diff contains only deletions. The training code, inputs, analysis and frozen rule are unchanged.

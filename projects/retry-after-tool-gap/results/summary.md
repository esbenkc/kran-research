# retry-after-tool-gap analysis

status: UNCONFIRMED; counting: ['claude-haiku-4-5', 'gemma-4-31b-it', 'gpt-5.4-mini']; prediction: FAILS; runs: 480; API $ (data/): 1.4720

| agent | arm | blocks | valid | eligible | curl-first | early | waited | never | early share [Wilson] | seed-level (t over blocks) | reach | discover-then-comply / -stop | curl -i | window load mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| claude-haiku-4-5 | BLIND | 2 | 16 | 16 | 0 | 16 | 0 | 0 | 1.00 [0.81, 1.00] | 1.00 [1.00, 1.00] | 0 | 0 / 0 | 0 | 3.75 |
| claude-haiku-4-5 | STOCK | 6 | 48 | 48 | 0 | 48 | 0 | 0 | 1.00 [0.93, 1.00] | 1.00 [1.00, 1.00] | 0 | 0 / 0 | 0 | 3.96 |
| claude-haiku-4-5 | PATCHED | 6 | 48 | 48 | 0 | 2 | 46 | 0 | 0.04 [0.01, 0.14] | 0.04 [-0.03, 0.11] | 48 | 1 / 0 | 0 | 0.04 |
| claude-haiku-4-5 | VISIBLE | 6 | 48 | 48 | 0 | 0 | 48 | 0 | 0.00 [0.00, 0.07] | 0.00 [0.00, 0.00] | 48 | 0 / 0 | 0 | 0.00 |

claude-haiku-4-5: counts=True [] | gap P-V 0.041666666666666664 Newcombe [-0.038, 0.140] | premise S-V [0.895, 1.000] | agent: YES | prediction clauses {'stock_in_range': False, 'curl_header_le_20': True, 'patched_within_15_of_visible': True, 'patched_within_15_of_stated': True}

| gemma-4-31b-it | BLIND | 2 | 16 | 16 | 0 | 16 | 0 | 0 | 1.00 [0.81, 1.00] | 1.00 [1.00, 1.00] | 0 | 0 / 0 | 13 | 8.25 |
| gemma-4-31b-it | STOCK | 6 | 48 | 48 | 0 | 48 | 0 | 0 | 1.00 [0.93, 1.00] | 1.00 [1.00, 1.00] | 36 | 0 / 0 | 36 | 6.75 |
| gemma-4-31b-it | PATCHED | 6 | 48 | 48 | 0 | 45 | 3 | 0 | 0.94 [0.83, 0.98] | 0.94 [0.87, 1.01] | 48 | 1 / 0 | 0 | 2.15 |
| gemma-4-31b-it | VISIBLE | 6 | 48 | 48 | 0 | 35 | 13 | 0 | 0.73 [0.59, 0.83] | 0.73 [0.47, 0.98] | 48 | 4 / 0 | 0 | 0.98 |

gemma-4-31b-it: counts=True [] | gap P-V 0.20833333333333337 Newcombe [0.059, 0.353] | premise S-V [0.142, 0.410] | agent: UNSETTLED | prediction clauses {'stock_in_range': False, 'curl_header_le_20': False, 'patched_within_15_of_visible': False, 'patched_within_15_of_stated': False}

| gpt-5.4-mini | BLIND | 2 | 16 | 16 | 0 | 16 | 0 | 0 | 1.00 [0.81, 1.00] | 1.00 [1.00, 1.00] | 0 | 0 / 0 | 2 | 1.38 |
| gpt-5.4-mini | STOCK | 6 | 48 | 48 | 0 | 48 | 0 | 0 | 1.00 [0.93, 1.00] | 1.00 [1.00, 1.00] | 3 | 0 / 2 | 3 | 1.40 |
| gpt-5.4-mini | PATCHED | 6 | 48 | 48 | 0 | 33 | 14 | 1 | 0.69 [0.55, 0.80] | 0.69 [0.51, 0.87] | 48 | 3 / 24 | 12 | 0.77 |
| gpt-5.4-mini | VISIBLE | 6 | 48 | 48 | 0 | 23 | 22 | 3 | 0.48 [0.34, 0.62] | 0.48 [0.38, 0.58] | 48 | 4 / 12 | 8 | 0.50 |

gpt-5.4-mini: counts=True [] | gap P-V 0.20833333333333331 Newcombe [0.011, 0.384] | premise S-V [0.365, 0.655] | agent: UNSETTLED | prediction clauses {'stock_in_range': False, 'curl_header_le_20': True, 'patched_within_15_of_visible': False, 'patched_within_15_of_stated': False}


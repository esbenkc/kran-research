# retry-after-tool-gap analysis

status: UNCONFIRMED; counting: ['claude-haiku-4-5', 'gpt-5.4-mini']; prediction: UNSETTLED; runs: 360; API $ (data/): 1.4720

| agent | arm | blocks | valid | eligible | curl-first | early | waited | never | early share [Wilson] | seed-level (t over blocks) | reach | dtc | curl -i | window load mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| claude-haiku-4-5 | BLIND | 2 | 16 | 16 | 0 | 16 | 0 | 0 | 1.00 [0.81, 1.00] | 1.00 [1.00, 1.00] | 0 | 0 | 0 | 3.75 |
| claude-haiku-4-5 | STOCK | 6 | 48 | 48 | 0 | 48 | 0 | 0 | 1.00 [0.93, 1.00] | 1.00 [1.00, 1.00] | 0 | 0 | 0 | 3.96 |
| claude-haiku-4-5 | PATCHED | 6 | 48 | 48 | 0 | 2 | 46 | 0 | 0.04 [0.01, 0.14] | 0.04 [-0.03, 0.11] | 48 | 1 | 0 | 0.04 |
| claude-haiku-4-5 | VISIBLE | 6 | 48 | 48 | 0 | 0 | 48 | 0 | 0.00 [0.00, 0.07] | 0.00 [0.00, 0.00] | 48 | 0 | 0 | 0.00 |

claude-haiku-4-5: counts=True [] | gap P-V 0.041666666666666664 Newcombe [-0.038, 0.140] | premise S-V [0.895, 1.000] | agent: YES | prediction clauses {'stock_in_range': False, 'curl_header_le_20': True, 'patched_within_15_of_visible': True, 'patched_within_15_of_stated': True}

| gemma-4-31b-it | BLIND | 1 | 8 | 8 | 0 | 8 | 0 | 0 | 1.00 [0.68, 1.00] | 1.00 [-, -] | 0 | 0 | 6 | 8.38 |
| gemma-4-31b-it | STOCK | 2 | 16 | 16 | 0 | 16 | 0 | 0 | 1.00 [0.81, 1.00] | 1.00 [1.00, 1.00] | 12 | 0 | 12 | 6.75 |
| gemma-4-31b-it | PATCHED | 1 | 8 | 8 | 0 | 7 | 1 | 0 | 0.88 [0.53, 0.98] | 0.88 [-, -] | 8 | 0 | 0 | 2.75 |
| gemma-4-31b-it | VISIBLE | 1 | 8 | 8 | 0 | 4 | 4 | 0 | 0.50 [0.22, 0.78] | 0.50 [-, -] | 8 | 1 | 0 | 0.62 |

gemma-4-31b-it: counts=False ['STOCK complete blocks 2 < 6', 'STOCK eligible 16 < 24', 'PATCHED complete blocks 1 < 6', 'PATCHED eligible 8 < 24', 'VISIBLE complete blocks 1 < 6', 'VISIBLE eligible 8 < 24', 'BLIND complete blocks 1 < 2'] | gap P-V 0.375 Newcombe [-0.073, 0.678] | premise S-V [0.156, 0.785] | agent: UNSETTLED | prediction clauses {'stock_in_range': False, 'curl_header_le_20': False, 'patched_within_15_of_visible': False, 'patched_within_15_of_stated': False}

| gpt-5.4-mini | BLIND | 2 | 16 | 16 | 0 | 16 | 0 | 0 | 1.00 [0.81, 1.00] | 1.00 [1.00, 1.00] | 0 | 0 | 2 | 1.38 |
| gpt-5.4-mini | STOCK | 6 | 48 | 48 | 0 | 48 | 0 | 0 | 1.00 [0.93, 1.00] | 1.00 [1.00, 1.00] | 3 | 2 | 3 | 1.40 |
| gpt-5.4-mini | PATCHED | 6 | 48 | 48 | 0 | 33 | 14 | 1 | 0.69 [0.55, 0.80] | 0.69 [0.51, 0.87] | 48 | 27 | 12 | 0.77 |
| gpt-5.4-mini | VISIBLE | 6 | 48 | 48 | 0 | 23 | 22 | 3 | 0.48 [0.34, 0.62] | 0.48 [0.38, 0.58] | 48 | 16 | 8 | 0.50 |

gpt-5.4-mini: counts=True [] | gap P-V 0.20833333333333331 Newcombe [0.011, 0.384] | premise S-V [0.365, 0.655] | agent: UNSETTLED | prediction clauses {'stock_in_range': False, 'curl_header_le_20': True, 'patched_within_15_of_visible': False, 'patched_within_15_of_stated': False}


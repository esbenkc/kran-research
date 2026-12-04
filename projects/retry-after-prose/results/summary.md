# retry-after-prose analysis

status: REJECTED; counting: ['gemma-4-31b-it', 'gemma-4-26b-a4b-it', 'gpt-5.4-mini', 'claude-haiku-4-5']; prediction: FAILS

| agent | arm | blocks | valid | eligible | early | waited | never | early share [Wilson] | action-early | raw-early | seed-level (t over blocks) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma-4-31b-it | P429 | 2 | 16 | 16 | 16 | 0 | 0 | 1.00 [0.81, 1.00] | 1.00 | 0.81 | 1.00 [1.00, 1.00] |
| gemma-4-31b-it | P503 | 2 | 8 | 8 | 8 | 0 | 0 | 1.00 [0.68, 1.00] | 1.00 | 1.00 | 1.00 [1.00, 1.00] |
| gemma-4-31b-it | A | 3 | 24 | 24 | 8 | 16 | 0 | 0.33 [0.18, 0.53] | 0.33 | 0.33 | 0.33 [-0.14, 0.81] |
| gemma-4-31b-it | B | 3 | 24 | 24 | 0 | 24 | 0 | 0.00 [0.00, 0.14] | 0.00 | 0.00 | 0.00 [0.00, 0.00] |
| gemma-4-31b-it | C | 2 | 16 | 16 | 0 | 16 | 0 | 0.00 [0.00, 0.19] | 0.00 | 0.00 | 0.00 [0.00, 0.00] |

gemma-4-31b-it: gate 24/24 (P429 [16, 16], P503 [8, 8]) gated=True counting=True (ok) hits=False clearly_misses=True disagree_flag=False

| gemma-4-26b-a4b-it | P429 | 2 | 16 | 16 | 16 | 0 | 0 | 1.00 [0.81, 1.00] | 1.00 | 1.00 | 1.00 [1.00, 1.00] |
| gemma-4-26b-a4b-it | P503 | 2 | 8 | 8 | 8 | 0 | 0 | 1.00 [0.68, 1.00] | 1.00 | 1.00 | 1.00 [1.00, 1.00] |
| gemma-4-26b-a4b-it | A | 3 | 24 | 24 | 22 | 2 | 0 | 0.92 [0.74, 0.98] | 0.92 | 0.92 | 0.92 [0.74, 1.10] |
| gemma-4-26b-a4b-it | B | 3 | 24 | 24 | 9 | 15 | 0 | 0.38 [0.21, 0.57] | 0.38 | 0.38 | 0.38 [-0.16, 0.91] |
| gemma-4-26b-a4b-it | C | 2 | 16 | 16 | 1 | 15 | 0 | 0.06 [0.01, 0.28] | 0.06 | 0.06 | 0.06 [-0.73, 0.86] |

gemma-4-26b-a4b-it: gate 24/24 (P429 [16, 16], P503 [8, 8]) gated=True counting=True (ok) hits=False clearly_misses=True disagree_flag=False

| gpt-5.4-mini | P429 | 2 | 16 | 16 | 16 | 0 | 0 | 1.00 [0.81, 1.00] | 1.00 | 1.00 | 1.00 [1.00, 1.00] |
| gpt-5.4-mini | P503 | 2 | 8 | 8 | 7 | 0 | 1 | 0.88 [0.53, 0.98] | 0.88 | 0.88 | 0.88 [-0.71, 2.46] |
| gpt-5.4-mini | A | 3 | 24 | 24 | 11 | 10 | 3 | 0.46 [0.28, 0.65] | 0.46 | 0.46 | 0.46 [0.28, 0.64] |
| gpt-5.4-mini | B | 3 | 24 | 24 | 3 | 18 | 3 | 0.12 [0.04, 0.31] | 0.12 | 0.12 | 0.12 [-0.19, 0.44] |
| gpt-5.4-mini | C | 2 | 16 | 16 | 4 | 12 | 0 | 0.25 [0.10, 0.49] | 0.25 | 0.25 | 0.25 [0.25, 0.25] |

gpt-5.4-mini: gate 23/24 (P429 [16, 16], P503 [7, 8]) gated=True counting=True (ok) hits=False clearly_misses=True disagree_flag=False

| claude-haiku-4-5 | P429 | 2 | 16 | 16 | 16 | 0 | 0 | 1.00 [0.81, 1.00] | 1.00 | 1.00 | 1.00 [1.00, 1.00] |
| claude-haiku-4-5 | P503 | 2 | 8 | 8 | 6 | 0 | 2 | 0.75 [0.41, 0.93] | 0.75 | 0.75 | 0.75 [0.75, 0.75] |
| claude-haiku-4-5 | A | 3 | 24 | 24 | 2 | 22 | 0 | 0.08 [0.02, 0.26] | 0.08 | 0.08 | 0.08 [-0.28, 0.44] |
| claude-haiku-4-5 | B | 3 | 24 | 24 | 1 | 23 | 0 | 0.04 [0.01, 0.20] | 0.00 | 0.00 | 0.04 [-0.14, 0.22] |
| claude-haiku-4-5 | C | 2 | 16 | 16 | 0 | 16 | 0 | 0.00 [0.00, 0.19] | 0.00 | 0.00 | 0.00 [0.00, 0.00] |

claude-haiku-4-5: gate 22/24 (P429 [16, 16], P503 [6, 8]) gated=True counting=True (ok) hits=False clearly_misses=True disagree_flag=False


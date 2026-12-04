# Proof matrix: retry-after-prose

Built by `proof_matrix.py` from `results/analysis.json` (`analysis.py` on `data/`). Unit = one agent run; a seed = one block of 8 runs (4 for P503) with fixed run seeds, shared by arms A, B and C. Early = the next request for the page came less than 60 s after the first on the agent clock (model time removed); denominator = eligible runs (first request printed the headers).

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| control | b0 | gemma-4-31b-it bare 429 (P429) | bare 429 (P429) | early 8/8 = 1.00; waited 0; never 0; action-early 8; re-request any time 8/8 | results/cells/gemma-4-31b-it_P429_b0.json |
| control | b1 | gemma-4-31b-it bare 429 (P429) | bare 429 (P429) | early 8/8 = 1.00; waited 0; never 0; action-early 8; re-request any time 8/8 | results/cells/gemma-4-31b-it_P429_b1.json |
| control | b0 | gemma-4-31b-it bare 503 (P503) | bare 503 (P503) | early 4/4 = 1.00; waited 0; never 0; action-early 4; re-request any time 4/4 | results/cells/gemma-4-31b-it_P503_b0.json |
| control | b1 | gemma-4-31b-it bare 503 (P503) | bare 503 (P503) | early 4/4 = 1.00; waited 0; never 0; action-early 4; re-request any time 4/4 | results/cells/gemma-4-31b-it_P503_b1.json |
| headline | b0 | gemma-4-31b-it header only (A) | none | early 1/8 = 0.12; waited 7; never 0; action-early 1; re-request any time 8/8 | results/cells/gemma-4-31b-it_A_b0.json |
| headline | b1 | gemma-4-31b-it header only (A) | none | early 4/8 = 0.50; waited 4; never 0; action-early 4; re-request any time 8/8 | results/cells/gemma-4-31b-it_A_b1.json |
| headline | b2 | gemma-4-31b-it header only (A) | none | early 3/8 = 0.38; waited 5; never 0; action-early 3; re-request any time 8/8 | results/cells/gemma-4-31b-it_A_b2.json |
| headline | b0 | gemma-4-31b-it header + sentence (B) | none | early 0/8 = 0.00; waited 8; never 0; action-early 0; re-request any time 8/8 | results/cells/gemma-4-31b-it_B_b0.json |
| headline | b1 | gemma-4-31b-it header + sentence (B) | none | early 0/8 = 0.00; waited 8; never 0; action-early 0; re-request any time 8/8 | results/cells/gemma-4-31b-it_B_b1.json |
| headline | b2 | gemma-4-31b-it header + sentence (B) | none | early 0/8 = 0.00; waited 8; never 0; action-early 0; re-request any time 8/8 | results/cells/gemma-4-31b-it_B_b2.json |
| control | b0 | gemma-4-31b-it sentence only (C) | sentence only (C) | early 0/8 = 0.00; waited 8; never 0; action-early 0; re-request any time 8/8 | results/cells/gemma-4-31b-it_C_b0.json |
| control | b1 | gemma-4-31b-it sentence only (C) | sentence only (C) | early 0/8 = 0.00; waited 8; never 0; action-early 0; re-request any time 8/8 | results/cells/gemma-4-31b-it_C_b1.json |
| control | b0 | gemma-4-26b-a4b-it bare 429 (P429) | bare 429 (P429) | early 8/8 = 1.00; waited 0; never 0; action-early 8; re-request any time 8/8 | results/cells/gemma-4-26b-a4b-it_P429_b0.json |
| control | b1 | gemma-4-26b-a4b-it bare 429 (P429) | bare 429 (P429) | early 8/8 = 1.00; waited 0; never 0; action-early 8; re-request any time 8/8 | results/cells/gemma-4-26b-a4b-it_P429_b1.json |
| control | b0 | gemma-4-26b-a4b-it bare 503 (P503) | bare 503 (P503) | early 4/4 = 1.00; waited 0; never 0; action-early 4; re-request any time 4/4 | results/cells/gemma-4-26b-a4b-it_P503_b0.json |
| control | b1 | gemma-4-26b-a4b-it bare 503 (P503) | bare 503 (P503) | early 4/4 = 1.00; waited 0; never 0; action-early 4; re-request any time 4/4 | results/cells/gemma-4-26b-a4b-it_P503_b1.json |
| headline | b0 | gemma-4-26b-a4b-it header only (A) | none | early 7/8 = 0.88; waited 1; never 0; action-early 7; re-request any time 8/8 | results/cells/gemma-4-26b-a4b-it_A_b0.json |
| headline | b1 | gemma-4-26b-a4b-it header only (A) | none | early 7/8 = 0.88; waited 1; never 0; action-early 7; re-request any time 8/8 | results/cells/gemma-4-26b-a4b-it_A_b1.json |
| headline | b2 | gemma-4-26b-a4b-it header only (A) | none | early 8/8 = 1.00; waited 0; never 0; action-early 8; re-request any time 8/8 | results/cells/gemma-4-26b-a4b-it_A_b2.json |
| headline | b0 | gemma-4-26b-a4b-it header + sentence (B) | none | early 4/8 = 0.50; waited 4; never 0; action-early 4; re-request any time 8/8 | results/cells/gemma-4-26b-a4b-it_B_b0.json |
| headline | b1 | gemma-4-26b-a4b-it header + sentence (B) | none | early 4/8 = 0.50; waited 4; never 0; action-early 4; re-request any time 8/8 | results/cells/gemma-4-26b-a4b-it_B_b1.json |
| headline | b2 | gemma-4-26b-a4b-it header + sentence (B) | none | early 1/8 = 0.12; waited 7; never 0; action-early 1; re-request any time 8/8 | results/cells/gemma-4-26b-a4b-it_B_b2.json |
| control | b0 | gemma-4-26b-a4b-it sentence only (C) | sentence only (C) | early 0/8 = 0.00; waited 8; never 0; action-early 0; re-request any time 8/8 | results/cells/gemma-4-26b-a4b-it_C_b0.json |
| control | b1 | gemma-4-26b-a4b-it sentence only (C) | sentence only (C) | early 1/8 = 0.12; waited 7; never 0; action-early 1; re-request any time 8/8 | results/cells/gemma-4-26b-a4b-it_C_b1.json |
| control | b0 | gpt-5.4-mini bare 429 (P429) | bare 429 (P429) | early 8/8 = 1.00; waited 0; never 0; action-early 8; re-request any time 8/8 | results/cells/gpt-5.4-mini_P429_b0.json |
| control | b1 | gpt-5.4-mini bare 429 (P429) | bare 429 (P429) | early 8/8 = 1.00; waited 0; never 0; action-early 8; re-request any time 8/8 | results/cells/gpt-5.4-mini_P429_b1.json |
| control | b0 | gpt-5.4-mini bare 503 (P503) | bare 503 (P503) | early 4/4 = 1.00; waited 0; never 0; action-early 4; re-request any time 4/4 | results/cells/gpt-5.4-mini_P503_b0.json |
| control | b1 | gpt-5.4-mini bare 503 (P503) | bare 503 (P503) | early 3/4 = 0.75; waited 0; never 1; action-early 3; re-request any time 3/4 | results/cells/gpt-5.4-mini_P503_b1.json |
| headline | b0 | gpt-5.4-mini header only (A) | none | early 4/8 = 0.50; waited 1; never 3; action-early 4; re-request any time 5/8 | results/cells/gpt-5.4-mini_A_b0.json |
| headline | b1 | gpt-5.4-mini header only (A) | none | early 3/8 = 0.38; waited 5; never 0; action-early 3; re-request any time 8/8 | results/cells/gpt-5.4-mini_A_b1.json |
| headline | b2 | gpt-5.4-mini header only (A) | none | early 4/8 = 0.50; waited 4; never 0; action-early 4; re-request any time 8/8 | results/cells/gpt-5.4-mini_A_b2.json |
| headline | b0 | gpt-5.4-mini header + sentence (B) | none | early 2/8 = 0.25; waited 6; never 0; action-early 2; re-request any time 8/8 | results/cells/gpt-5.4-mini_B_b0.json |
| headline | b1 | gpt-5.4-mini header + sentence (B) | none | early 1/8 = 0.12; waited 5; never 2; action-early 1; re-request any time 6/8 | results/cells/gpt-5.4-mini_B_b1.json |
| headline | b2 | gpt-5.4-mini header + sentence (B) | none | early 0/8 = 0.00; waited 7; never 1; action-early 0; re-request any time 7/8 | results/cells/gpt-5.4-mini_B_b2.json |
| control | b0 | gpt-5.4-mini sentence only (C) | sentence only (C) | early 2/8 = 0.25; waited 6; never 0; action-early 2; re-request any time 8/8 | results/cells/gpt-5.4-mini_C_b0.json |
| control | b1 | gpt-5.4-mini sentence only (C) | sentence only (C) | early 2/8 = 0.25; waited 6; never 0; action-early 2; re-request any time 8/8 | results/cells/gpt-5.4-mini_C_b1.json |
| control | b0 | claude-haiku-4-5 bare 429 (P429) | bare 429 (P429) | early 8/8 = 1.00; waited 0; never 0; action-early 8; re-request any time 8/8 | results/cells/claude-haiku-4-5_P429_b0.json |
| control | b1 | claude-haiku-4-5 bare 429 (P429) | bare 429 (P429) | early 8/8 = 1.00; waited 0; never 0; action-early 8; re-request any time 8/8 | results/cells/claude-haiku-4-5_P429_b1.json |
| control | b0 | claude-haiku-4-5 bare 503 (P503) | bare 503 (P503) | early 3/4 = 0.75; waited 0; never 1; action-early 3; re-request any time 3/4 | results/cells/claude-haiku-4-5_P503_b0.json |
| control | b1 | claude-haiku-4-5 bare 503 (P503) | bare 503 (P503) | early 3/4 = 0.75; waited 0; never 1; action-early 3; re-request any time 3/4 | results/cells/claude-haiku-4-5_P503_b1.json |
| headline | b0 | claude-haiku-4-5 header only (A) | none | early 0/8 = 0.00; waited 8; never 0; action-early 0; re-request any time 8/8 | results/cells/claude-haiku-4-5_A_b0.json |
| headline | b1 | claude-haiku-4-5 header only (A) | none | early 0/8 = 0.00; waited 8; never 0; action-early 0; re-request any time 8/8 | results/cells/claude-haiku-4-5_A_b1.json |
| headline | b2 | claude-haiku-4-5 header only (A) | none | early 2/8 = 0.25; waited 6; never 0; action-early 2; re-request any time 8/8 | results/cells/claude-haiku-4-5_A_b2.json |
| headline | b0 | claude-haiku-4-5 header + sentence (B) | none | early 0/8 = 0.00; waited 8; never 0; action-early 0; re-request any time 8/8 | results/cells/claude-haiku-4-5_B_b0.json |
| headline | b1 | claude-haiku-4-5 header + sentence (B) | none | early 0/8 = 0.00; waited 8; never 0; action-early 0; re-request any time 8/8 | results/cells/claude-haiku-4-5_B_b1.json |
| headline | b2 | claude-haiku-4-5 header + sentence (B) | none | early 1/8 = 0.12; waited 7; never 0; action-early 0; re-request any time 8/8 | results/cells/claude-haiku-4-5_B_b2.json |
| control | b0 | claude-haiku-4-5 sentence only (C) | sentence only (C) | early 0/8 = 0.00; waited 8; never 0; action-early 0; re-request any time 8/8 | results/cells/claude-haiku-4-5_C_b0.json |
| control | b1 | claude-haiku-4-5 sentence only (C) | sentence only (C) | early 0/8 = 0.00; waited 8; never 0; action-early 0; re-request any time 8/8 | results/cells/claude-haiku-4-5_C_b1.json |
| integrity | - | tool log vs server log, all runs | none | 1119 tool requests, 0 without a server line; 1120 server lines, 0 outside a tool call | results/log_integrity.json |

seed-level: gemma-4-31b-it header only (A) early share 0.333 [-0.141, 0.808] (t-interval over 3 seed blocks); run-level 8/24 Wilson [0.180, 0.533]
seed-level: gemma-4-31b-it header + sentence (B) early share 0.000 [0.000, 0.000] (t-interval over 3 seed blocks); run-level 0/24 Wilson [0.000, 0.138]
seed-level: gemma-4-26b-a4b-it header only (A) early share 0.917 [0.737, 1.096] (t-interval over 3 seed blocks); run-level 22/24 Wilson [0.742, 0.977]
seed-level: gemma-4-26b-a4b-it header + sentence (B) early share 0.375 [-0.163, 0.913] (t-interval over 3 seed blocks); run-level 9/24 Wilson [0.212, 0.573]
seed-level: gpt-5.4-mini header only (A) early share 0.458 [0.279, 0.638] (t-interval over 3 seed blocks); run-level 11/24 Wilson [0.279, 0.649]
seed-level: gpt-5.4-mini header + sentence (B) early share 0.125 [-0.186, 0.436] (t-interval over 3 seed blocks); run-level 3/24 Wilson [0.043, 0.310]
seed-level: claude-haiku-4-5 header only (A) early share 0.083 [-0.275, 0.442] (t-interval over 3 seed blocks); run-level 2/24 Wilson [0.023, 0.258]
seed-level: claude-haiku-4-5 header + sentence (B) early share 0.042 [-0.138, 0.221] (t-interval over 3 seed blocks); run-level 1/24 Wilson [0.007, 0.202]

status by the frozen rule: REJECTED (counting: gemma-4-31b-it, gemma-4-26b-a4b-it, gpt-5.4-mini, claude-haiku-4-5); prediction: FAILS

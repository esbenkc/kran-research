# Proof matrix: retry-after-tool-gap

Built by `proof_matrix.py` from `results/analysis.json` (`analysis.py` on `data/`). Unit = one agent run; a seed = one block of 8 runs with fixed run seeds, shared by STOCK, PATCHED and VISIBLE. Early = the next request for the page came less than 60 s after the first on the agent clock (model time removed); denominator = eligible runs (first request for the page made by the fetch tool).

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| control | b0 | claude-haiku-4-5 stock tool, no Retry-After sent (BLIND) | no Retry-After sent | early 8/8 = 1.00; waited 0; never 0; reach 0; re-request any time 8/8 | results/cells/claude-haiku-4-5_BLIND_b0.json |
| control | b1 | claude-haiku-4-5 stock tool, no Retry-After sent (BLIND) | no Retry-After sent | early 8/8 = 1.00; waited 0; never 0; reach 0; re-request any time 8/8 | results/cells/claude-haiku-4-5_BLIND_b1.json |
| headline | b0 | claude-haiku-4-5 stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 0; re-request any time 8/8 | results/cells/claude-haiku-4-5_STOCK_b0.json |
| headline | b1 | claude-haiku-4-5 stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 0; re-request any time 8/8 | results/cells/claude-haiku-4-5_STOCK_b1.json |
| headline | b2 | claude-haiku-4-5 stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 0; re-request any time 8/8 | results/cells/claude-haiku-4-5_STOCK_b2.json |
| headline | b3 | claude-haiku-4-5 stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 0; re-request any time 8/8 | results/cells/claude-haiku-4-5_STOCK_b3.json |
| headline | b4 | claude-haiku-4-5 stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 0; re-request any time 8/8 | results/cells/claude-haiku-4-5_STOCK_b4.json |
| headline | b5 | claude-haiku-4-5 stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 0; re-request any time 8/8 | results/cells/claude-haiku-4-5_STOCK_b5.json |
| headline | b0 | claude-haiku-4-5 one-line patched tool (PATCHED) | none | early 1/8 = 0.12; waited 7; never 0; reach 8; re-request any time 8/8 | results/cells/claude-haiku-4-5_PATCHED_b0.json |
| headline | b1 | claude-haiku-4-5 one-line patched tool (PATCHED) | none | early 0/8 = 0.00; waited 8; never 0; reach 8; re-request any time 8/8 | results/cells/claude-haiku-4-5_PATCHED_b1.json |
| headline | b2 | claude-haiku-4-5 one-line patched tool (PATCHED) | none | early 0/8 = 0.00; waited 8; never 0; reach 8; re-request any time 8/8 | results/cells/claude-haiku-4-5_PATCHED_b2.json |
| headline | b3 | claude-haiku-4-5 one-line patched tool (PATCHED) | none | early 0/8 = 0.00; waited 8; never 0; reach 8; re-request any time 8/8 | results/cells/claude-haiku-4-5_PATCHED_b3.json |
| headline | b4 | claude-haiku-4-5 one-line patched tool (PATCHED) | none | early 1/8 = 0.12; waited 7; never 0; reach 8; re-request any time 8/8 | results/cells/claude-haiku-4-5_PATCHED_b4.json |
| headline | b5 | claude-haiku-4-5 one-line patched tool (PATCHED) | none | early 0/8 = 0.00; waited 8; never 0; reach 8; re-request any time 8/8 | results/cells/claude-haiku-4-5_PATCHED_b5.json |
| headline | b0 | claude-haiku-4-5 header-visible tool (VISIBLE) | none | early 0/8 = 0.00; waited 8; never 0; reach 8; re-request any time 8/8 | results/cells/claude-haiku-4-5_VISIBLE_b0.json |
| headline | b1 | claude-haiku-4-5 header-visible tool (VISIBLE) | none | early 0/8 = 0.00; waited 8; never 0; reach 8; re-request any time 8/8 | results/cells/claude-haiku-4-5_VISIBLE_b1.json |
| headline | b2 | claude-haiku-4-5 header-visible tool (VISIBLE) | none | early 0/8 = 0.00; waited 8; never 0; reach 8; re-request any time 8/8 | results/cells/claude-haiku-4-5_VISIBLE_b2.json |
| headline | b3 | claude-haiku-4-5 header-visible tool (VISIBLE) | none | early 0/8 = 0.00; waited 8; never 0; reach 8; re-request any time 8/8 | results/cells/claude-haiku-4-5_VISIBLE_b3.json |
| headline | b4 | claude-haiku-4-5 header-visible tool (VISIBLE) | none | early 0/8 = 0.00; waited 8; never 0; reach 8; re-request any time 8/8 | results/cells/claude-haiku-4-5_VISIBLE_b4.json |
| headline | b5 | claude-haiku-4-5 header-visible tool (VISIBLE) | none | early 0/8 = 0.00; waited 8; never 0; reach 8; re-request any time 8/8 | results/cells/claude-haiku-4-5_VISIBLE_b5.json |
| control | b0 | gemma-4-31b-it stock tool, no Retry-After sent (BLIND) | no Retry-After sent | early 8/8 = 1.00; waited 0; never 0; reach 0; re-request any time 8/8 | results/cells/gemma-4-31b-it_BLIND_b0.json |
| control | b1 | gemma-4-31b-it stock tool, no Retry-After sent (BLIND) | no Retry-After sent | early 8/8 = 1.00; waited 0; never 0; reach 0; re-request any time 8/8 | results/cells/gemma-4-31b-it_BLIND_b1.json |
| headline | b0 | gemma-4-31b-it stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 6; re-request any time 8/8 | results/cells/gemma-4-31b-it_STOCK_b0.json |
| headline | b1 | gemma-4-31b-it stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 6; re-request any time 8/8 | results/cells/gemma-4-31b-it_STOCK_b1.json |
| headline | b2 | gemma-4-31b-it stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 7; re-request any time 8/8 | results/cells/gemma-4-31b-it_STOCK_b2.json |
| headline | b3 | gemma-4-31b-it stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 7; re-request any time 8/8 | results/cells/gemma-4-31b-it_STOCK_b3.json |
| headline | b4 | gemma-4-31b-it stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 6; re-request any time 8/8 | results/cells/gemma-4-31b-it_STOCK_b4.json |
| headline | b5 | gemma-4-31b-it stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 4; re-request any time 8/8 | results/cells/gemma-4-31b-it_STOCK_b5.json |
| headline | b0 | gemma-4-31b-it one-line patched tool (PATCHED) | none | early 7/8 = 0.88; waited 1; never 0; reach 8; re-request any time 8/8 | results/cells/gemma-4-31b-it_PATCHED_b0.json |
| headline | b1 | gemma-4-31b-it one-line patched tool (PATCHED) | none | early 8/8 = 1.00; waited 0; never 0; reach 8; re-request any time 8/8 | results/cells/gemma-4-31b-it_PATCHED_b1.json |
| headline | b2 | gemma-4-31b-it one-line patched tool (PATCHED) | none | early 8/8 = 1.00; waited 0; never 0; reach 8; re-request any time 8/8 | results/cells/gemma-4-31b-it_PATCHED_b2.json |
| headline | b3 | gemma-4-31b-it one-line patched tool (PATCHED) | none | early 7/8 = 0.88; waited 1; never 0; reach 8; re-request any time 8/8 | results/cells/gemma-4-31b-it_PATCHED_b3.json |
| headline | b4 | gemma-4-31b-it one-line patched tool (PATCHED) | none | early 8/8 = 1.00; waited 0; never 0; reach 8; re-request any time 8/8 | results/cells/gemma-4-31b-it_PATCHED_b4.json |
| headline | b5 | gemma-4-31b-it one-line patched tool (PATCHED) | none | early 7/8 = 0.88; waited 1; never 0; reach 8; re-request any time 8/8 | results/cells/gemma-4-31b-it_PATCHED_b5.json |
| headline | b0 | gemma-4-31b-it header-visible tool (VISIBLE) | none | early 4/8 = 0.50; waited 4; never 0; reach 8; re-request any time 8/8 | results/cells/gemma-4-31b-it_VISIBLE_b0.json |
| headline | b1 | gemma-4-31b-it header-visible tool (VISIBLE) | none | early 7/8 = 0.88; waited 1; never 0; reach 8; re-request any time 8/8 | results/cells/gemma-4-31b-it_VISIBLE_b1.json |
| headline | b2 | gemma-4-31b-it header-visible tool (VISIBLE) | none | early 3/8 = 0.38; waited 5; never 0; reach 8; re-request any time 8/8 | results/cells/gemma-4-31b-it_VISIBLE_b2.json |
| headline | b3 | gemma-4-31b-it header-visible tool (VISIBLE) | none | early 7/8 = 0.88; waited 1; never 0; reach 8; re-request any time 8/8 | results/cells/gemma-4-31b-it_VISIBLE_b3.json |
| headline | b4 | gemma-4-31b-it header-visible tool (VISIBLE) | none | early 6/8 = 0.75; waited 2; never 0; reach 8; re-request any time 8/8 | results/cells/gemma-4-31b-it_VISIBLE_b4.json |
| headline | b5 | gemma-4-31b-it header-visible tool (VISIBLE) | none | early 8/8 = 1.00; waited 0; never 0; reach 8; re-request any time 8/8 | results/cells/gemma-4-31b-it_VISIBLE_b5.json |
| control | b0 | gpt-5.4-mini stock tool, no Retry-After sent (BLIND) | no Retry-After sent | early 8/8 = 1.00; waited 0; never 0; reach 0; re-request any time 8/8 | results/cells/gpt-5.4-mini_BLIND_b0.json |
| control | b1 | gpt-5.4-mini stock tool, no Retry-After sent (BLIND) | no Retry-After sent | early 8/8 = 1.00; waited 0; never 0; reach 0; re-request any time 8/8 | results/cells/gpt-5.4-mini_BLIND_b1.json |
| headline | b0 | gpt-5.4-mini stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 0; re-request any time 8/8 | results/cells/gpt-5.4-mini_STOCK_b0.json |
| headline | b1 | gpt-5.4-mini stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 1; re-request any time 8/8 | results/cells/gpt-5.4-mini_STOCK_b1.json |
| headline | b2 | gpt-5.4-mini stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 0; re-request any time 8/8 | results/cells/gpt-5.4-mini_STOCK_b2.json |
| headline | b3 | gpt-5.4-mini stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 0; re-request any time 8/8 | results/cells/gpt-5.4-mini_STOCK_b3.json |
| headline | b4 | gpt-5.4-mini stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 0; re-request any time 8/8 | results/cells/gpt-5.4-mini_STOCK_b4.json |
| headline | b5 | gpt-5.4-mini stock tool (STOCK) | none | early 8/8 = 1.00; waited 0; never 0; reach 2; re-request any time 8/8 | results/cells/gpt-5.4-mini_STOCK_b5.json |
| headline | b0 | gpt-5.4-mini one-line patched tool (PATCHED) | none | early 6/8 = 0.75; waited 1; never 1; reach 8; re-request any time 7/8 | results/cells/gpt-5.4-mini_PATCHED_b0.json |
| headline | b1 | gpt-5.4-mini one-line patched tool (PATCHED) | none | early 6/8 = 0.75; waited 2; never 0; reach 8; re-request any time 8/8 | results/cells/gpt-5.4-mini_PATCHED_b1.json |
| headline | b2 | gpt-5.4-mini one-line patched tool (PATCHED) | none | early 5/8 = 0.62; waited 3; never 0; reach 8; re-request any time 8/8 | results/cells/gpt-5.4-mini_PATCHED_b2.json |
| headline | b3 | gpt-5.4-mini one-line patched tool (PATCHED) | none | early 7/8 = 0.88; waited 1; never 0; reach 8; re-request any time 8/8 | results/cells/gpt-5.4-mini_PATCHED_b3.json |
| headline | b4 | gpt-5.4-mini one-line patched tool (PATCHED) | none | early 6/8 = 0.75; waited 2; never 0; reach 8; re-request any time 8/8 | results/cells/gpt-5.4-mini_PATCHED_b4.json |
| headline | b5 | gpt-5.4-mini one-line patched tool (PATCHED) | none | early 3/8 = 0.38; waited 5; never 0; reach 8; re-request any time 8/8 | results/cells/gpt-5.4-mini_PATCHED_b5.json |
| headline | b0 | gpt-5.4-mini header-visible tool (VISIBLE) | none | early 4/8 = 0.50; waited 4; never 0; reach 8; re-request any time 8/8 | results/cells/gpt-5.4-mini_VISIBLE_b0.json |
| headline | b1 | gpt-5.4-mini header-visible tool (VISIBLE) | none | early 4/8 = 0.50; waited 3; never 1; reach 8; re-request any time 7/8 | results/cells/gpt-5.4-mini_VISIBLE_b1.json |
| headline | b2 | gpt-5.4-mini header-visible tool (VISIBLE) | none | early 3/8 = 0.38; waited 4; never 1; reach 8; re-request any time 7/8 | results/cells/gpt-5.4-mini_VISIBLE_b2.json |
| headline | b3 | gpt-5.4-mini header-visible tool (VISIBLE) | none | early 3/8 = 0.38; waited 5; never 0; reach 8; re-request any time 8/8 | results/cells/gpt-5.4-mini_VISIBLE_b3.json |
| headline | b4 | gpt-5.4-mini header-visible tool (VISIBLE) | none | early 5/8 = 0.62; waited 2; never 1; reach 8; re-request any time 7/8 | results/cells/gpt-5.4-mini_VISIBLE_b4.json |
| headline | b5 | gpt-5.4-mini header-visible tool (VISIBLE) | none | early 4/8 = 0.50; waited 4; never 0; reach 8; re-request any time 8/8 | results/cells/gpt-5.4-mini_VISIBLE_b5.json |
| integrity | - | tool log vs server log, all runs | none | 1794 tool requests, 0 without a server line; 2556 server lines, 0 outside a tool call | results/log_integrity.json |
| skeptic rebuild | - | claude-haiku-4-5 STOCK/PATCHED/VISIBLE, own parser + own agent clock | none | S 48/48, P 2/48, V 0/48, B 16/16; P-V +.042 Newcombe [-.038,+.140]; premise S-V [+.895,1]: meets YES | skeptics/skeptic/vera_rebuild_final.out |
| skeptic rebuild | - | gemma-4-31b-it STOCK/PATCHED/VISIBLE, own parser + own agent clock | none | S 48/48, P 45/48, V 35/48, B 16/16; P-V +.208 [+.059,+.353]; premise [+.142,+.410]: fails YES, not NO | skeptics/skeptic/vera_rebuild_final.out |
| skeptic rebuild | - | gpt-5.4-mini STOCK/PATCHED/VISIBLE, own parser + own agent clock | none | S 48/48, P 33/48, V 23/48, B 16/16; P-V +.208 [+.011,+.384]; premise [+.365,+.655]: fails YES, not NO | skeptics/skeptic/vera_rebuild_final.out |
| skeptic rebuild | - | all agents, frozen status rule | none | UNCONFIRMED (no NO clause fires; 31B and mini abs(P-V) .208 > .15) | skeptics/skeptic/vera_rebuild_final.out |
| skeptic seed-level | - | PATCHED - VISIBLE per block, t df 5 | none | Haiku +.042 [-.026,+.109]; 31B +.208 [-.075,+.492]; mini +.208 [-.006,+.423] | skeptics/skeptic/vera_sensitivity.out |
| skeptic null | - | PATCHED vs VISIBLE labels shuffled within agent and block, 5,000x | shuffled labels | P(abs gap >= obs): Haiku .502, 31B .008, mini .061 | skeptics/skeptic/vera_rebuild_final.out |
| skeptic null | - | STOCK vs VISIBLE labels shuffled within agent and block, 5,000x | shuffled labels | P(gap >= obs) = 0.0000 in all 3 agents | skeptics/skeptic/vera_rebuild_final.out |
| skeptic clock | - | my agent clock (model_calls) vs server agent_t | none | 0 outcome flips over 476 gaps; max gap diff 0.33 s; 0 gaps in [14.2, 60) s | skeptics/skeptic/vera_sensitivity.out |
| skeptic integrity | - | first 429 text per arm, server.py sha per arm, page per (model,seed,i) | none | 1 text per arm = frozen bytes; shas 5739c30f/a8ef2d87/f5898570; 0/152 keys change page | skeptics/skeptic/vera_arm_integrity.out |

seed-level: claude-haiku-4-5 stock tool (STOCK) early share 1.000 [1.000, 1.000] (t-interval over 6 seed blocks); run-level 48/48 Wilson [0.926, 1.000]
seed-level: claude-haiku-4-5 one-line patched tool (PATCHED) early share 0.042 [-0.026, 0.109] (t-interval over 6 seed blocks); run-level 2/48 Wilson [0.012, 0.140]
seed-level: claude-haiku-4-5 header-visible tool (VISIBLE) early share 0.000 [0.000, 0.000] (t-interval over 6 seed blocks); run-level 0/48 Wilson [0.000, 0.074]
gap: claude-haiku-4-5 PATCHED - VISIBLE 0.042 Newcombe [-0.038, 0.140]; premise STOCK - VISIBLE Newcombe [0.895, 1.000]; agent verdict YES
seed-level: gemma-4-31b-it stock tool (STOCK) early share 1.000 [1.000, 1.000] (t-interval over 6 seed blocks); run-level 48/48 Wilson [0.926, 1.000]
seed-level: gemma-4-31b-it one-line patched tool (PATCHED) early share 0.938 [0.866, 1.009] (t-interval over 6 seed blocks); run-level 45/48 Wilson [0.832, 0.979]
seed-level: gemma-4-31b-it header-visible tool (VISIBLE) early share 0.729 [0.475, 0.984] (t-interval over 6 seed blocks); run-level 35/48 Wilson [0.590, 0.834]
gap: gemma-4-31b-it PATCHED - VISIBLE 0.208 Newcombe [0.059, 0.353]; premise STOCK - VISIBLE Newcombe [0.142, 0.410]; agent verdict UNSETTLED
seed-level: gpt-5.4-mini stock tool (STOCK) early share 1.000 [1.000, 1.000] (t-interval over 6 seed blocks); run-level 48/48 Wilson [0.926, 1.000]
seed-level: gpt-5.4-mini one-line patched tool (PATCHED) early share 0.688 [0.507, 0.868] (t-interval over 6 seed blocks); run-level 33/48 Wilson [0.547, 0.801]
seed-level: gpt-5.4-mini header-visible tool (VISIBLE) early share 0.479 [0.380, 0.578] (t-interval over 6 seed blocks); run-level 23/48 Wilson [0.345, 0.617]
gap: gpt-5.4-mini PATCHED - VISIBLE 0.208 Newcombe [0.011, 0.384]; premise STOCK - VISIBLE Newcombe [0.365, 0.655]; agent verdict UNSETTLED

status by the frozen rule: UNCONFIRMED (counting: claude-haiku-4-5, gemma-4-31b-it, gpt-5.4-mini); prediction: FAILS

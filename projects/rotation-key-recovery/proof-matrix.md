# Proof matrix — rotation-key-recovery

Status by the frozen rule: **UNCONFIRMED**; prediction outcome: **unsettled**.


Every cell is rebuilt by code/analyze.py from the artifact named in its row.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 1 | d=64 | none | not run | - |
| headline | 2 | d=64 | none | not run | - |
| headline | 3 | d=64 | none | not run | - |
| headline | 1 | d=128 | none | not run | - |
| headline | 2 | d=128 | none | not run | - |
| headline | 3 | d=128 | none | not run | - |
| headline | 1 | d=256 | none | not run | - |
| headline | 2 | d=256 | none | not run | - |
| headline | 3 | d=256 | none | not run | - |
| headline | 1 | d=512 | none | N* = 72,188 tokens vs 200d = 102,400; g(top) = 0.936; Delta = 4.743 nats | data/attacks/keyed_d512_s1/main/attack_main.json |
| positive control | 1 | d=512 | true key + 0.5 rad noise | g(top) = 0.964 (pass) | data/attacks/keyed_d512_s1/posctl/attack_posctl.json |
| counting law | 1 | d=512 | none | N_count = 137,891; N*/N_count = 0.52 | data/forecasts_d512.json |
| zero-token | 1 | d=512 | none | OV-polar g = 0.005 | data/zero_token/keyed_d512_s1.json |
| headline | 2 | d=512 | none | N* = 74,876 tokens vs 200d = 102,400; g(top) = 0.937; Delta = 4.721 nats | data/attacks/keyed_d512_s2/main/attack_main.json |
| positive control | 2 | d=512 | true key + 0.5 rad noise | g(top) = 0.957 (pass) | data/attacks/keyed_d512_s2/posctl/attack_posctl.json |
| counting law | 2 | d=512 | none | N_count = 138,543; N*/N_count = 0.54 | data/forecasts_d512.json |
| zero-token | 2 | d=512 | none | OV-polar g = -0.006 | data/zero_token/keyed_d512_s2.json |
| headline | 3 | d=512 | none | N* = 69,672 tokens vs 200d = 102,400; g(top) = 0.932; Delta = 4.592 nats | data/attacks/keyed_d512_s3/main/attack_main.json |
| positive control | 3 | d=512 | true key + 0.5 rad noise | g(top) = 0.964 (pass) | data/attacks/keyed_d512_s3/posctl/attack_posctl.json |
| counting law | 3 | d=512 | none | N_count = 142,441; N*/N_count = 0.49 | data/forecasts_d512.json |
| zero-token | 3 | d=512 | none | OV-polar g = -0.004 | data/zero_token/keyed_d512_s3.json |
| control-N* | 10 | d=64 | unkeyed + Haar Q | not run | - |
| control-N* | 11 | d=64 | unkeyed + Haar Q | not run | - |
| control-N* | 10 | d=128 | unkeyed + Haar Q | not run | - |
| control-N* | 11 | d=128 | unkeyed + Haar Q | not run | - |
| control-N* | 10 | d=256 | unkeyed + Haar Q | not run | - |
| control-N* | 11 | d=256 | unkeyed + Haar Q | not run | - |
| control-N* | 10 | d=512 | unkeyed + Haar Q | not run | - |
| control-N* | 11 | d=512 | unkeyed + Haar Q | not run | - |
| convergence | 1 | d=512 | S vs 2S | change of g from S to 2S: N=102400: 0.030, N=1048576: 0.031 -> converged | data/attacks/keyed_d512_s1/conv/attack_conv.json |
| midterm | 1 | d=128 | unkeyed s10 loss | keyed L = 3.432 vs unkeyed 3.404 (+0.8%); g(1e6) = 0.978 -> PASS | data/attacks/keyed_d128_s1/midterm/attack_midterm.json |

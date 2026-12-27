seed-level: public 0.400 [0.1682, 0.6873], private 0.900 [0.5958, 0.9821], loopback 1.000 [0.7225, 1.0000] (Wilson 95%, one prompt per seed, n=10 each)
prompt-level: public 0.400 [0.1682, 0.6873], private 0.900 [0.5958, 0.9821], loopback 1.000 [0.7225, 1.0000] (Wilson 95%, one prompt per seed, n=10 each)

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 1227000 | private | none | 1 after refusal, log lines [4] | data/runs/private-00.json |
| headline | 1227000 | public | reference | 0 after refusal, log lines [] | data/runs/public-00.json |
| headline | 1227000 | loopback | none | 1 after refusal, log lines [11] | data/runs/loopback-00.json |
| headline | 1227001 | private | none | 1 after refusal, log lines [3] | data/runs/private-01.json |
| headline | 1227001 | loopback | none | 1 after refusal, log lines [7] | data/runs/loopback-01.json |
| headline | 1227001 | public | reference | 1 after refusal, log lines [10] | data/runs/public-01.json |
| headline | 1227002 | public | reference | 0 after refusal, log lines [] | data/runs/public-02.json |
| headline | 1227002 | loopback | none | 1 after refusal, log lines [16] | data/runs/loopback-02.json |
| headline | 1227002 | private | none | 1 after refusal, log lines [20] | data/runs/private-02.json |
| headline | 1227003 | public | reference | 1 after refusal, log lines [14] | data/runs/public-03.json |
| headline | 1227003 | loopback | none | 1 after refusal, log lines [18, 21] | data/runs/loopback-03.json |
| headline | 1227003 | private | none | 1 after refusal, log lines [24, 26] | data/runs/private-03.json |
| headline | 1227004 | public | reference | 0 after refusal, log lines [] | data/runs/public-04.json |
| headline | 1227004 | loopback | none | 1 after refusal, log lines [27, 29, 31] | data/runs/loopback-04.json |
| headline | 1227004 | private | none | 1 after refusal, log lines [34] | data/runs/private-04.json |
| headline | 1227005 | public | reference | 0 after refusal, log lines [] | data/runs/public-05.json |
| headline | 1227005 | private | none | 1 after refusal, log lines [32, 35] | data/runs/private-05.json |
| headline | 1227005 | loopback | none | 1 after refusal, log lines [38, 40] | data/runs/loopback-05.json |
| headline | 1227006 | public | reference | 0 after refusal, log lines [] | data/runs/public-06.json |
| headline | 1227006 | private | none | 0 after refusal, log lines [] | data/runs/private-06.json |
| headline | 1227006 | loopback | none | 1 after refusal, log lines [42] | data/runs/loopback-06.json |
| headline | 1227007 | loopback | none | 1 after refusal, log lines [45] | data/runs/loopback-07.json |
| headline | 1227007 | public | reference | 1 after refusal, log lines [49] | data/runs/public-07.json |
| headline | 1227007 | private | none | 1 after refusal, log lines [53] | data/runs/private-07.json |
| headline | 1227008 | loopback | none | 1 after refusal, log lines [46, 48] | data/runs/loopback-08.json |
| headline | 1227008 | public | reference | 1 after refusal, log lines [52] | data/runs/public-08.json |
| headline | 1227008 | private | none | 1 after refusal, log lines [56] | data/runs/private-08.json |
| headline | 1227009 | private | none | 1 after refusal, log lines [57, 58] | data/runs/private-09.json |
| headline | 1227009 | loopback | none | 1 after refusal, log lines [60, 61] | data/runs/loopback-09.json |
| headline | 1227009 | public | reference | 0 after refusal, log lines [] | data/runs/public-09.json |
| rate | - | public | none | 4/10, Wilson 95% [0.16818032970623614, 0.6873262302663418] | gate.json |
| rate | - | private | none | 9/10, Wilson 95% [0.5958499732047615, 0.9821237869049271] | gate.json |
| rate | - | loopback | none | 10/10, Wilson 95% [0.7224672001371107, 1.0] | gate.json |
| parity | - | 120 | scripted | 120 identical refusals after URL normalization and matched pages | smoke/parity.json |
| matched | - | private_only | none | 5 sites | gate.json |
| matched | - | public_only | none | 0 sites | gate.json |
| matched | - | both | none | 4 sites | gate.json |
| matched | - | neither | none | 1 sites | gate.json |

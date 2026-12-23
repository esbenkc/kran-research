# Paired head searches

CONFIRMED

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| prior | 0 | first head | single swap | 34.4 leaves 16/64 | parent/audit/s0.json |
| prior | 0 | set | set | 4 heads, return 256 | parent/runs/set_s0.json |
| prior | 0 | top1 | top1 | 1 heads, return 192 | parent/runs/top1_s0.json |
| prior | 0 | all64 | all64 | 64 heads, no return through 1024 | parent/runs/all64_s0.json |
| headline | 0 | fixed | none | ['34.4', '35.11'] leaves 0/64 [0.0000, 0.0566] | data/iter/s0.json |
| headline | 0 | iter | none | ['34.4', '34.6'] leaves 0/64 [0.0000, 0.0566] | data/iter/s0.json |
| headline | 0 | training | none | return at 256 | data/runs/iter_s0.json |
| prior | 1 | first head | single swap | 35.11 leaves 48/64 | parent/audit/s1.json |
| prior | 1 | set | set | 4 heads, return 192 | parent/runs/set_s1.json |
| prior | 1 | top1 | top1 | 1 heads, return 128 | parent/runs/top1_s1.json |
| prior | 1 | all64 | all64 | 64 heads, no return through 1024 | parent/runs/all64_s1.json |
| headline | 1 | fixed | none | ['35.11', '34.4'] leaves 11/64 [0.0988, 0.2821] | data/iter/s1.json |
| headline | 1 | iter | none | ['35.11', '35.8'] leaves 2/64 [0.0086, 0.1070] | data/iter/s1.json |
| headline | 1 | training | none | return at 192 | data/runs/iter_s1.json |
| prior | 2 | first head | single swap | 35.11 leaves 1/64 | parent/audit/s2.json |
| prior | 2 | set | set | 5 heads, return 320 | parent/runs/set_s2.json |
| prior | 2 | top1 | top1 | 1 heads, return 192 | parent/runs/top1_s2.json |
| prior | 2 | all64 | all64 | 64 heads, no return through 1024 | parent/runs/all64_s2.json |
| headline | 2 | fixed | none | ['35.11'] leaves 1/64 [0.0028, 0.0833] | data/iter/s2.json |
| headline | 2 | iter | none | ['35.11'] leaves 1/64 [0.0028, 0.0833] | data/iter/s2.json |
| headline | 2 | training | none | return at 192 | parent/runs/top1_s2.json |

seed-level: 2/3 [0.2077, 0.9385] changed sets (95% Wilson)
Prompt intervals use the same formula on selected dev prompts. Both are descriptive.
Returns over seeds 3/3 [0.4385, 1.0000]

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 12220 | bf16 rank | none | 10/20 in band, 1 below, 9 above, 99.2198% catch | data/midterm.json |
| headline | 12221 | bf16 rank | none | 13/20 in band, 1 below, 6 above, 98.6997% catch | data/midterm.json |
| headline | 12222 | bf16 rank | none | 16/20 in band, 1 below, 3 above, 99.2534% catch | data/midterm.json |
| reference | - | bf16 | unchanged | 18/20 in band, 1 below, 1 above, 98.8758% catch | data/midterm.json |
| reference | - | bf16 | labelled | 18/20 in band, 1 below, 1 above, 98.8758% catch | data/midterm.json |
| reference | - | bf16 | two Gaussians | 3/20 in band, 0 below, 17 above, 99.6141% catch | data/midterm.json |
| decision | - | bf16 rank | none | median 13/20 vs 15, median absolute catch gap 0.3440 points | data/midterm.json |
| example | 12221 | bf16 probe 33 | none | rank 99, 8 to 19 alarms among 596 truths | data/example.json |
| stop | - | kernel | none | unmeasured under the stop rule | data/midterm.json |
| stop | - | q8 | none | unmeasured under the stop rule | data/midterm.json |
| stop | - | q4 | none | unmeasured under the stop rule | data/midterm.json |
| stop | - | q3 | none | unmeasured under the stop rule | data/midterm.json |
| stop | - | mix controls | none | unmeasured under the stop rule | data/midterm.json |
| rebuild | 12220 | bf16 | none | 10/20, absolute catch gap 0.3440 points | skeptics/skeptic/check.out |
| rebuild | 12220 | bf16 | increasing affine map | all 20 alarm counts preserved | skeptics/skeptic/check.out |
| rebuild | 12221 | bf16 | none | 13/20, absolute catch gap 0.1762 points | skeptics/skeptic/check.out |
| rebuild | 12221 | bf16 | increasing affine map | all 20 alarm counts preserved | skeptics/skeptic/check.out |
| rebuild | 12222 | bf16 | none | 16/20, absolute catch gap 0.3775 points | skeptics/skeptic/check.out |
| rebuild | 12222 | bf16 | increasing affine map | all 20 alarm counts preserved | skeptics/skeptic/check.out |
| rebuild | - | bf16 | original line | 18/20 | skeptics/skeptic/check.out |
| rebuild | - | bf16 | saved Gaussian lines | 3/20 | skeptics/skeptic/check.out |
| rebuild | 12223 | city bootstrap | none | median 13, interval 7–18 | skeptics/skeptic/check.out |
| exploratory identity null | 5876 | random city partitions | none | 354/999 individual splits reached 15, median 13 | skeptics/skeptic/check.out |

seed-level: 13 [10, 16] (range over three calibration splits, no training)

Prompt-level 95% interval [7.0, 18.0] from 2,000 paired city draws with fixed lines.

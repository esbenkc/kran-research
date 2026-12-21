# Replay the alarm reset

The mixed reset met the alarm target on 2 of 20 probes at 4-bit and 3 of 20 at 3-bit. Both builds needed 15. The 3-bit catch gain of 8.35 points over the labelled reset also exceeded the absolute tolerance.

The run used Python 3.9.6 and NumPy 2.0.2 on CPU. It cost $0 in API calls and loaded no model. Run from this folder. The checked-in raw files suffice. To retrieve the same files from Git instead, first fetch the parent branch swarm/oracle-1219-monitor-drift-law and run `python3 reset.py fetch`.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python3 reset.py forecast
shasum -a 256 data/forecast.json
python3 reset.py midterm
python3 reset.py evaluate
python3 test_reset.py -v
python3 matrix.py
```

The script checks existing JSON files byte for byte. For a fresh replay, copy the three scripts and only data/raw and data/hashes.json into an empty directory. Math libraries can change the last digits of a fit. Compare counts and thresholds in that case. The matrix script prints the primary rows. Reviewers supply separate rows.

## Data map

The source is projects/alarm-line-4bit-8b/data at commit 04ba1199287afc21b71f4e00cba87b282c1f1d1e. Each file in data/raw has the same basename and bytes as the path in data/hashes.json. Row i of each tokR array in scores_BUILD.npz corresponds to row i of split.json. R follows the panel array in results.json. Subtract mu and divide by sd from zmoments.json. Larger values indicate a false claim. The mixed fit sees one sorted column of refit scores at a time. Only the reference anchor and baseline lines use known truths.

The forecast was pushed in f69650377 before the midterm. Its SHA256 appears in data/midterm.json. Only 1 of 20 predictions passed, tied with no change. Strategy review ended the common contraction test there. We continued with the registered direct test. In results.json, alarms and catches each use 596 statements per probe. Percentages average the 20 probes. The intervals resample 298 cities in alphabetical order with NumPy default_rng(1221), drawing 2000 rows of 298 indices. Calibration stays fixed.

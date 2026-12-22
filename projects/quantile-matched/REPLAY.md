# Unchanged Qwen3-8B scores

Run in this directory with Python 3 and NumPy 2.0.2.

```sh
python3 replay.py
python3 -m unittest -v
python3 example.py
python3 matrix.py
```

The first command checks existing receipts byte for byte. It writes missing receipts. The last command prints the builder rows of proof-matrix.md. Keep the independent review rows when comparing.

The three files in data/raw come from the parent commit and paths in data/hashes_bf16.json. Each row index is zero-based in split.json and the score arrays. Column order follows panel in data/midterm.json. For each tok column subtract its frozen training mean and divide by its training standard deviation. Each probe flags scores strictly above its line.

The original line and the labelled reset coincide on unchanged weights. Both use the second highest of 200 truth scores. For the Gaussian comparison, parent_fit.py reproduces the parent fit on all 400 calibration scores. Select the component nearest the mean of the 200 truth scores and take its fitted 99th percentile.

For rank transfer only, split the 100 cities into two groups of 50. Each city supplies two statements of each class. Labels determine the mix by design. Both groups share truths with the original calibration. The transfer function sees only scores and the old line. Evaluate on 298 separate cities. Bootstrap draws index cities sorted by name. Reuse each draw across the three splits and take the median count within each draw.

The median of 13 fell short of 15. The joint prediction failed. The script ends at the unchanged model. No other builds or mix controls ran. The three seeds vary the calibration partition only. The city interval conditions on those partitions.

The illustration uses probe 33 on the second split, selected after the decision. example.py checks that truths occupy the first 100 ranks in each half. It saves sorted row IDs and the held-out truths above each line in data/example.json.

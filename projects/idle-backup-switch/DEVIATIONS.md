# Run record

No change to the question, thresholds, training code or scorer. Three pilot attempts lost worker contact (088yef1zw2, dv7avu6ui0, 08lzll6gqk). No results from these attempts entered scoring. The successful pilot gsg3b9hzs0 ran `bash run.sh pilot` at a589a7a98 and returned data in 19d499679. The pilot passed at 256 steps. Job zmvi453fwz ran `bash run.sh main` at 19d499679 and returned data in 89d1462d5. Both used the laptop queue with a 16 GB request. Successful jobs used 0.1088 and 0.7407 hours respectively.

From this directory with Python and NumPy (replayed with NumPy 2.0.2), run

    python3 test_summary.py
    python3 report.py

The second command runs the original summarize.py. It checks prompt order and the worst single cut at each update from the training traces. It adds details.json and expands proof-matrix.md with individual test counts and seed intervals. The uncut control uses the three main runs. The pilot only decides whether to proceed. The extra interval on the minimum single count describes eligibility. All t intervals are unbounded.

summary.json contains the decision, counts, uncertainty and margin changes. For each pick, initial_rank above 8 means the fixed list excluded that head. The random ratios are the 5th, 50th and 95th percentiles across sets. The denominators in the headline rows are intact counts for the two audits and 128 for single cuts.

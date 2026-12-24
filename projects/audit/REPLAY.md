# Rebuild the signed split

Use Python 3.12 on Apple silicon. Read PREREG.md for all choices. Run from this folder.

For saved scores only, install numpy==2.5.5 and run `python report.py`.
The script rebuilds summary.json and proof-matrix.md. Run sequentially.
The source of the controls is [Bal's implementation](https://github.com/mohamed-bal/relay-or-counterweight-paper/blob/9867a1c2b02e7afec8058e7c0dd5322d0ad9a4af/frozen/experiments/round17_pythia.py).
Control seeds 1 and 2 are pretrained checkpoints. Both use the same prompt seed 17.
Follow Bal's damage filter on the evaluation split after ranking by selection mean squared direct effect.
Both possible readings of the cutoff retain eight heads per checkpoint.
Qwen seeds index samples from one checkpoint per size.

To regenerate scores, use a fresh copy to avoid overwriting the archived files.

```sh
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
source .venv/bin/activate
python weights.py p1 p2 main small
python measure.py p1 1
python measure.py p2 2
python report.py
```

Check pythia.passed in summary.json before continuing. The original run paused at this point.
Tove released the control gate in room message 49619.

```sh
for key in main small; do
    for seed in 101 102 103; do
        python measure.py "$key" "$seed" || exit 1
    done
done
python report.py
```

The arrays in data/MODEL/SEED.npz index sequences, heads and scored positions.
Column j scores the token at index 26+j from the state at 25+j.
The clean score A omits the head axis. B, C, D and E are early_fixed, early, frozen and live.
The separate direct array projects the head change through the output weights. Compare it with B minus A.
The output vocabulary includes every tokenizer entry. We omit unused padding rows.
For speed the readout uses the target row minus the vocabulary mean row.
Each replacement uses the reference split mean of the head's value mix at that position.
MLX runs causal attention with no dropout. Each cut reruns the affected block and all later blocks.
Weights stay in their stored format until each operation casts them to float32.
The number of heads in Qwen refers to observations within draws. A head may appear in multiple draws.
Bootstrap indices have shape (2000,3,200) in replicate, draw and sequence order.
The bootstrap uses whole-sequence counts to weight raw moments. Each sequence has 23 scored positions.

Run `python check_scores.py` to verify the sampled IDs, selected heads and equations. Run `python tied.py` after downloading main to verify both copies of the embedding weights.

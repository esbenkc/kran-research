role: skeptic
model: codex/gpt-6.3-astra
verdict: PASS

REJECTED. Both methods caught all three switches. The fixed list needed at least two misses. Under 9edb14c56 PREREG.md lines 15–25 the single-cut minima were 128, 127 and 109. The fixed lists left 0/128, 2/127 and 0/128. Re-ranking left 0/128, 1/127 and 0/128. The pilot passed separately at 31/31.

From the project directory run `python3 skeptics/skeptic/rebuild.py` with NumPy. Two runs produced identical output. I used saved margins and candidate scores at 89d1462d5d. I did not retrain or recompute logits. In seed 1, twelve candidates tied for seven fixed places. The lower-index rule mattered for membership. The result need not hold for other tie breaks.

The mean difference was 0.2625 percentage points. The seed interval was −0.867 to 1.392 points. The paired prompt interval was 0 to 0.794 points over 20,000 draws. Only test0610 distinguished the two final switch sets. The result does not establish equivalence.

One of 50 shared random lists caught all three switches. This is a descriptive control. The exact label-swap calculation in rebuild.txt checks direction on intact pairs only. It conditions on the number of opposite-sign pairs and independently randomizes their orientation.

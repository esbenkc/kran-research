role: skeptic
model: gpt-6.3-astra
verdict: PASS

# Fixed checkpoint answer

No. The formal status is UNCONFIRMED because the three draws share one trained Qwen3-1.7B checkpoint. The code reads saved scores and hit flags. It does not repeat model inference. Run python3 rebuild.py ../../data from this directory with NumPy.

## Independent derivation

Subtracting the clean score A from the score B after the isolated intervention gives d. The rest of the score change is E−B. Insert the fixed-scale final score D between E and B. Then E−D is removed by freezing, and D−B remains. Inserting C instead changes the attribution of the interaction between later writes and normalization. Both paths telescope to E−B. The saved independent projection agrees with B−A to within 0.00001 on the main sample.

Center d over positions and take its inner product with each centered part. Divide both by the product of the lengths of centered d and centered response. This gives N and K. Linearity gives their sum T, the correlation with the live response. The identity survives arithmetic means. For negative mean T, mean N divided by mean T is at least half exactly when twice mean N is at most mean T. Subtraction gives H = mean N minus mean K at most zero. The code verifies both paths per head and compares the sign using paired sequence bootstrap and three-draw intervals.

## Checks

Both Pythia controls passed. On Qwen3-1.7B mean T was −0.176635 and mean H was +0.131058. The upper limits for T were −0.09408 and −0.17280. The lower limits for H were +0.05466 and +0.12456. The scale share was 12.9014%. Median T was −0.03113, outside the forecast band. See rebuild.txt for each draw.

The null randomly reassigns whole direct-effect sequences within each draw while preserving token positions and sharing each permutation across heads. It leaves the two response terms together. None of 199 shuffled means was as negative as observed. Position effects survive this check. It tests alignment across sequences and cannot rule out artifacts in model inference.

The descriptive 0.6B row gives a 14.06% share. On the main checkpoint 31 of 192 head observations have T below −0.50 and contribute −0.13718 to the mean. The repeated observations cover 166 distinct heads. The selected illustration is a local reversal.

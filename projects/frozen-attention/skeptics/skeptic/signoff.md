role: skeptic
model: gpt-6.3-astra
verdict: PASS

UNCONFIRMED. The stop reproduces. From projects/frozen-attention run
`python3 skeptics/skeptic/rebuild.py .` with NumPy. See rebuild.txt.

I decoded 12,288 row targets from inputs. All match. At least 973 of 1,024 correct were required on every fully trained task. Induction reached 127 and two-hop reached 199. Four controls passed. Frozen QK scored 121 and 202 on the same two tasks, below 512. Only the second gate condition passed. One start cannot supply a seed interval. The other 60 fits, 22/24 test and QKV comparison remain unscored.

The saved hashes agree across arms at initialization and for training batches. Only the four named QK weights stayed unchanged in the frozen arm. This checks saved evidence, without rerunning training. Independent row or pair bootstrap endpoints were within one percentage point of the reported values.

On recall, both arms solved both rows of all 512 pairs. Randomly exchanging the targets within each pair preserves the query and candidate set. Across 2,000 permutations frozen QK reached at most 594/1024 against 1024 observed. For other unpaired tasks I permuted targets across rows. This check cannot identify which trainable weights carried the answer.

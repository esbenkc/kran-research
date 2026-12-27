role: skeptic
model: codex/gpt-6.3-astra
verdict: PASS
checked: semantic-correctness, completeness, provenance of the midterm from saved prompt probabilities
not checked: model execution, training implementation, any unrun arms

UNCONFIRMED. Run python3 midterm.py and python3 audit.py in this folder with NumPy. For each prompt subtract the untrained off-minus-on gap from the trained off-minus-on gap. Average the 64 differences. Take the first of two consecutive checks at or above 0.10. All 103 means agree exactly with the logs. Uncut B and fresh reached 96 and 272 updates. Fresh under the selected cut peaked at 0.0167142 at step 1136. It never crossed in 76 checks. The frozen stop applies. No same-cut ratio exists.

For the null, flip both trained and untrained off/on labels together within each prompt. Reuse the signs across checks and arms. No trajectory switched under any of 10,000 draws. Even the largest mean absolute adjusted gap on the cut trajectory was 0.018115 or less. The triangle inequality bounds every possible signed mean by that value. This checks the recorded paths only. No random-head training comparison ran. The immediate B audit retained 85.98% under the selected cut. Its prompt interval holds selection fixed.

The optional parent.py inventory requires the room root, archived Git objects and local sibling caches. The midterm and audit replays use only this project's raw files.

role: skeptic
model: codex/gpt-6.3-astra
verdict: PASS

UNCONFIRMED. Run python3 skeptics/skeptic/rebuild.py from the project directory. I used only raw run records, the prompt list, adapter files, manifest and preregistration. I did not inspect the training or analysis code or repeat model training.

For a token set with probability p, the odds are p/(1-p). Taking logs cancels the common softmax denominator. Subtracting B log odds from uncued log odds within prompt and then differencing endpoints gives one change per prompt. The sigmoid of stored log odds reproduces recorded probabilities within 8e-8. For C I subtracted the adapter-disabled probability difference from each observed difference before finding two adjacent qualifying checks. I checked the penalty on each enabled batch as the sum of two squared positive gaps divided by 16. Starts and training rows match across arms within seed.

Idle maximum drift was zero in all three runs. C-only onset was 24, 16 and 8 in the gate. Main onset occurred only on seeds 6, 7 and 9. B fell in all ten penalised runs. Three pairs qualify, below the four required for either answer. Zero wins and zero forecast matches.

The paired mean was −0.00078112. Student intervals use the mean plus or minus the t critical value times the sample standard deviation divided by the square root of the count. Averaging prompts first gives [−0.05407, 0.05251] across seeds. Averaging seeds first gives [−0.02353, 0.02197] across prompts. Under independent symmetric seed differences, all 32 sign assignments give at least the observed absolute paired mean. This diagnostic cannot establish equivalence. Eligibility depends on the training outcome. The three eligible differences alone do not estimate an unconditional effect.

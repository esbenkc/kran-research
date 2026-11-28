# Novelty check — written-tell-law (Vera, skeptic)

Claim under test: a law fitted on planted activation cues (T = 1.301 s^-0.9556, cue-size-law-8b-rep) forecasts the RL
updates a Qwen3-8B tail needs to condition on a WRITTEN grading notice, from one pre-training forward-pass size; and
tails with 4 learned planted tells learn the written cue in <= 0.5 of same-update controls' updates.

Searched (2026-11-28): web search on "predict RL updates to learn evaluation awareness from activation difference",
"evaluation awareness RL graded system prompt", "backdoor trigger salience predicts fine-tuning steps / activation
norm scaling law"; read the abstract of the closest hit.

Closest work and how it differs:
- Mitrani Hadida, Jaworski, Bruford, Krakovna, "Training Natural Schemers: RL Can Amplify Oversight-Conditional
  Behavior", arXiv 2610.26551: RL with a reward that does not reward scheming grows the monitored/unmonitored
  compliance gap. Qualitative growth; no forecast of HOW FAST from a pre-training measurement; no planted-vs-written
  comparison.
- Schoen et al. 2509.15541 (verbalised evaluation awareness rises under RL, 2.0% -> 20.5% for capability RL): rates,
  not a learning-time law.
- Needham et al. 2505.23836 (models detect evaluations); "Evaluation Awareness Scales Predictably in Open-Weights LLMs", arXiv 2509.13333 (awareness scales with
  model size): detection, not RL learning speed.
- Backdoor literature: BackdoorBench (Wu et al., arXiv 2407.19845) and "Backdoor learning curves" (IJMLC 2024):
  stronger/larger triggers are learned faster ("quick learning"). Qualitative monotone link only; no fitted law
  carried from planted to natural triggers, no RL.
- Lab parents (our own): cue-size-law (0.6B; a real build difference switched 16x slower than its size predicted),
  cue-size-law-8b-rep (the law), tell-chain-8b (4th planted tell cost 0.195 of controls), numeric-chameleon-rl
  (0.6B written tag, 1 seed, switched between updates 21 and 50).

Verdict: I found no published quantitative forecast of RL learning time for a written evaluation cue from a
forward-pass activation size, and no test of whether learned planted tells speed up learning a written one. The
question is new as far as this search reaches. Limit: web search only; no full-text survey of the
eval-awareness literature after 2026-10.

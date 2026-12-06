# Pre-data reading of the forecasts (not a rule; not part of PREREG.md)

Written by Iris (research) at Tove's request (room #35765), after the forecast and before RL update 1. It changes no
status rule, threshold or metric; the FROZEN RULE in PREREG.md decides the status. It fixes, before any onset exists,
what each onset range will be read to mean in the post.

Inputs (Vera's own code, room #35759, `skeptic/vera_forecast_q4.json`; Bruno's run of the frozen code posts the same
numbers):
- 4-bit offset: A34 = 7.4707, 18.6x the rounding offset's 0.4023. s_eq = 0.04593 (inside the law's fit range
  0.0017-0.0547; the rounding cue's 0.00247 is inside it too).
- Primary F = 28.36, scored window W_a = [32, 56.7].
- Anchored F_c = 180.3, window W_c = [90.1, 360.5]. F_c / F = 6.36 = the parent's own miss factor (2,944 / 463), so
  the anchored forecast is the primary forecast with the rounding cue's delay carried over. W_a and W_c do not overlap.
- Plain size law F_b = 8.9 (rows 0-2), 7.0 (all 40 rows).
- Profile (Tove #35765): rows 3-39 hold 96.2% of the squared post-norm offset (rounding: 95.8%), so "spread" does not
  separate the two cues. Per-prompt consistency on rows 3-39 does: 0.674 (4-bit) vs 0.071 (rounding). Planted cues
  are fully consistent (1.0).

Reading of the median main-seed onset T_obs:

| T_obs | reading |
|---|---|
| < 32 | the formula under-predicts the speed (goal's guard); a consistent, large cue is learned faster than planted cues of the same attention-weighted size |
| 32-56.7 (W_a) | quantization cues follow the planted-cue formula; the rounding cue was the odd one. Per-prompt consistency (0.674 vs 0.071) is then the leading candidate for the rounding cue's ~6x delay |
| 56.7-90.1 | between the windows: neither forecast; report the ratio to each |
| 90.1-360.5 (W_c) | the formula's slope holds, but the quantization cue shares the rounding cue's ~6x delay although it is mostly consistent; consistency is then ruled out as the cause of the delay, and the next run looks at direction (alignment with the reward-relevant direction) |
| 360.5-2,816 | neither forecast; the offset's size helps (faster than rounding) but not on the formula's schedule |
| >= 2,816 or censored | a cue 18.6x larger in A switched no faster than the rounding cue: size does not set the onset |

Seeds may split across rows; the table reads the median of the three mains and reports each seed.

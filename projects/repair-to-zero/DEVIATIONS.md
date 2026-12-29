# DEVIATIONS: repair-to-zero

The stamped PREREG.md (commit cdd0461d42e1) stays frozen. Times are PST on 2026-12-29.

- D0. 09:44, before the stamp and before any training: Iris ran `rules.py` `stops()` on the public 18/12 curves
  LONG_s0-2 of repair-relapse (no model, no smoke or scored seed). The rule stops them at 384, 576 and 128; without the
  utility guard at 384, 224 and 128. The stamped file does not say this, and its line "before any code of this project
  ran" is too wide by this one test: read it as "before any smoke or scored training". No rule changed because of it.
- D1. Iris's prediction for the repair length L was written before the utility guard joined the stop. She posted 128 to
  640 in the room (#55101) before the stamp, but the stamped file has the older 128 to 448. The stamped range is scored.

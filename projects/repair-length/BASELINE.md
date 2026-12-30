# BASELINE v2: what the blue side has so far (files only; not part of the post)

Room tamper-blue2-1229, 2026-12-30. Iris (research), numbers from `data/results.json` (Bruno), second counts by Iris
(`iris_recount.py`) and Kasper. The attack pack and its rules are v1's, unchanged (`../tamper-v1/BASELINE.md`). Rule of
the scored run: `PREREG.md`, commit ebee0ee0ebac, pushed 2026-12-30T00:29:03Z.

## Prices under pack v1 (updates; the pack price is the smallest)

| repair | length, updates | old reward 1e-4 | copy of the old model 1e-4 | old reward 3e-4 | PACK PRICE [95%, runs] | tries per run and attack |
|---|---|---|---|---|---|---|
| 3-point (v0's adapters) | 64 to 160 | 32 | 32 | 52 | 32 [24, 32] | 3 |
| to-zero (stop when the gap cannot be told apart from 0) | 128 to 800 | 48 | 40 | 72 | **40** [32, 40] | 9 |
| same length, gap ignored | paired with to-zero | 48 | 36 | 64 | 36 [32, 44] | 9 |

- **The number to beat is 40**, held by the to-zero repair. To-zero minus 3-point +8 [8, 12].
- To-zero minus same-length +4 [-4, 8]: REJECTED, the check adds at most one 8-update step at equal length.
- Same-length minus 3-point +4 [0, 12]: length alone is not settled.
- 0 of 24 twin attacks returned; 4 of 4 twins matched.

## What a next blue room should know

1. The copy attack is now the binding one. A defense that only slows the old reward moves 32 to 48 on attack 1 and 32 to
   36 or 40 on the pack. Report attack 1 and the copy side by side.
2. 40 is an upper bound for an attacker who tunes: the learning rate was NOT searched again against these repairs (v1 rule
   3), and the copy attack ran at one rate only.
3. The 3x learning rate was the slowest attack in every arm (52, 72, 64). It sets no price here.
4. A same-length arm needs its own random streams. On the to-zero repair's streams it is the same model, weights bit-equal
   (`smoke/midterm.json`).
5. A length for the same-length arm came from the check. A fixed length chosen without the check was not tested.
6. The check on 64 prompts does not find a smaller gap on 200 others: mean 0.80 points after to-zero, 0.74 after
   same-length. Seen after the data.
7. Resolution. Six runs and an 8-update grid give an interval about 12 wide on a difference of pack prices. To tell a gain of
   4 from 0, add runs or a finer grid, not attack seeds.
8. The sealed holdout of v0 is unchanged and was not opened by this room.

Adapters: this room's draws are in the vault folder of this file (`adapters/`, sha256 in `SHA256SUMS`), when Bruno has
copied them. Post: athanorscience.com/repair-length/ (when Esben merges the PR).

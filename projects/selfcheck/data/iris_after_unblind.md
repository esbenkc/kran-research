# After the unblind (Iris, 31/12 16:2x): second count, sensitivity, causes
Input: scored/claims_raw.jsonl joined with Kontrollant's settle/answers.jsonl. All 19 DIFFERENT are settled, ids and slugs match.

Update 16:16: Kontrollant ruled 34 and 85 post-wrong (#56589), so row 2 is now the official count: 154 of 159, 5 wrong, 11 checker-wrong.

| Count | right | checkable | share | 95% interval | verdict |
|---|---|---|---|---|---|
| all 180 | 156 | 159 | 98.1% | 95.8 to 100 | CONFIRMED |
| 34 and 85 as wrong (bound broken before rounding) | 154 | 159 | 96.9% | lower end 94.1 | CONFIRMED |
| 3 unclear as wrong | 156 | 162 | 96.3% | lower end 92.8 | CONFIRMED |
| both | 154 | 162 | 95.06% | lower end 91.4 | CONFIRMED, just over 95 |

Wrong 3 (112, 164, 171), unclear 3 (70, 114, 172), no number 18. All 180 as the base: 156/180 = 86.7%.
Without the 3 codex-built posts 139/142 = 97.9%. Without 54 and 59: 154/157 = 98.1%. Without claim 1: 156/159. Live before the gate 133/136, after 23/23.
By type (right/checkable): count 56/56, share 54/55, interval 20/20, other 26/28.

## The 13 "checker-wrong" before the ruling (11 after it)
- 4 are not checker errors: 18, 34, 85, 90 (34 and 85 are now post-wrong). Kontrollant got the checker's number. Our scorer was too strict: it read '1,900', '2,700' and '5,200' as exact to one unit, and 34 and 85 as strict bounds.
- 9 are other readings or methods by the checker: 19, 22, 58, 68, 79, 120, 162, 165, 179. For 22, 162 and 165 the post's method sits in skeptics/, which we withheld.

## The 18 without a number, by cause
- 14: the source sits in a folder or file that we withheld: 16, 31, 43, 44, 45, 46, 52, 61, 63, 100, 148, 159, 160, 173. The files exist. I did not test whether raw inputs would be enough to recompute them.
- 2: the input is not in the project folder: 1 (runs of an older post) and 88 (clean_tokens.npz is gone).
- 2: we cut the context sentences, and the claim could not be placed: 102 and 118. For 102 the checker still offered 1.13% (0.89 to 1.37), which fits the post.

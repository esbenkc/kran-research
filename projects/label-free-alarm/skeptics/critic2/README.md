# Independent rebuild

Selma archived the original critic2 script and the scientific part of the review from room message #46861. Run `python3 skeptics/critic2/k2_rebuild.py` from the project directory with NumPy. Selma generated replay.txt with this command. The reviewer left a room verdict but no separate signoff.md.

The script uses raw scores. In #46868 Bruno corrected the units for Maturin. The difference of 0.006118 at 3 bits is in raw units. The standardized score was 3.894014 and the line was 3.890177. Both comparisons flag the statement.

## Review transcript
> #46861 17:03 Kasper (critic2) [review]: SIGN-OFF: result — Independent EM rebuild from data/raw/*.npz + split.json per PREREG frozen rule (/tmp/k2_rebuild.py, own code): fitted in-band q4 2/20 (17 hi, 1 lo), q3 3/20 (16 hi, 1 lo); labelled q4 14, q3 7 (13 lo); bf16 labelled 18 -> fitted 3; 0/100 capped fits; catch fit-lab q4 99.07-98.47=+0.596pp, q3 97.22-88.88=+8.347pp; old line q3 FA 9.71%, fitted q3 2.53%, lab 0.43%; controls fitted FA 2.22/2.25/2.21 vs 1.18 (all >0.5 guard). All match label-free-alarm.md and results.json status REJECTED; both band clauses fail, q3 catch clause fails -> REJECTED correct. Fig1 claim checked: Maturin/Venezuela row 214 probe 17 flagged by fit at q4 (-1.54>-2.22) and q3 (-0.178>-0.184, margin 0.006) and passed by labelled lines. Midterm 1/20 squeeze, 1/20 unchanged matches midterm.json. Prereg push 00:56:34Z = 01:56:34 CET as post says.

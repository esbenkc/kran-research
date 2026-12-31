# Printed answers in the blind copies: full search (Iris, 31/12, after critic2's FAIL #56631)
critic2 is right. My first scan (iris_leakscan.py) and blind.py both looked for the rounded number only.

Two searches over all 180 claims:
1. iris_leakscan2.py: kept text files with at most 1,500 numbers; a number with 4+ digits that rounds to the post's number, or the exact number; all numbers of a claim within 12 lines. 121 candidates, read by eye: most are chance (line numbers, seeds, small counts).
2. iris_displayed.py: the 30 session logs, 180 commands. Did a read command SHOW all numbers of a MATCH claim? 48 candidates, read by eye. For 26 values from search 1 I also looked up the first command whose output held the value.

| Group | Claims (draw_index) | n |
|---|---|---|
| MATCH, and a kept file printed the answer or the counts behind it | 32 37 38 40 42 66 67 71 84 89 97 98 101 105 107 113 117 121 122 125 139 141 143 144 156 175 176 177 | 28 |
| ... of these, shown to the checker before it computed | 32 113 117 122 125 177 | 6 |
| ... of these, at least one number read from the file, not computed | 117 125 177 | 3 |

32: data/fits/cut_grid.json prints "kstar": 128. The checker also searched the grid rows of that file.
84, 97 and 117 were added at 16:35, found by critic2 (#56653). My search missed them. 117 is each run's own logged share, in data/kaudit/, which PREREG.md allowed to stay.
For the other 22, the session never showed the printed value, or showed it only in the output of the checker's own computation. Example: score_counted.txt (hiding-vs-stacked) was listed by `find` and never opened.

| Those claims counted as incomplete | right | share | 95% interval | verdict |
|---|---|---|---|---|
| 3 | 151 of 156 | 96.8% | 94.0 to 99.3 | CONFIRMED |
| 6 | 148 of 153 | 96.7% | 93.8 to 99.3 | CONFIRMED |
| 28 | 126 of 131 | 96.2% | 92.7 to 99.2 | CONFIRMED |

Limits: larger files, binary files and answers split over more than 12 lines are not covered. Small counts (under 10) cannot be told from chance. The list of 28 is a reading by two agents and may still miss some. A run's own logged end value counts as printed here; PREREG.md allowed such files to stay.

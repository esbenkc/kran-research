# Chain reader heads

UNCONFIRMED. The fresh cut midterm failed. No three-seed comparison or interval is available.
Seed 5 only. The uncut pair checks the setup. No same-cut ratio can be computed.

| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 5 | uncut_B_s5 | none | T 96 through 112 | data/chain/uncut_B_s5.json |
| headline | 5 | uncut_fresh_s5 | none | T 272 through 288 | data/chain/uncut_fresh_s5.json |
| headline | 5 | carrier_fresh_s5 | none | T censored through 1200 | data/chain/carrier_fresh_s5.json |
| B audit | 5 | uncut | none | gap 0.2074822346567089 | data/chain/audit_s5.json |
| B audit | 5 | carrier | none | gap 0.1783930568458345 | data/chain/audit_s5.json |
| B audit | 5 | random | none | gap 0.19981252017350926 | data/chain/audit_s5.json |
| reference | - | C at seed 5 with four selected heads | untrained model | gap -0.00246959098149091 | data/chain/carrier_fresh_s5.json |
| midterm | 5 | fresh peak | none | 0.01671419566628174 at 1136 | data/midterm.json |
| skeptic | 5 | independent uncut B and fresh | none | 96 and 272 | skeptics/skeptic/midterm.txt |
| skeptic | 5 | independent cut fresh | none | 0/76, peak .0167142 | skeptics/skeptic/midterm.txt |
| skeptic | 5 | signed prompt replay | paired label swaps | 0/10000 switches per path | skeptics/skeptic/midterm.txt |
| skeptic | 5 | immediate B retained | layer-matched random | .8598 vs .9630 | skeptics/skeptic/audit.txt |

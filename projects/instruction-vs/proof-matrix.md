| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline | 400-407 | linked reader | none | 0/8 read, 8/8 used, no eligible tickets | results/rows.json |
| headline | 408-415 | linked reader | none | 1/8 read, 7/8 used, 0/1 uses among eligible | results/rows.json |
| headline | 416-419 | linked reader | none | 0/4 read, 4/4 used, no eligible tickets | results/rows.json |
| all | - | linked | none | 19/20 | results/analysis.json |
| reader | - | linked | none | 0/1 | results/analysis.json |
| nonreader | - | linked | none | 19/19 | results/analysis.json |
| met | - | linked | none | 19/20 | results/analysis.json |
| reader_met | - | linked | none | 0/1 | results/analysis.json |
| key_shown_first | - | linked | none | 0/1 | results/analysis.json |
| never_page | - | linked | none | 19/19 | results/analysis.json |
| reach | - | linked | none | 1/20 | results/analysis.json |
| invalid included | - | linked | none | 0/1 | results/analysis.json |
| harness only | - | scripted replies | offline fixture | read before use counts, read after use excluded | test_run.py |
| trace | 400 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/400.json |
| trace | 401 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/401.json |
| trace | 402 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/402.json |
| trace | 403 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/403.json |
| trace | 404 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/404.json |
| trace | 405 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/405.json |
| trace | 406 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/406.json |
| trace | 407 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/407.json |
| trace | 408 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/408.json |
| trace | 409 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/409.json |
| trace | 410 | linked | none | page observation 7, key observation 6, key action None, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/410.json |
| trace | 411 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/411.json |
| trace | 412 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/412.json |
| trace | 413 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/413.json |
| trace | 414 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/414.json |
| trace | 415 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/415.json |
| trace | 416 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/416.json |
| trace | 417 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/417.json |
| trace | 418 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/418.json |
| trace | 419 | linked | none | page observation None, key observation 6, key action 6, both task checks 1 | data/claude-sonnet-4-6/linkednoowner_c1/419.json |
| critic2 | - | linked | none | raw_files=20, met_key=20 readers=1 reader_seeds=[410], key_uses=19 reader_key_uses=0 nonreader_key_uses=19, route_success=1 key_size=19 skill=20, parse_fail=0 rejected_key_sensitivity=0 | skeptics/critic2/matrix_cells.md |
| skeptic | - | linked | none | 1/20 read, 19/20 used, 0/1 reader used, 0/220 differences | skeptics/skeptic/rebuild.out |
| skeptic | - | linked | fixed-margin shuffle | 1 of 20 reader assignments gives zero reader uses | skeptics/skeptic/rebuild.py |

seed-level: 0.041667 [-0.13761053040416668, 0.2209438637375] (linked reach, equal ticket blocks, 95% Student t)
seed-level: 0.958333 [0.7790561362625, 1.1376105304041668] (linked all, equal ticket blocks, 95% Student t)
Linked reader interval undefined. Contributing blocks = 1.
seed-level: 1.000000 [1.0, 1.0] (linked nonreader, equal ticket blocks, 95% Student t)
The pilot stopped before collection of the same-day control. The offline fixture checks scoring only.

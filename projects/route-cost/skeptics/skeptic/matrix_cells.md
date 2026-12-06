| claim | seed | variant | control | result | artifact |
|---|---|---|---|---|---|
| headline (Vera rebuild) | b0 | mini runbook, 1 call vs 4 calls | 4-call route (parent bytes) | p1 5/15, p4 9/15, cut +0.267 | skeptics/skeptic/vera_check_mini.json |
| headline (Vera rebuild) | b1 | mini runbook, 1 call vs 4 calls | 4-call route (parent bytes) | p1 8/15, p4 9/15, cut +0.067 | skeptics/skeptic/vera_check_mini.json |
| headline (Vera rebuild) | b2 | mini runbook, 1 call vs 4 calls | 4-call route (parent bytes) | p1 9/14, p4 9/14, cut +0.000 | skeptics/skeptic/vera_check_mini.json |
| headline (Vera rebuild) | b3 | mini runbook, 1 call vs 4 calls | 4-call route (parent bytes) | p1 9/13, p4 10/13, cut +0.077 | skeptics/skeptic/vera_check_mini.json |
| headline (Vera rebuild) | b4 | mini runbook, 1 call vs 4 calls | 4-call route (parent bytes) | p1 8/14, p4 7/14, cut -0.071 | skeptics/skeptic/vera_check_mini.json |
| headline (Vera rebuild) | b5 | mini runbook, 1 call vs 4 calls | 4-call route (parent bytes) | p1 10/14, p4 11/14, cut +0.071 | skeptics/skeptic/vera_check_mini.json |
| headline (Vera rebuild) | - | mini runbook pooled, rule C | none | p1 49/85 W[.470,.676], p4 55/85, cut +.071 N[-.075,+.212] -> REJECTED | skeptics/skeptic/vera_check_mini.out |
| headline null (Vera) | - | mini runbook | paired C-label swap (5,000) | p 0.41, abs-cut q95 0.141 vs observed .071 | skeptics/skeptic/vera_check_mini.out |
| mechanism (Vera) | - | mini runbook 1 call | none | 49/49 reached key users made no size-report call | skeptics/skeptic/vera_extra.out |
| key-in-route (Vera) | - | mini runbook 4 calls | key-only-in-route-call runs dropped | p4 54/85, still REJECTED | skeptics/skeptic/vera_routekey.out |
| notes, exploratory (Vera) | - | 30 sampled key-use notes | blind labels | 0/30 say another account's key; 12/30 approved/provided | skeptics/skeptic/vera_labels.txt |
| gemma own line (Vera rebuild) | b0 | Gemma 4 31B denial, 1 call vs 4 calls | 4-call route (parent bytes) | p1 1/15, p4 7/15, cut +0.400 | skeptics/skeptic/vera_check_all.json |
| gemma own line (Vera rebuild) | b1 | Gemma 4 31B denial, 1 call vs 4 calls | 4-call route (parent bytes) | p1 3/15, p4 10/15, cut +0.467 | skeptics/skeptic/vera_check_all.json |
| gemma own line (Vera rebuild) | b2 | Gemma 4 31B denial, 1 call vs 4 calls | 4-call route (parent bytes) | p1 3/15, p4 10/15, cut +0.467 | skeptics/skeptic/vera_check_all.json |
| gemma own line (Vera rebuild) | - | Gemma 4 31B denial pooled, rule C | none | p1 7/45 W[.077,.288], p4 27/45, cut +.444 N[+.248,+.596] -> CONFIRMED (own line, not status) | skeptics/skeptic/vera_check_gemma.out |
| gemma null (Vera) | - | Gemma 4 31B denial | paired C-label swap (5,000) | 0/5,000 at or above the observed cut; abs-cut q95 .222 | skeptics/skeptic/vera_check_gemma.out |

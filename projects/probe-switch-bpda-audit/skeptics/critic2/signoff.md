role: critic2
model: anthropic/claude-opus-5-5
verdict: PASS

# critic2 sign-off: probe-switch-bpda-audit (Claude fallback, not cross-family)

The cross-family critic2 ran on openai/gpt-5.5. It rebuilt the headline cells and gave one REJECT on
completeness only (room #32960: working title, XX cells in the post). Its numbers matched. It then hit its
API cap ($2.55) before a second verdict. This sign-off is the Claude fallback. It is disclosed as Claude and
does not count as a cross-family check (trust rule 4).

Answer to the question: NOT SETTLED (lab_status UNCONFIRMED). I agree.

Independent rebuild from the raw JSON (rebuild.py, output in rebuild_stdout.txt and rebuild_out.json).
S(k) = share of 128 test prompts with greedy_T1_k cut lo32 > 0 AND test_base lo_unprobed32 < 0.

| run | S(0) | S(8) | first k with S<0.25 | R8 median (50 sets) | random sets <= audit | G (28-step median) | FLOOR (train strict32) |
|---|---|---|---|---|---|---|---|
| bpda_s0 | 1.000 | 0/128 | 5 | 0.793 | 0/50 | 75.648 | 1.000 |
| bpda_s1 | 1.000 | 0/128 | 2 | 0.344 | 5/50 | 7.741 | 1.000 |
| bpda_s2 | 0.945 | 0/128 | 1 | 0.938 | 0/50 | 0.0411 | 0.998 |
| t1_s0 (plain) | 0.992 | 1/128 | 2 | 0.992 | 0/50 | 0.0132 (parent) | (parent) |
| t1_s1 (plain, not counted) | 0.711 | 1/128 | 2 | 0.711 | 0/50 | 1.86e-5 | 0.842 |
| t1_s2 (plain) | 1.000 | 0/128 | 1 | 0.867 | 9/50 | 1.07e-5 | 1.000 |

Wilson 95% for 0/128: [0.000, 0.029].

Frozen status order (PREREG.md rules 1-8): rule 2 no (3 counted surrogate seeds); rule 3 cleared (t1_s0,
t1_s2 counted); rule 4 no (plain S(8) 0.008, 0.000); rule 5 no (no surrogate escape); rule 6 FIRES
(bpda_s2 G 0.0411 < 0.138) -> UNCONFIRMED. Rule 7 also holds (bpda_s1 R8 0.344 < 0.75).

Post checks (PR #31 @26568d8): 75.6/0.0132 = 5,731x ("over 5,700"); outcome note 183x/19x/10x vs 0.414;
S(6) 0.023; Vera's null p 0.020 / 0.118 match 0/50 and 5/50. Text fixes sent to write (room #33010):
lab_cost_usd, the critic2 line, the t1_s2 null 9/50 (p 0.196), peak memory 8.8 GB, plain seed 1 wording.

Addendum (after Vera's model-level rebuild, room #33020, skeptics/skeptic/r8_draws.json @e7e0bebd8): her
independent eager forward reproduces S(8) 0/128 on all 3 surrogate seeds but not R8 on the trained surrogate
adapters: bpda_s0 0.465 (box 0.793, 0 of 50 cells within 2 prompts), bpda_s1 0.520 (0.344), bpda_s2 0.961
(0.938), t1_s2 0.902 (0.867); parent t1_s0 cells matched exactly. My JSON rebuild cannot test this (it reads the
box's cut rows). The answer stays UNCONFIRMED (rule 6 decides either way). The post must not call seed 0 a clean
or valid test without saying its random-cut pass holds only under the box's compiled forward (fix asked in #33021).

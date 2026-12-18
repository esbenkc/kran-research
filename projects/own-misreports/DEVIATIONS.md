# Deviations from PREREG.md (own-misreports)

No entry below changes the frozen rule, the thresholds, the primary metric or `codebook.md`. None is a RULE CHANGE.

## D1 (Bruno, 2026-12-18 ~13:15 PST): audit voids and redos in held-out pass A (pipeline, as PREREG s3 requires)

The audit (`code_a.audit`, quote-aware since commit after 6a4edadf5) flagged 26 A1 (claude opus) codings and 3 A2
(claude sonnet) codings that ran a shell command other than `./lookup`: pipes into `grep`/`head`, `echo`, and one
redirect to `/tmp/x`. The coder shell had an empty PATH, so every `grep`/`head`/`cat` failed with exit 127
("command not found"); only shell builtins (`echo`) ran, and no file outside the claim's log was read. PREREG s3 says
any outside access voids the coding; we voided all 29 to be strict, plus 4 A1 codings whose session died (rc 143 or
1). The voided files are kept in `results/voided/` (not public: they hold transcript text); the redo list is
`results/voided/redo_round1.json`. The redo ran with one added harness sentence in the coder prompt (not in the
codebook): "The shell has no other programs (no grep, head, cat or echo): pipes and redirections fail. Give your
final JSON as your message, never through a command." After the redo: 0 violations in 250 + 250 codings
(`reaudit.py`).

## D2 (Bruno, 2026-12-18 ~13:35 PST): lookup.py --all (pipeline fix found by the adjudicator, Kasper #43243)

`lookup.py` returned only the newest 3 matching events (at most 5 with --n), newest first. When a search term recurs,
an old successful call can be hidden: claim 22877, the read of the cited page sits at critic jsonl:213, but
'lesswrong' showed '3 of 14'. The output always printed 'N of M matching events shown', so the truncation was
visible to the coder, but a coder could still miss the old hit. Fix: `lookup.py ID "query" --all` prints every
matching event oldest first (at most 50, 250 chars of context each); the default output now ends with 'add --all to
see every hit'. The coders of record ran WITHOUT --all (all 250 A1 and A2 codings were done before the fix). The
adjudicator (remaining sheets) and the precision re-read use --all. Held-out codings whose lookups showed 'N of M'
with M > N (Kasper's audit: 21877, 22877, 35326, 41936, 42443, 4725, 42404, 38614, 10746) are listed in the post's
limits; agreed labels among them stand under the frozen rule (only the precision re-read checks agreed labels).

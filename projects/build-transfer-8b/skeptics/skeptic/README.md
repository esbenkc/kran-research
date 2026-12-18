role: skeptic (Vera)
# Vera's receipts (build-transfer-8b)

Continuation room oracle-1218-build-transfer-cont. Own code, written from PREREG.md (8878d3fad); never imports the
room's analyze.py or secondary.py. Verdict and numbers: signoff.md. Novelty: novelty.md.

Run from this folder (python3, standard library only; reads ../../data/readouts.jsonl):

    python3 vera_rebuild.py ../.. > vera_rebuild.out      # frozen rule: closure, crossing, band, onset, P1-P4, status, midterm
    python3 vera_diag.py ../.. > vera_diag.out            # Taylor closure, alternative c definitions, gap split, time-shuffle null
    python3 vera_adamc.py ../.. > vera_adamc.out          # scalar c in Adam's metric; per-update push size
    python3 vera_signs.py > vera_signs.out                # sign consistency, push/net ratio (needs vera_rebuild.json)
    python3 vera_fidelity.py ../.. > vera_fidelity.out    # onset on two read paths; replay vs parent
    python3 vera_secondary.py ../.. > vera_secondary.out  # early-warning alarms, collapse; match with data/analysis.json
    python3 vera_dips.py ../.. > vera_dips.out            # single-point transfer dips below 0.9 before each split

prior_room/: my parent-room folder (own Qwen3-8B tail, parent-number validation, rule proxy), written before any
replay data.

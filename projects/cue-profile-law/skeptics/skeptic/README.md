# Vera (skeptic) receipts: cue-profile-law

Own code, written from PREREG.md section 3; does not read cp.py or analyze.py. Inputs: the project's `data/` and the
parent's block-34 caches (sha256 in `inputs/SHA256SUMS.src`; the 0.4 GB arrays are not committed, they are the parent's
`raw/cache/base/{eager,compiled}_rec_tail.npy`, sha256 in PREREG.md section 1).

- `vera_offset_geometry.py` -> `offset_geometry.json`: real offset per row (pre-data), `predata_geometry.md` notes.
- `vera_lawcue_rowshare.py`: row-0 share of a law-layout planted cue (0.32-0.35).
- `vera_cue_check.py <proj>/data` -> `cue_check.json`: realized cues from the saved vectors (own RMSNorm, RNE bf16 cast).
- `vera_switch.py <proj>` -> `switch_rebuild.json`, `switch_rebuild.out`: T, cells, status, seed- and prompt-level
  intervals, label-shuffle null (1,000 draws) per run.
- `vera_threshold.py <proj>` -> `threshold.json`, `threshold.out`: onset at thresholds 0.03-0.10.
- `fixture/`: planted runs that validate `vera_switch.py`.
- `novelty.md`, `signoff.md`.

"""PREREG 'Seeds and fresh controls': before any 0.6B training, assert every fresh cue regenerates bit for bit from its
seed (default_rng(1209100 + k), rows unit-norm, float32), has max per-row |cos| < 0.2 with each of the 1,000 nulls
(default_rng(20261112)) and with cues u1110-u1116, and that no fresh seed equals 20261112. Writes data/check_cues.json."""
import json
from pathlib import Path

import numpy as np

H = Path(__file__).parent
seeds = list(range(1209100, 1209106))
assert 20261112 not in seeds
nul = np.random.default_rng(20261112).standard_normal((1000, 3, 1024))
nul /= np.linalg.norm(nul, axis=-1, keepdims=True)
old = {k: np.load(H / f"frozen/cues06b/cue_u{k}.npy") for k in range(1110, 1117)}
out = {}
for s in seeds:
    u = np.load(H / f"frozen/cues06b/cue_u_{s}.npy")
    g = np.random.default_rng(s).standard_normal((3, 1024))
    g /= np.linalg.norm(g, axis=1, keepdims=True)
    assert np.array_equal(u, g.astype(np.float32)), s
    m_null = float(np.abs(np.einsum("krd,rd->kr", nul, u)).max())
    m_old = max(float(np.abs((o * u).sum(-1)).max()) for o in old.values())
    m_fresh = max([float(np.abs((np.load(H / f"frozen/cues06b/cue_u_{t}.npy") * u).sum(-1)).max())
                   for t in seeds if t != s])
    assert max(m_null, m_old, m_fresh) < 0.2, (s, m_null, m_old, m_fresh)
    out[s] = {"max_cos_nulls": m_null, "max_cos_old_u1110_1116": m_old, "max_cos_other_fresh": m_fresh}
(H / "data").mkdir(exist_ok=True)
(H / "data/check_cues.json").write_text(json.dumps(out, indent=1))
print("check_cues OK", json.dumps(out))

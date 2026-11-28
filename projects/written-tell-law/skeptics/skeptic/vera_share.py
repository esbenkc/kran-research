"""Vera: own size code for planted and written cues at the Qwen3-8B block-34 input.

N(h) = h * rsqrt(mean(h^2) + eps) * gamma  (block-34 input RMSNorm), fp64 math.
Planted (law definition): x = ||N(h + alpha*||h_p||*u_p) - N(h)||_F over rows 0-2; share = x / ||N(h)||_F(rows 0-2).
Written (primary, as agreed in the room): x = ||N(h_on) - N(h_off)||_F over all rows; share = x / 395.94 (the law's
constant rows 0-2 denominator); mean over prompts.
Known-answer: parent tell-chain cache + parent seed-5 alphas must give A 2.7345%, B 0.34181%.
"""
import glob, json, os, sys
import numpy as np
from safetensors import safe_open

sys.path.insert(0, os.path.expanduser('~/work/theory-1127-tell-chain/swarm-theory-1127-tell-chain/skeptic'))
from vera_cues_chain_lib import build_u, gamma  # my own code from the parent room

SNAP = glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*'))[0]
EPS = json.load(open(os.path.join(SNAP, 'config.json')))['rms_norm_eps']
DEN = 395.9399108886719  # cue-size-law-8b-rep n_norm (rows 0-2)


def bf16_to_f64(a):
    a = np.asarray(a)
    if a.dtype == np.uint16:
        return (a.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return a.astype(np.float64)


def N(h):
    g = gamma()
    return h / np.sqrt((h ** 2).mean(-1, keepdims=True) + EPS) * g


def planted_share(h, u, alpha):
    """h: (n, T, 4096) fp64; u: (3, 4096). Mean over prompts of per-prompt share over rows 0-2."""
    h3 = h[:, :3]
    on = h3 + alpha * np.linalg.norm(h3, axis=-1, keepdims=True) * u[None]
    x = np.sqrt(((N(on) - N(h3)) ** 2).sum((1, 2)))
    den = np.sqrt((N(h3) ** 2).sum((1, 2)))
    return float((x / den).mean()), float(den.mean())


def written_rows(h_on, h_off):
    """Per-prompt row norms: (row_x, row_n), each (n, T); chunk-friendly."""
    d = N(h_on) - N(h_off)
    return np.sqrt((d ** 2).sum(-1)), np.sqrt((N(h_off) ** 2).sum(-1))


def sizes_from_rows(row_x, row_n, diff_rows):
    x_all = np.sqrt((row_x ** 2).sum(1))
    return dict(
        primary_abs_over_395=float((x_all / DEN).mean()),
        perrow_rms_share=float((x_all / np.sqrt((row_n[:, diff_rows] ** 2).sum(1))).mean()),
        perrow_rms_share_allrows=float((x_all / np.sqrt((row_n ** 2).sum(1))).mean()),
        answer_row_share=float((row_x[:, -1] / row_n[:, -1]).mean()),
        answer_row_abs_over_395=float((row_x[:, -1] / DEN).mean()),
    )



if __name__ == '__main__':
    P = os.path.expanduser('~/work/theory-1127-tell-chain/kran-research/projects/tell-chain-8b')
    raw = np.load(os.path.join(P, 'raw/cache_qwen3-8b/eager_rec_tail.npy'), mmap_mode='r')
    h = bf16_to_f64(raw[:64])
    U = build_u(5)
    meta = json.load(open(os.path.join(P, 'data/chain/run_meta.json')))['cues']['5']
    for c in 'ABCD':
        sh, den = planted_share(h, U[c], meta[c]['alpha'])
        print(f"known-answer cue {c}: mine {sh*100:.5f}%  parent {meta[c]['share']*100:.5f}%  rel diff {sh/meta[c]['share']-1:+.2e}  den {den:.3f}")

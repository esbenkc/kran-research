"""Vera: coherence of the written offset across rows. Train-mean raw offset d_r = mean_prompts(h_on - h_off)[r], rows 7-44;
mean pairwise cosine over row pairs; also the share of the per-prompt offset energy that is prompt-constant (train mean)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prev'))
from vera_share import bf16_to_f64
C = '/Users/esben/work/theory-1128-written-tell-law/swarm-theory-1128-written-tell-law/build/smoke/cache_pairs'
REF = '/Users/esben/work/theory-1128-written-tell-law/kran-research/projects/written-tell-law/ref/prompts.jsonl'
A = np.load(f'{C}/p1_on/eager_rec_tail.npy', mmap_mode='r'); B = np.load(f'{C}/p1_off/eager_rec_tail.npy', mmap_mode='r')
ids = json.load(open(f'{C}/p1_off/meta.json'))['prompt_ids']
split = {json.loads(l)['id']: json.loads(l)['split'] for l in open(REF)}
tr = [i for i, p in enumerate(ids) if split[p] == 'train']
D = bf16_to_f64(A[tr]) - bf16_to_f64(B[tr])  # (n, 45, 4096)
m = D.mean(0)[7:]
u = m / np.linalg.norm(m, axis=1, keepdims=True)
cos = u @ u.T; iu = np.triu_indices(len(u), 1)
const = (np.linalg.norm(D.mean(0)) ** 2) / ((D ** 2).sum((1, 2)).mean())
w = np.linalg.norm(m, axis=1); wc = (w[:, None] * w[None]) [iu]
print('rows 7-44: mean pairwise cos %.4f, norm-weighted %.4f, median %.4f, max %.4f' % (cos[iu].mean(), (cos[iu] * wc).sum() / wc.sum(), np.median(cos[iu]), cos[iu].max()))
print('cos row7 vs rows 8-10: %s' % np.round(cos[0, 1:4], 3))
print('prompt-constant energy share (raw space, all rows): %.4f' % const)
print('||sum_r d_r|| / sqrt(sum ||d_r||^2) = %.3f (1 = incoherent, sqrt(38)=%.2f fully aligned)' % (np.linalg.norm(m.sum(0)) / np.sqrt((w ** 2).sum()), np.sqrt(38)))

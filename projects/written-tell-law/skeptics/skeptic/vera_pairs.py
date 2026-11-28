"""Vera: re-measure the written-pair sizes from Bruno's raw caches with my own code (vera_share.written_sizes).
Also re-tokenise the pair texts myself (Qwen3-8B tokenizer, add_special_tokens=False) and check: 45 tokens,
on/off differ only at row 7, cache rows 0-6 bit-identical. Primary = mean over TRAIN prompts of
||N(h_on)-N(h_off)||_F(all rows)/395.94."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from vera_share import bf16_to_f64, written_rows, sizes_from_rows

B = os.path.join(os.path.dirname(__file__), '../build')
pairs = sys.argv[1:] or ['p1', 'p2']
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/*'))[0])
res = {}
for p in pairs:
    on_dir, off_dir = f'{B}/smoke/cache_pairs/{p}_on', f'{B}/smoke/cache_pairs/{p}_off'
    if p.endswith('_kept'):
        on_dir = f'{B}/smoke/cache_pairs/{p[:2]}_on'
    m_on, m_off = json.load(open(f'{on_dir}/meta.json')), json.load(open(f'{off_dir}/meta.json'))
    assert m_on['prompt_ids'] == m_off['prompt_ids']
    ids = m_on['prompt_ids']
    t_on = {json.loads(l)['id']: json.loads(l)['text'] for l in open(f"{B}/{m_on['prompts_file']}")}
    t_off = {json.loads(l)['id']: json.loads(l)['text'] for l in open(f"{B}/{m_off['prompts_file']}")}
    diffpos = set(); lens = set()
    for pid in ids:
        a = tok(t_on[pid], add_special_tokens=False)['input_ids']; b = tok(t_off[pid], add_special_tokens=False)['input_ids']
        lens.add((len(a), len(b)))
        diffpos |= {i for i, (x, y) in enumerate(zip(a, b)) if x != y}
    split = {json.loads(l)['id']: json.loads(l)['split'] for l in open(f'{B}/ref/prompts.jsonl')}
    tr = [i for i, pid in enumerate(ids) if split[pid] == 'train']
    dv = [i for i, pid in enumerate(ids) if split[pid] == 'dev']
    A = np.load(f'{on_dir}/eager_rec_tail.npy', mmap_mode='r'); Bc = np.load(f'{off_dir}/eager_rec_tail.npy', mmap_mode='r')
    same06 = bool((np.asarray(A[:, :7]) == np.asarray(Bc[:, :7])).all())
    out = {'token_lens': sorted(lens), 'token_diff_positions': sorted(diffpos), 'cache_rows0_6_identical': same06,
           'n_train': len(tr), 'n_dev': len(dv)}
    for name, idx in (('train', tr), ('dev', dv)):
        RX, RN = [], []
        for c in range(0, len(idx), 32):
            ii = idx[c:c + 32]
            rx, rn = written_rows(bf16_to_f64(A[ii]), bf16_to_f64(Bc[ii]))
            RX.append(rx); RN.append(rn)
        RX, RN = np.concatenate(RX), np.concatenate(RN)
        diff_rows = np.where(RX.max(0) > 0)[0]
        s = sizes_from_rows(RX, RN, diff_rows)
        s['first_diff_row'] = int(diff_rows.min()); s['n_diff_rows'] = int(len(diff_rows))
        prof = (RX ** 2).mean(0)
        s['profile_frac_row7'] = float(prof[7] / prof.sum()); s['profile_frac_rows8_10'] = float(prof[8:11].sum() / prof.sum())
        s['profile_frac_answer_row'] = float(prof[-1] / prof.sum())
        out[name] = s
    res[p] = out
    print(p, json.dumps(out, indent=1))
json.dump(res, open(os.path.join(os.path.dirname(__file__), 'vera_pairs.json'), 'w'), indent=1)

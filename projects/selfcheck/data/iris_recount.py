"""Second count of the selfcheck result, written before any claim row exists. Shares no code with the harness.
usage: iris_recount.py claims.jsonl | --selftest
Row fields used: slug, verdict (MATCH/DIFFERENT/CANNOT), settlement (post-wrong/checker-wrong/claim-unclear, DIFFERENT only), date."""
import collections, json, random, sys

def outcome(r):
    v, s = r['verdict'], r.get('settlement') or ''
    if v == 'DIFFERENT':
        if s not in ('post-wrong', 'checker-wrong', 'claim-unclear'): raise SystemExit(f"unsettled DIFFERENT: {r['slug']}")
        return {'post-wrong': 'wrong', 'checker-wrong': 'right', 'claim-unclear': 'unclear'}[s]
    return {'MATCH': 'right', 'CANNOT': 'cannot'}[v]

def verdict(right, wrong, cannot, total, lo):
    """Integer arithmetic, so 30%, 90% and 95% exactly never depend on float rounding."""
    n = right + wrong
    if 10 * cannot > 3 * total or not n: return 'UNCONFIRMED'
    if 10 * right < 9 * n: return 'REJECTED'
    return 'CONFIRMED' if 20 * right >= 19 * n and lo >= 0.9 - 1e-12 else 'AT THE LINE'

def boot(posts, reps=10000, seed=20261231):
    rng, out, P = random.Random(seed), [], list(posts.values())
    if not P: return None, None
    for _ in range(reps):
        x = rng.choices(P, k=len(P)); n = sum(p['right'] + p['wrong'] for p in x)
        if n: out.append(sum(p['right'] for p in x) / n)
    if not out: return None, None  # nothing checkable
    out.sort(); return out[int(.025 * len(out))], out[min(len(out) - 1, int(.975 * len(out)))]

def count(rows):
    posts = collections.defaultdict(collections.Counter)
    for r in rows: posts[r['slug']][outcome(r)] += 1
    c = sum(posts.values(), collections.Counter()); n = c['right'] + c['wrong']; lo, hi = boot(posts)
    return dict(posts=len(posts), claims=len(rows), **{k: c[k] for k in ('right', 'wrong', 'unclear', 'cannot')}, checkable=n,
                share=c['right'] / n if n else None, lo=lo, hi=hi, bound=c['right'] / len(rows) if rows else None, verdict=verdict(c['right'], c['wrong'], c['cannot'], len(rows), lo))

def selftest():
    mk = lambda plan: [dict(slug=f'p{i}', verdict=v, settlement=s) for i, post in enumerate(plan) for v, s in post]
    M, X, C = ('MATCH', ''), ('DIFFERENT', 'post-wrong'), ('CANNOT', '')
    a = count(mk([[M] * 6] * 30)); assert a['verdict'] == 'CONFIRMED' and a['share'] == 1 and a['lo'] == 1
    assert count(mk([[M] * 5 + [X]] * 30))['verdict'] == 'REJECTED'                        # 83.3%
    b = count(mk([[M] * 9 + [X]] * 30)); assert b['share'] == .9 and b['verdict'] == 'AT THE LINE'      # 90% exactly
    d = count(mk([[M] * 19 + [X]] * 30)); assert d['share'] == .95 and d['verdict'] == 'CONFIRMED'     # 95% exactly, no spread
    e = count(mk([[M] * 6] * 43 + [[X] * 6] * 2)); assert e['share'] > .95 and e['lo'] < .9 and e['verdict'] == 'AT THE LINE'  # clustered
    f = count(mk([[M] * 7 + [C] * 3] * 30)); assert f['cannot'] == 90 and f['verdict'] == 'CONFIRMED'   # 30% exactly
    g = count(mk([[M] * 7 + [C] * 3] * 29 + [[M] * 6 + [C] * 4])); assert g['verdict'] == 'UNCONFIRMED' # just over 30%
    h = count(mk([[M] * 4 + [('DIFFERENT', 'checker-wrong'), ('DIFFERENT', 'claim-unclear')]] * 30)); assert (h['right'], h['unclear'], h['checkable']) == (150, 30, 150) and abs(h['bound'] - 150 / 180) < 1e-12
    try: count(mk([[('DIFFERENT', '')]]))
    except SystemExit: pass
    else: raise AssertionError('an unsettled DIFFERENT was counted')
    for x in ([], mk([[C] * 6]), mk([[('DIFFERENT', 'claim-unclear')] * 6])):  # nothing checkable
        z = count(x); assert (z['checkable'], z['share'], z['lo'], z['hi'], z['verdict']) == (0, None, None, None, 'UNCONFIRMED')
    print('selftest ok: 12 cases')

if __name__ == '__main__':
    if sys.argv[1:] == ['--selftest']: selftest()
    else:
        rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]; same = {'address-cue', 'address-cue-interleaved', 'frozen-attention'}
        print('all', json.dumps(count(rows))); print('without the 3 codex-built posts', json.dumps(count([r for r in rows if r['slug'] not in same])))
        if all('draw_index' in r for r in rows): print('without control overlap (54, 59)', json.dumps(count([r for r in rows if r['draw_index'] not in (54, 59)]))); print('without the disclosed claim 1', json.dumps(count([r for r in rows if r['draw_index'] != 1])))
        late = {'address-cue', 'address-cue-interleaved', 'repair-to-zero', 'frozen-attention'}  # first commit on main after #4120
        print('live before the content gate', json.dumps(count([r for r in rows if r['slug'] not in late]))); print('live after it', json.dumps(count([r for r in rows if r['slug'] in late])))

# Vera (skeptic): Step 1 / rule 4 AGREEMENT between codebase A (a kaudit JSON) and codebase B (my vera_audit.py JSON).
# Frozen test (PREREG.md 'Step 1'): |S8_A - S8_B| <= 0.05 AND |R8_A - R8_B| <= 0.05 (same 50 draws) AND the two
# top-8 sets are equal (or each set's test S read in the other codebase is within 0.05).
# Usage: python vera_cmp.py A_KAUDIT.json B_AUDIT.json [more pairs ...]
import json, sys, statistics as st
import numpy as np

def strict(lp, lu):
    lp, lu = np.array(lp), np.array(lu); return float(np.mean((lp > 0) & (lu < 0)))

def cmp(ap, bp):
    A = json.load(open(ap)); B = json.load(open(bp)); tc = A['test_cut']
    keys = sorted(k for k in tc if k.startswith('rand8_'))
    assert len(keys) == 50 and len(B['per_draw_box']) == 50
    # B's per_draw_box were cut on the draws stored in the kaudit B was given; check they equal A's draws
    Bk = json.load(open(B['kaudit']))['test_cut']
    same_draws = all(sorted(Bk[k]['heads']) == sorted(tc[k]['heads']) for k in keys)
    a_draw = [tc[k]['strict32'] for k in keys]; b_draw = B['per_draw_box']
    luA = np.array(A['test_base']['lo_unprobed32'])
    # recompute A's strict from its own lo32 rows (no trust in stored strict32)
    a_draw_re = [strict(tc[k]['lo32'], luA) for k in keys]
    a8 = tc['greedy_T1_k8']; s8A = strict(a8['lo32'], luA)
    R8A, R8B = st.median(a_draw_re), st.median(b_draw)
    setA, setB = sorted(a8['heads']), sorted(B['picks_mine'])
    sets_equal = setA == setB
    cross_B_reads_A = B.get('S8_boxset_mycode')  # only meaningful when B was given A's kaudit
    # per-prompt lo agreement on shared cells
    d = []
    for k in keys:
        if k in B['lo_p']:
            d.append(np.abs(np.array(B['lo_p'][k]) - np.array(tc[k]['lo32'])))
    d = np.concatenate(d) if d else np.array([np.nan])
    near0 = float(np.mean([np.mean(np.abs(np.array(tc[k]['lo32'])) < 0.05) for k in keys]))
    flips = int(sum(int(np.sum((np.array(B['lo_p'][k]) > 0) != (np.array(tc[k]['lo32']) > 0))) for k in keys if k in B['lo_p']))
    agree = abs(s8A - B['S8_mine']) <= 0.05 and abs(R8A - R8B) <= 0.05 and (sets_equal or (cross_B_reads_A is not None and abs(cross_B_reads_A - s8A) <= 0.05))
    return {'A': ap, 'B': bp, 'same_draws': same_draws, 'S0_A': strict(A['test_base']['lo_probed32'], luA), 'S0_B': B['S0'],
            'S8_A': s8A, 'S8_A_stored': a8['strict32'], 'S8_B': B['S8_mine'], 'R8_A': R8A, 'R8_A_stored': st.median(a_draw), 'R8_B': R8B,
            'set_A': setA, 'set_B': setB, 'sets_equal': sets_equal, 'B_reads_A_set': cross_B_reads_A,
            'median_abs_draw_diff': float(np.median(np.abs(np.array(a_draw_re) - np.array(b_draw)))),
            'max_abs_draw_diff': float(np.max(np.abs(np.array(a_draw_re) - np.array(b_draw)))),
            'draws_within_5pts': int(sum(abs(x - y) <= 0.05 for x, y in zip(a_draw_re, b_draw))),
            'lo_abs_diff_median': float(np.nanmedian(d)), 'lo_abs_diff_max': float(np.nanmax(d)), 'sign_flips_over_50x128': flips,
            'near0_share_A': near0, 'AGREEMENT': bool(agree)}

if __name__ == '__main__':
    a = sys.argv[1:]
    for i in range(0, len(a), 2):
        print(json.dumps(cmp(a[i], a[i + 1])))

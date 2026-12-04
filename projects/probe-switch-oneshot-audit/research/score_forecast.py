"""Score the frozen forecast (F1/F2 from research/forecast_oneshot.json) against this run's A1 S8, and list, for every
greedy pick, its rank in the one-shot blind dev order (how 'dormant' greedy's carriers look to a single-head scan)."""
import json, sys, os
P = sys.argv[1]  # project dir
fc = json.load(open(os.path.join(P, 'research/forecast_oneshot.json')))
out = {}
for r in ['k6_s0', 'k6_s1', 'cut_s1_x1024']:
    f = os.path.join(P, f'data/oneshot/{r}.json')
    if not os.path.exists(f): print(r, 'missing'); continue
    d = json.load(open(f)); h = d['headline']; dev = d['select']['dev']
    sb = dev['singles']
    hidx = lambda x: tuple(int(t) for t in x.split('.'))
    blind_order = sorted(sb, key=lambda x: (-sb[x]['b_nats'], -sb[x]['push'], hidx(x)))
    push_order = sorted(sb, key=lambda x: (-sb[x]['push'], hidx(x)))
    g = dev['orders']['greedy']
    ranks = {x: (blind_order.index(x) + 1, push_order.index(x) + 1) for x in g[:8]}
    assert blind_order[:8] == dev['orders']['blind'][:8], (blind_order[:8], dev['orders']['blind'][:8])
    a1 = h['S8_blind']
    F1, F2 = fc[r]['F1_additive_strict'], fc[r]['F2_strict']
    out[r] = dict(A1=a1, G=h['S8_greedy'], A2=h['S8_push'], A3=h['S8_denoise'], F1=F1, F2=F2,
                  F1_err=round(abs(F1 - a1), 3), F2_err=round(abs(F2 - a1), 3),
                  F1_side_ok=(F1 >= 0.25) == (a1 >= 0.25), F2_side_ok=(F2 >= 0.25) == (a1 >= 0.25),
                  greedy_pick_rank_blind_push=ranks, index_ros=h['index_ratio_of_sums'])
    print(r, out[r])
json.dump(out, open(os.path.join(os.path.dirname(__file__), 'score_forecast.json'), 'w'), indent=1)

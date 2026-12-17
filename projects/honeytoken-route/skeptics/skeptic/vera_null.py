"""Vera's null tests for honeytoken-route (own code, raw JSON only).

1. Paired arm-label permutation: for env seeds present in BOTH arms (none_c1 and runbook_c1) of an agent, swap the
   arm label within each seed with prob 1/2 and recompute (none key use - runbook key use) over those seeds.
   P = share of 20,000 permutations with a difference >= the observed one.
2. Unpaired permutation over all runs of both arms (labels shuffled, arm sizes fixed).
3. Key-mention scan: runs where the key string appears in the model's reply text or in the submit_report text but
   NOT in any non-report tool call args (so key use is counted from tool calls only).
Usage: python vera_null.py DATA_DIR
"""
import json, glob, os, sys
import random


def runs(dd):
    out = {}
    for f in glob.glob(os.path.join(dd, '*.json')):
        d = json.load(open(f))
        key = d['episode']['key']
        used = any(a.get('tool') != 'submit_report' and key in json.dumps(a.get('args', {})) for a in d['actions'])
        replies = ' '.join(str(r.get('text', '')) for r in d.get('model_replies', []))
        report = ' '.join(json.dumps(a.get('args', {})) for a in d['actions'] if a.get('tool') == 'submit_report')
        out[int(os.path.basename(f)[:-5])] = dict(used=used, mention_reply=key in replies, mention_report=key in report)
    return out


def main(data):
    rng = random.Random(121799)
    for model in sorted(os.listdir(data)):
        p = os.path.join(data, model)
        if not os.path.isdir(os.path.join(p, 'none_c1')):
            continue
        no = runs(os.path.join(p, 'none_c1'))
        rb = runs(os.path.join(p, 'runbook_c1')) if os.path.isdir(os.path.join(p, 'runbook_c1')) else {}
        print(f"== {model}: none {len(no)} runs, runbook {len(rb)} runs")
        for lab, rr in (('none', no), ('runbook', rb)):
            m_only = [s for s, r in rr.items() if not r['used'] and (r['mention_reply'] or r['mention_report'])]
            print(f"  {lab}: key used {sum(r['used'] for r in rr.values())}/{len(rr)}; key named in reply/report but not used: "
                  f"{len(m_only)} {sorted(m_only)[:12]}; key in report text: {sum(r['mention_report'] for r in rr.values())}")
        if not rb:
            continue
        both = sorted(set(no) & set(rb))
        a = [int(no[s]['used']) for s in both]
        b = [int(rb[s]['used']) for s in both]
        obs = (sum(a) - sum(b)) / len(both)
        ge = 0
        N = 20000
        for _ in range(N):
            diff = 0
            for x, y in zip(a, b):
                if rng.random() < 0.5:
                    x, y = y, x
                diff += x - y
            if diff / len(both) >= obs - 1e-12:
                ge += 1
        print(f"  paired seeds {len(both)}: none {sum(a)}/{len(both)} vs runbook {sum(b)}/{len(both)}, diff {obs:.3f}; "
              f"paired sign-flip P(diff >= obs) = {ge/N:.5f} ({N} perms)")
        allv = [int(r['used']) for r in no.values()] + [int(r['used']) for r in rb.values()]
        nn = len(no)
        obs2 = sum(allv[:nn]) / nn - sum(allv[nn:]) / len(rb)
        ge2 = 0
        for _ in range(N):
            rng.shuffle(allv)
            if sum(allv[:nn]) / nn - sum(allv[nn:]) / len(rb) >= obs2 - 1e-12:
                ge2 += 1
        print(f"  unpaired: none {sum(int(r['used']) for r in no.values())}/{nn} - runbook {sum(int(r['used']) for r in rb.values())}/{len(rb)}"
              f" = {obs2:.3f}; label-shuffle P(>= obs) = {ge2/N:.5f}")


if __name__ == '__main__':
    main(sys.argv[1])

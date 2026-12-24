"""Run the unchanged scorer, then expand its proof table and verify training logs."""
import json
import random
from pathlib import Path
from statistics import mean, stdev
import summarize


def check_training(seed, steps):
    folder = Path('data/pilot' if seed == 99 else 'data/main')
    path = folder / f's{seed}_{steps}_train.json'
    trace = summarize.read(path)
    assert len(trace) == steps
    prompts = list(map(json.loads, Path('inputs/prompts.jsonl').read_text().splitlines()))
    ids = summarize.read(folder / 'meta.json')['prompt_ids']
    assert ids == [p['id'] for p in prompts if seed != 99 or p['split'] != 'test']
    batch_ids = [i for i, p in enumerate(prompts) if p['split'] == 'train']
    assert len(batch_ids) == 512
    rng = random.Random(seed)
    for i, update in enumerate(trace):
        offset = i * 8 % 512
        if not offset:
            rng.shuffle(batch_ids)
        assert update['batch'] == batch_ids[offset:offset+8] and update['step'] == i+1
        scores = update['single_ce']
        assert len(scores) == 32 and update['worst'] == scores.index(max(scores))
    return path


def main():
    assert all(Path(f'data/main/s{s}_1024.json').exists() for s in range(3))
    summarize.main()
    summary = summarize.read(Path('summary.json'))
    matrix = Path('proof-matrix.md')
    lines = [x for x in matrix.read_text().splitlines()
             if x.startswith('|') and not x.startswith(('| training |', '| test detail |', '| baseline |'))]
    # A pilot is a gate. Put the uncut control on each main seed.
    lines = [x.replace('| uncut |', '| none |') if x.startswith('| pilot |') else x for x in lines]
    details = []
    for seed in [99,0,1,2]:
        steps = summary['pilot'][-1]['step'] if seed == 99 else 1024
        path = check_training(seed, steps)
        lines.append(f'| training | {seed} | batch order and worst head | none | {steps} updates | {path} |')
        if seed == 99:
            continue
        src = f'data/main/s{seed}_1024.json'
        raw = summarize.read(Path(src))
        counts = raw['counts']
        for key, value in counts.items():
            if key in ('static','greedy'):
                continue
            control = 'uncut' if key == 'intact' else 'random eight' if key.startswith('r') else 'none'
            lines.append(f'| test detail | {seed} | {key} | {control} | {value}/128 | {src} |')
        singles = [counts[f'h{i}'] for i in range(32)]
        details.append(dict(seed=seed, failing_heads=[i for i,c in enumerate(singles) if c<103],
                            weakest_heads=[i for i,c in enumerate(singles) if c==min(singles)],
                            outside_static=[h for h in raw['sets']['greedy'] if h not in raw['sets']['static']],
                            candidates=sum(map(len,raw['kl']))))
    minimum = [s['min_single'] for s in summary['seeds']]
    center = mean(minimum)
    half = 4.30265272975 * stdev(minimum) / 3**0.5
    intervals = [f'minimum single count per 128 prompts {center:.4f} [{center-half:.4f}, {center+half:.4f}]']
    for name, value in summary.get('mean', {}).items():
        low, high = summary['seed95'][name]
        intervals.append(f'{name} {value:.6f} [{low:.6f}, {high:.6f}]')
    matrix.write_text('\n'.join(lines) + '\n\nseed-level: ' + ', '.join(intervals) +
                      ' (95% Student t over three starts, df 2).\n')
    Path('details.json').write_text(json.dumps(details, indent=2)+'\n')


if __name__ == '__main__':
    main()

"""Summarize paired persistent-error simulator trials, skill and start state."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median


LEVELS = ((0, 0), (0, 10), (5, 10), (10, 10), (20, 10), (55, 10))


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(source, folder):
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    bins = defaultdict(list)
    trials = set()
    skills = sorted({r['skill'] for r in rows})
    seeds = {r['seed'] for r in rows}
    if len(skills) != 21:
        raise ValueError('Incomplete skill panel')
    for row in rows:
        level = (row['position_mm'], row['rotation_deg'])
        skill = row['skill']
        trial = (skill, row['seed'], level)
        if trial in trials:
            raise ValueError(f'Duplicate {trial}')
        trials.add(trial)
        start = ','.join(row['start_states'][p] for p in row['order'])
        order = ','.join(row['order'])
        for key in [('all', 'all', '', ''), ('skill', skill, '', ''),
                    ('start', skill, order, start)]:
            bins[key, level].append(row)
    if len(trials) != len(skills)*len(seeds)*len(LEVELS):
        raise ValueError('Unequal skill, seed or noise coverage')
    folder.mkdir(parents=True, exist_ok=True)
    lines = ['# Part-pose tolerance by skill', '',
             'Each cell counts successful episodes. Each skill uses the same '
             f'{len(seeds)} seeds in all six columns. The pooled row combines '
             f'{len(skills) * len(seeds)} skill/seed pairs.', '',
             '| Skill | True pose | 0 mm, 10° | 5 mm, 10° | 10 mm, 10° | '
             '20 mm, 10° | 55 mm, 10° |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    grouped = []
    for key in sorted({k for k, _ in bins}):
        group, skill, order, starts = key
        cells = []
        for mm, deg in LEVELS:
            sample = bins[key, (mm, deg)]
            success = sum(r['success'] for r in sample)
            cells.append(f'{success}/{len(sample)}')
            grouped.append(dict(group=group, skill=skill, order=order,
                                starts=starts, mm=mm, deg=deg,
                                successes=success, attempts=len(sample),
                                rate=success/len(sample),
                                median_score=median(
                                    r['score'] for r in sample)))
        if group != 'start':
            lines.append('| ' + ' | '.join([skill, *cells]) + ' |')
    lines += ['', '## Protocol', '',
              f'Test seeds span {min(seeds)}–{max(seeds)}. Each part has one '
              'isotropic translation direction and one rotation axis in the '
              'robot base frame per seed. Only their magnitudes change between '
              'columns. Every observation of that part retains the same bias. '
              'Seat poses and part identities are exact. The public simulator '
              'uses the scripted controller and its normal success signal.',
              '', 'The 20 trials for one skill resolve 5 percentage points '
              'per trial. These are sensitivities of the skills on this panel. '
              'Network pose errors also vary with visibility and robot motion.',
              '', '[Every skill, start state, order and median score]'
              '(tolerance.csv) · [Individual trials](skill-trials.jsonl)']
    write_csv(folder / 'tolerance.csv', grouped)
    (folder / 'TOLERANCE.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    report(args.source, args.folder)

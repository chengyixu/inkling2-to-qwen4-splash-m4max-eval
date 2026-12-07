"""Summarize the saved runs. Rates use server tokens and per-request timings."""
import json
from pathlib import Path
from statistics import median
import sys


def describe(rows, field):
    values = [field(row) for row in rows]
    if any(v is None for v in values):
        return 'n/a'
    return f'{min(values):.2f}/{median(values):.2f}/{max(values):.2f}'


if __name__ == '__main__':
    print('Rates and latency are minimum/median/maximum across trials.\n')
    print('| Engine | Workload | Correct | Decode tok/s | Output tok/s end to end | First visible s | Wall s | Draft accepted/proposed |')
    print('|---|---|---|---|---|---|---|---|')
    for path in sorted(Path(sys.argv[1]).glob('*.json')):
        run = json.loads(path.read_text()); rows = run['trials']
        for group in dict.fromkeys(r['cache'] for r in rows):
            batch = [r for r in rows if r['cache'] == group]
            correct = sum(r['correct'] for r in batch)
            accepted = sum(r['timings'].get('draft_n_accepted',0) for r in batch)
            proposed = sum(r['timings'].get('draft_n',0) for r in batch)
            metrics = [describe(batch, lambda r: r['timings'].get('predicted_per_second')),
                       *(describe(batch, lambda r: r[key]) for key in ('full_request_output_tps','first_visible_s','wall_s'))]
            print('|', ' | '.join([run['variant'], group, f'{correct}/{len(batch)}', *metrics, f'{accepted}/{proposed}' if proposed else '—']), '|')
        if run.get('error'):
            print(f"\n{run['variant']} stopped early. {run['error']}\n")

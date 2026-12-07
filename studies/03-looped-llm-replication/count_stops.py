"""Count verified correct stops in public, pinned Qwen4 replication traces."""
import concurrent.futures
import json
import subprocess


REPO = 'bojieli/looped-qwen-controlled'
COMMIT = 'e28a3d73fcaf0c5c0a94f09ac56cdfb02c8aecfc'
SUITES = {'livecodebench_v6': 60, 'aime_2024': 30, 'aime_2025': 30}
ARMS = ('stock_t1', 'v41_t3')
CAP = 4096


def count_run(job):
    suite, arm, repeat = job
    path = f'runs/q4_recheck/{arm}_r{repeat}/{suite}.jsonl'
    data = subprocess.check_output(['gh', 'api', f'repos/{REPO}/contents/{path}?ref={COMMIT}',
                                    '-H', 'Accept: application/vnd.github.raw+json'])
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    assert len(rows) == SUITES[suite] and len({row['i'] for row in rows}) == len(rows)
    assert all(type(row['passed']) is bool and type(row['tokens']) is int for row in rows)
    stops = [row for row in rows if row['finish'] == 'stop']
    within = [row for row in stops if row['tokens'] <= CAP]
    return dict(suite=suite, arm=arm, repeat=repeat, count=len(rows), full_pass=sum(row['passed'] for row in rows),
                stops_within_cap=len(within), passed_within_cap=sum(row['passed'] for row in within),
                passed_within_cap_ids=[row.get('question_id', row['i']) for row in within if row['passed']])


if __name__ == '__main__':
    jobs = [(suite, arm, r) for suite in SUITES for arm in ARMS for r in range(3)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        counts = list(executor.map(count_run, jobs))
    print(json.dumps(dict(commit=COMMIT, repo=REPO, cap=CAP, runs=counts), indent=2))

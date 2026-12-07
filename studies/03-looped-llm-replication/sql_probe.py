"""Compare direct and low-effort answers on an authenticated loopback model."""
import argparse
import datetime
import json
from pathlib import Path
import re
import sqlite3
import time
import urllib.request
import uuid


CASES = [
    ('latest', 'events(account TEXT, ts INTEGER, seq INTEGER, amount INTEGER)',
     'Return account and amount from its latest event. Order latest by ts, then seq, both descending. Sort the result by account.',
     [('b', 9, 2, 4), ('a', 8, 1, 21), ('a', 9, 1, 17), ('b', 9, 1, 25), ('b', 8, 3, 5)],
     [('a', 17), ('b', 4)]),
    ('sessions', 'visits(person TEXT, minute INTEGER)',
     'Count sessions per person. A gap strictly greater than 30 minutes from the preceding visit starts a new session. Return person and session count sorted by person.',
     [('a', 61), ('b', 0), ('a', 0), ('b', 100), ('a', 30), ('a', 61), ('b', 15), ('b', 131)],
     [('a', 2), ('b', 3)]),
    ('ties', 'sales(shop TEXT, sku TEXT, qty INTEGER)',
     'Sum qty per shop and sku. Return every sku tied for the largest total within its shop. Output shop, sku, total, sorted by shop and sku.',
     [('u', 'x', 6), ('v', 'y', 2), ('u', 'w', 10), ('u', 'x', 4), ('u', 'z', 8), ('v', 'z', 3)],
     [('u', 'w', 10), ('u', 'x', 10), ('v', 'z', 3)]),
]


def grade(sql, case):
    _, schema, _, rows, expected = case
    block = re.fullmatch(r'```(?:sqlite|sql)?\s*\n(.*?)\n```', sql.strip(), re.I | re.S)
    query = block.group(1).strip() if block else sql.strip()
    if not re.match(r'(select|with)\b', query, re.I):
        return {'passed': False, 'error': 'Expected a single SELECT or WITH statement.'}
    db = sqlite3.connect(':memory:')
    try:
        db.execute('create table ' + schema)
        table = schema.split('(')[0]
        markers = ','.join('?' for _ in rows[0])
        # A second disjoint copy of the input has different group keys.
        duplicate = [('zz' + row[0], *row[1:]) for row in rows]
        db.executemany(f'insert into {table} values ({markers})', rows + duplicate)
        db.execute('pragma query_only=on')
        allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
        db.set_authorizer(lambda op, *_: sqlite3.SQLITE_OK if op in allowed else sqlite3.SQLITE_DENY)
        deadline = time.monotonic() + 1
        db.set_progress_handler(lambda: int(time.monotonic() > deadline), 500)
        want = expected + [('zz' + row[0], *row[1:]) for row in expected]
        actual = db.execute(query).fetchmany(len(want) + 1)
        return {'passed': actual == want, 'rows': actual}
    except sqlite3.Error as exc:
        return {'passed': False, 'error': str(exc)}
    finally:
        db.close()


def request(args, headers, messages, effort):
    body = dict(model=args.model, messages=messages, temperature=0, reasoning_effort=effort,
                max_tokens=4096, stream=True, stream_options={'include_usage': True})
    req = urllib.request.Request(f'http://127.0.0.1:{args.port}/v1/chat/completions',
                                 json.dumps(body).encode(), headers=headers)
    start = time.monotonic()
    answer, first_visible, usage, timings, stop = [], None, {}, {}, None
    with urllib.request.urlopen(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b'data:'):
                continue
            payload = line[5:].strip()
            if payload == b'[DONE]':
                break
            event = json.loads(payload)
            if event.get('error'):
                raise RuntimeError(event['error'])
            usage.update(event.get('usage') or {})
            timings.update(event.get('timings') or {})
            for choice in event.get('choices') or []:
                stop = choice.get('finish_reason') or stop
                content = choice.get('delta', {}).get('content') or ''
                if content:
                    if first_visible is None:
                        first_visible = time.monotonic() - start
                    answer.append(content)
    wall = time.monotonic() - start
    tokens = usage.get('completion_tokens')
    return dict(sql=''.join(answer), finish_reason=stop, usage=usage, timings=timings,
                wall_s=round(wall, 3), first_visible_s=round(first_visible, 3) if first_visible is not None else None,
                full_request_tps=round(tokens / wall, 2) if tokens is not None else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--port', type=int, default=7871)
    parser.add_argument('--model', default='inkling-mini-uncensored')
    parser.add_argument('--direct-effort', default='none')
    parser.add_argument('--matched-rounds', type=int, default=0,
                        help='Repeat each task using neutral prefix markers and counterbalance effort order.')
    parser.add_argument('--key-file', type=Path, default=Path(__file__).resolve().parents[2] / 'deployment-state/api-key')
    args = parser.parse_args()
    headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + args.key_file.read_text().strip()}
    stamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with args.output.open('x') as out:
        cases = CASES * (args.matched_rounds or 1)
        for index, case in enumerate(cases):
            name, schema, instruction, _, _ = case
            efforts = [args.direct_effort, 'low']
            for effort in (reversed(efforts) if index % 2 else efforts):
                # A neutral leading marker isolates the prefix. The replay is byte-identical.
                marker = uuid.uuid4().hex if args.matched_rounds else f'{stamp} {name} {effort}'
                prompt = f'Case {marker}. Write one SQLite SELECT statement and no explanation.\nSchema: {schema}\n{instruction}'
                messages = [{'role': 'user', 'content': prompt}]
                for phase in ('first', 'repeat'):
                    result = request(args, headers, messages, effort)
                    result.update(case=name, effort=effort, phase=phase, model=args.model,
                                  round=index // len(CASES) + 1, run_utc=stamp, prompt=prompt,
                                  grade=grade(result['sql'], case))
                    out.write(json.dumps(result) + '\n')
                    out.flush()
                    print(name, effort, phase, result['grade']['passed'], result['wall_s'], flush=True)


if __name__ == '__main__':
    main()

"""Replay failed first-attempt SQL with feedback and grade on an unseen fixture."""
import argparse
import json
from pathlib import Path

from sql_probe import CASES, grade, request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--port', type=int, default=7871)
    parser.add_argument('--model', default='inkling-mini-uncensored')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + (root / 'deployment-state/api-key').read_text().strip()}
    source = [json.loads(line) for line in args.source.read_text().splitlines()]
    case = next(case for case in CASES if case[0] == 'sessions')
    fresh_case = (*case[:3], [('m', 10), ('m', 11), ('m', 40), ('m', 71), ('n', 1), ('p', 0), ('p', 32), ('p', 70)],
                  [('m', 2), ('n', 1), ('p', 3)])
    with args.output.open('x') as out:
        for row in source:
            if row['phase'] != 'first' or row['effort'] != 'none' or row['grade']['passed']:
                continue
            if row['case'] != case[0]:
                raise ValueError('This follow-up fixture grades only the session-counting task.')
            feedback = ('Your query failed a SQLite fixture. For person a, visits at minutes 0, 30, 61, 61 '
                        'should produce 2 sessions. Your query returned 4. Correct the query for all inputs. '
                        'Return only the SQL.')
            messages = [{'role': 'user', 'content': row['prompt']}, {'role': 'assistant', 'content': row['sql']},
                        {'role': 'user', 'content': feedback}]
            result = request(args, headers, messages, 'low')
            result.update(round=row['round'], case=row['case'], effort='low', model=args.model,
                          messages=messages, first_wall_s=row['wall_s'], grade=grade(result['sql'], case),
                          unseen_grade=grade(result['sql'], fresh_case))
            out.write(json.dumps(result) + '\n')
            out.flush()
            print(row['round'], result['grade']['passed'], result['unseen_grade']['passed'], result['wall_s'], flush=True)


if __name__ == '__main__':
    main()

"""Exercise the single-model serving command and verify actual API behavior."""
import argparse
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import time
from urllib.request import Request, urlopen

from verify_runtime import verify

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from deployment_profiles import command, profiles


def qualify(context, out):
    profile = profiles()['uncensored']
    args = command(profile)
    args[args.index('--port') + 1] = '18799'
    args[args.index('-c') + 1] = str(context)
    url = 'http://127.0.0.1:18799'
    key = profile.credential_file.read_text().strip()
    out.mkdir(parents=True, exist_ok=True)
    receipt = {'context': context, 'command': args}
    with (out/'normal.log').open('w') as log:
        proc = subprocess.Popen(args, stdout=log, stderr=log)
        try:
            for _ in range(180):
                if proc.poll() is not None: raise RuntimeError('Server exited during load')
                try:
                    if json.load(urlopen(url+'/health',timeout=1)).get('status') == 'ok': break
                except OSError: pass
                time.sleep(1)
            else: raise RuntimeError('Server failed to become ready')
            receipt['smoke'] = verify(url, profile.api_id, key)
            headers = {'Authorization':'Bearer '+key,'Content-Type':'application/json'}
            props = json.load(urlopen(Request(url+'/props', headers=headers)))
            receipt['slot_context'] = props.get('default_generation_settings',{}).get('n_ctx')
            if receipt['slot_context'] != context: raise ValueError(f'Effective context {receipt["slot_context"]}')
            for effort in ('none','low'):
                body={'model':profile.api_id,'messages':[{'role':'user','content':'What is 17 times 23? Answer with the number only.'}],'max_tokens':768,'temperature':0,'reasoning_effort':effort}
                reply=json.load(urlopen(Request(url+'/v1/chat/completions',json.dumps(body).encode(),headers),timeout=150))
                m=reply['choices'][0]['message']; reason=len(m.get('reasoning_content') or '')
                receipt[effort]={'answer':m['content'],'reasoning_chars':reason,'usage':reply.get('usage')}
                if '391' not in str(m['content']) or (effort=='none' and reason):raise ValueError(f'Wrong {effort} response')
            receipt['sql'] = []
            with sqlite3.connect(':memory:', isolation_level=None) as db:
                db.execute('create table sales(team text, amount integer)')
                db.executemany('insert into sales values (?, ?)', [('oak',7),('pine',11),('oak',19),('elm',3)])
                db.execute('pragma query_only=on')
                db.set_authorizer(lambda action, *rest: sqlite3.SQLITE_OK if action in (sqlite3.SQLITE_READ, sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION) else sqlite3.SQLITE_DENY)
                db.set_progress_handler(lambda: 1, 100000)
                for threshold in (2,10,24):
                    question = f'SQLite table sales(team TEXT, amount INTEGER). Return team and its total amount for teams with totals greater than {threshold}, in descending total order. Output only the SELECT statement.'
                    body = {'model':profile.api_id,'messages':[{'role':'user','content':question}], 'max_tokens':200,'temperature':0}
                    start = time.monotonic()
                    reply=json.load(urlopen(Request(url+'/v1/chat/completions',json.dumps(body).encode(),headers),timeout=90))
                    sql=reply['choices'][0]['message']['content'].strip()
                    if sql.startswith('```') and sql.endswith('```'):sql='\n'.join(sql.splitlines()[1:-1])
                    rows=db.execute(sql).fetchmany(8)
                    expected=[r for r in [('oak',26),('pine',11),('elm',3)] if r[1]>threshold]
                    receipt['sql'].append({'threshold':threshold,'correct':rows==expected,'sql':sql,'usage':reply.get('usage'),'timings':reply.get('timings'),'wall_s':time.monotonic()-start})
                if not all(row['correct'] for row in receipt['sql']):raise ValueError('SQL result mismatch')
            if 'state size mismatch' in (out/'normal.log').read_text():
                raise RuntimeError('DSpark probe received an incorrectly sized state vector')
            receipt['pass'] = True
        except Exception as exc:
            receipt['error'] = str(exc)
            receipt['pass'] = False
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
            (out/'normal.json').write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt,indent=2),flush=True)
    return receipt['pass']


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--ctx',type=int,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();sys.exit(0 if qualify(a.ctx,a.out) else 1)

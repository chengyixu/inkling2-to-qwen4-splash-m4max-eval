"""Compare one pinned Inkling GGUF across Metal serving configurations on this Mac."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
CANDIDATE = ROOT.parents[1] / 'candidates/inkling-mini-atomic-q4'
TARGET = CANDIDATE / 'Inkling-2-Mini-Uncensored-AD-Q4_K.gguf'
DRAFT = ROOT / 'runtime/draft/dspark-Inkling-2-Mini-Q8_0.gguf'
MAIN = 'b12608'
MIX = 'dspark-metal/bin'
VARIANTS = {
    'plain': (MAIN, []),
    'ngram': (MAIN, ['--spec-type', 'ngram-simple']),
    'dspark-control': (MIX, []),
    'dspark3': (MIX, ['-md', str(DRAFT), '--spec-type', 'draft-dspark', '--spec-draft-n-max', '3', '-ngld', '99']),
    'dspark5': (MIX, ['-md', str(DRAFT), '--spec-type', 'draft-dspark', '--spec-draft-n-max', '5', '-ngld', '99']),
}
VARIANTS['hybrid'] = (MIX, ['-md', str(DRAFT), '--spec-type', 'ngram-simple,draft-dspark',
                           '--spec-draft-n-max', '3', '-ngld', '99'])


def ask(endpoint, messages, use_cache, max_tokens, *, key=None):
    body = {'model': 'inkling-mini-uncensored', 'messages': messages, 'temperature': 0,
            'seed': 42, 'max_tokens': max_tokens, 'stream': True, 'cache_prompt': use_cache,
            'stream_options': {'include_usage': True}, 'timings_per_token': True}
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    req = Request(endpoint + '/v1/chat/completions', json.dumps(body).encode(), headers)
    start = time.monotonic()
    text = ''
    first = None
    timings, usage = {}, {}
    finish = None
    with urlopen(req, timeout=240) as stream:
        for line in stream:
            if not line.startswith(b'data: ') or line.strip() == b'data: [DONE]':
                continue
            event = json.loads(line[6:])
            if event.get('error'):
                raise RuntimeError(event['error'])
            usage = event.get('usage') or usage
            timings = event.get('timings') or timings
            for choice in event.get('choices', []):
                part = choice['delta'].get('content') or ''
                if part and first is None:
                    first = time.monotonic() - start
                text += part
                finish = choice.get('finish_reason') or finish
    elapsed = time.monotonic() - start
    return {'text': text, 'wall_s': elapsed, 'first_visible_s': first, 'usage': usage, 'timings': timings,
            'full_request_output_tps': usage['completion_tokens'] / elapsed, 'finish': finish}


def run(name, out, ctx):
    build, extra = VARIANTS[name]
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    endpoint = f'http://127.0.0.1:{port}'
    args = [str(ROOT/'runtime'/build/'llama-server'), '-m', str(TARGET), '--alias', 'inkling-mini-uncensored',
            '--host', '127.0.0.1', '--port', str(port), '-c', str(ctx), '-np', '1', '-ngl', '99',
            '--reasoning', 'off', '--jinja', '--chat-template-file', str(ROOT/'inkling-chat.jinja'),
            '-fa', 'on', *extra]
    record = {
        'variant': name, 'argv': args, 'trials': [], 'context_tokens': ctx,
        'binary_version': subprocess.run([args[0], '--version'], capture_output=True, text=True).stderr.strip(),
        'hardware': subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip(),
        'power': subprocess.check_output(['pmset', '-g', 'batt'], text=True).splitlines()[0],
        'target_revision': '8da1bfa3bfd1a7c5f2533f4b758f2400047d980c',
        'test_time_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }
    if build == MIX:
        git = ['git', '-C', str(ROOT / 'runtime/llama-dspark-src')]
        record['engine_commit'] = subprocess.check_output([*git, 'rev-parse', 'HEAD'], text=True).strip()
        record['engine_status'] = subprocess.check_output([*git, 'status', '--porcelain'], text=True).strip()
    output = out / (name + '.json')
    def save():
        temp = output.with_suffix('.tmp'); temp.write_text(json.dumps(record, indent=2)); temp.replace(output)
    with (out / (name + '.log')).open('w') as log:
        started = time.monotonic()
        proc = subprocess.Popen(args, stdout=log, stderr=log)
        try:
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError('server exited during load')
                try:
                    with urlopen(endpoint + '/health', timeout=2) as response:
                        if json.load(response).get('status') == 'ok': break
                except OSError: pass
                time.sleep(1)
            else: raise TimeoutError('load timed out')
            record['load_s'] = time.monotonic() - started
            record['template_effort'] = {}
            for effort, expected in [(None, '0'), ('none', '0'), ('low', '0.2'), ('high', '0.9')]:
                payload = {'messages': [{'role': 'user', 'content': 'hi'}]}
                if effort:
                    payload['reasoning_effort'] = effort
                req = Request(endpoint + '/apply-template', json.dumps(payload).encode(), {'Content-Type':'application/json'})
                prompt = json.load(urlopen(req, timeout=10))['prompt']
                if f'Thinking effort level: {expected}<|end_message|>' not in prompt:
                    raise RuntimeError(f'Unexpected rendered effort for {effort}: {prompt}')
                record['template_effort'][effort or 'default'] = expected
            for trial in range(3):
                # Distinct prefixes for fresh trials. Warm turns reuse the prefix and ask a different question.
                rows = [[f'part-{trial}-{i:03d}', (i * 17 + 13) % 101] for i in range(120)]
                for warm in (False, True):
                    selected = rows[45:65] if warm else rows[15:35]
                    messages = [{'role':'system', 'content':'Return only valid JSON. Preserve order and values.'},
                                {'role':'user', 'content': f'Batch {trial}. Inventory rows as [part, quantity]:\n' + json.dumps(rows) +
                                 f'\nReturn the 20 complete rows from {selected[0][0]} through {selected[-1][0]} inclusive as a JSON array.'}]
                    result = ask(endpoint, messages, True, 900)
                    try: correct = json.loads(result['text'].strip()) == selected
                    except ValueError: correct = False
                    result.update(trial=trial+1, cache='reused' if warm else 'fresh-prefix', correct=correct)
                    result['server_rss_kib_after_request'] = int(subprocess.check_output(['ps', '-o', 'rss=', '-p', str(proc.pid)], text=True))
                    record['trials'].append(result)
                    save()
                    print(name, result['cache'], result['trial'], 'correct', correct, 'decode', result['timings'].get('predicted_per_second'), flush=True)
            for trial in range(3):
                # Novel short-prompt generation exercises decode without copying the answer from the prompt.
                first = 31 + trial
                expected = [i*i for i in range(first,first+20)]
                result = ask(endpoint,[{'role':'user','content':f'Return only a JSON array of the squares of the integers from {first} to {first+19} inclusive, in ascending order.'}],False,450)
                try: correct = json.loads(result['text'].strip()) == expected
                except ValueError: correct = False
                result.update(trial=trial+1, cache='disabled', correct=correct)
                record['trials'].append(result); save()
        except Exception as exc:
            record['error'] = str(exc); save(); print(name, exc, flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=15)
                except subprocess.TimeoutExpired: proc.kill();proc.wait()
    save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variants', nargs='+', choices=VARIANTS)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--ctx', default=8192, type=int)
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    required_files = {TARGET: '36e99f1f56ca33cb356f19d7e3822938f65af1cde978ad13170238928d4c955f'}
    if any('-md' in VARIANTS[v][1] for v in options.variants):
        required_files[DRAFT] = '2ec78510da837e8fc3be54a14757a0c5fbd2d8d9e85a0d92853fafdf674f3773'
    for path, digest in required_files.items():
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest() != digest: raise SystemExit(f'Invalid digest for {path}')
    for variant in options.variants:
        if (options.out / (variant + '.json')).exists(): raise SystemExit('Output already exists')
        run(variant, options.out, options.ctx)

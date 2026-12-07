#!/usr/bin/env python3
"""Single-model Splash 1.7.3 + DFlash 2 service controller."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import http.client
import json
import os
from pathlib import Path
import plistlib
import secrets
import socket
import subprocess
import sys
import time

from deployment_profiles import Profile, command, profiles

ROOT = Path(__file__).resolve().parent
STATE = ROOT / 'deployment-state'
KEY = STATE / 'api-key'

TARGET_BYTES = 16525559776
PROJECTOR_BYTES = 639348448
DRAFT_BYTES = 989975616


def label(profile: Profile) -> str:
    return 'local.klik-models.' + profile.key


def plist_payload(profile: Profile, home: Path | None = None) -> dict:
    home = home or Path.home()
    root = home / 'Models/real-agent-lab'
    state = root / 'deployment-state'
    return {
        'Label': label(profile),
        'ProgramArguments': [sys.executable, str(root / 'stack_controller.py'), '_serve', profile.key],
        'WorkingDirectory': str(root),
        'RunAtLoad': True,
        'KeepAlive': True,
        'StandardOutPath': str(state / (profile.key + '.log')),
        'StandardErrorPath': str(state / (profile.key + '.log')),
    }


def ensure_key(path: Path = KEY) -> str:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists():
        key = path.read_text().strip()
        if not key:
            raise ValueError('Existing key file is empty')
        path.chmod(0o600)
        return key
    key = secrets.token_urlsafe(36)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, 'w') as handle:
        handle.write(key + '\n')
    return key


def profile_key(profile: Profile) -> str:
    return ensure_key(profile.credential_file if profile.credential_file is not None else KEY)


def validate_paths(profile: Profile) -> None:
    missing = [str(path) for path in profile.required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError('Missing deployment files: ' + ', '.join(missing))
    if profile.target.stat().st_size != TARGET_BYTES or profile.projector.stat().st_size != PROJECTOR_BYTES:
        raise ValueError('Inkling checkpoint or vision projector is incomplete')
    if profile.draft.stat().st_size != DRAFT_BYTES:
        raise ValueError('Inkling DFlash2 draft model is incomplete')


def domain() -> str:
    return f'gui/{os.getuid()}'


def launchctl(*args: str, check: bool = False):
    return subprocess.run(['launchctl', *args], capture_output=True, text=True, check=check)


def loaded(name: str) -> bool:
    return launchctl('print', domain() + '/' + name).returncode == 0


def install(profile: Profile) -> Path:
    validate_paths(profile)
    profile_key(profile)
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    profile.prefix_cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    legacy_preset = STATE / 'inkling-router.ini'
    if legacy_preset.exists():
        legacy_preset.unlink()
    log = STATE / (profile.key + '.log')
    log.touch(mode=0o600, exist_ok=True)
    log.chmod(0o600)
    path = Path.home() / 'Library/LaunchAgents' / (label(profile) + '.plist')
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.plist.tmp')
    temp.write_bytes(plistlib.dumps(plist_payload(profile)))
    temp.chmod(0o600)
    temp.replace(path)
    return path


def request_json(profile: Profile, path: str):
    headers = {'Authorization': 'Bearer ' + profile_key(profile)}
    connection = http.client.HTTPConnection('127.0.0.1', profile.port, timeout=3)
    try:
        connection.request('GET', path, headers=headers)
        response = connection.getresponse()
        body = response.read()
        if response.status != 200:
            return None
        return json.loads(body)
    except (OSError, http.client.HTTPException, ValueError):
        return None
    finally:
        connection.close()


def status(profile: Profile) -> dict:
    data = request_json(profile, '/v1/models') or {}
    has_model = any(entry.get('id') == profile.api_id for entry in data.get('data', []))
    health = request_json(profile, '/health') or {}
    ready = request_json(profile, '/ready') or {}
    health_ok = health.get('status') == 'ok'
    ready_ok = ready.get('status') == 'ready'
    if has_model and ready_ok:
        model_status = 'loaded'
    elif health_ok:
        model_status = 'loading'
    else:
        model_status = None
    return {
        'key': profile.key,
        'name': profile.name,
        'kind': profile.kind,
        'backend': profile.backend,
        'api_id': profile.api_id,
        'url': f'http://127.0.0.1:{profile.port}/v1',
        'service_loaded': loaded(label(profile)),
        'api_ready': bool(has_model and health_ok and ready_ok),
        'model_status': model_status,
        'context_window': profile.context_window,
    }


@contextmanager
def lock():
    STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (STATE / 'controller.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another local model operation is in progress') from None
        yield


def occupied(port: int) -> bool:
    with socket.socket() as connection:
        return connection.connect_ex(('127.0.0.1', port)) == 0


def stop_all() -> None:
    active = list(profiles().values())
    for profile in active:
        name = label(profile)
        if loaded(name):
            result = launchctl('bootout', domain() + '/' + name)
            if result.returncode:
                raise RuntimeError(f'Could not stop {name}: {result.stderr.strip()}')
    for _ in range(180):
        still_loaded = any(loaded(label(profile)) for profile in active)
        still_occupied = any(occupied(profile.port) for profile in active)
        if not still_loaded and not still_occupied:
            return
        time.sleep(0.5)
    raise RuntimeError('Local model service did not finish stopping')


def start_locked(profile: Profile, *, quiet: bool = False) -> None:
    validate_paths(profile)
    current = status(profile)
    if current['api_ready']:
        if not quiet:
            print(json.dumps(current, indent=2))
        return
    if occupied(profile.port) and not loaded(label(profile)):
        raise RuntimeError(f'Port {profile.port} is occupied but Inkling readiness cannot be verified')
    name = label(profile)
    if not loaded(name):
        plist = install(profile)
        launchctl('enable', domain() + '/' + name, check=True)
        launchctl('bootstrap', domain(), str(plist), check=True)
    for _ in range(90):
        current = status(profile)
        if current['api_ready']:
            if not quiet:
                print(json.dumps(current, indent=2))
            return
        time.sleep(1)
    raise TimeoutError('Inkling Splash server not ready within 90s; inspect deployment-state log')


def start(profile: Profile) -> None:
    with lock():
        start_locked(profile)


def serve(profile: Profile) -> None:
    validate_paths(profile)
    environment = os.environ.copy()
    environment['NO_PROXY'] = '127.0.0.1,localhost'
    environment['no_proxy'] = environment['NO_PROXY']
    environment['SPLASH_API_KEY'] = profile_key(profile)
    environment['PYTHONPATH'] = str(profile.splash_dir)
    profile.prefix_cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chdir(profile.splash_dir)
    arguments = command(profile, cache_dir=profile.prefix_cache_dir)
    os.execve(arguments[0], arguments, environment)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['status', 'start', 'stop', 'install', '_serve'])
    parser.add_argument('profile', nargs='?', choices=list(profiles()))
    options = parser.parse_args()
    selected = profiles().get(options.profile)
    if options.action == 'status':
        print(json.dumps([status(profile) for profile in ([selected] if selected else profiles().values())], indent=2))
        return 0
    if options.action == 'stop':
        with lock():
            stop_all()
        print('Inkling stopped.')
        return 0
    if selected is None:
        parser.error('This action requires a profile: ' + ', '.join(profiles()))
    if options.action == 'install':
        print(install(selected))
    elif options.action == 'start':
        start(selected)
    elif options.action == '_serve':
        serve(selected)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print('Local model controller: ' + str(error), file=sys.stderr)
        raise SystemExit(1)

#!/usr/bin/env python3
"""Install the single local Inkling launcher through Magpie."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
from deployment_profiles import profiles


def atomic_json(path: Path,data) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.local-stack-tmp')
    temp.write_text(json.dumps(data,indent=2)+'\n')
    temp.chmod(0o600)
    temp.replace(path)


def local_pi_settings(settings: dict) -> dict:
    updated=copy.deepcopy(settings)
    updated.setdefault('modelThinkingLevels',{}).pop('magpie/hauhaucs-35b-local-262k/local-hauhaucs-35b-262k',None)
    for profile in profiles().values():
        key='magpie/'+profile.magpie_provider+'/'+profile.api_id
        updated.setdefault('modelThinkingLevels',{}).setdefault(key,profile.default_thinking)
    return updated


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--apply',action='store_true')
    options=parser.parse_args()
    if not options.apply:
        print(json.dumps({'text_route':'Magpie only','model':'Inkling 2 Mini Uncensored','default_changes':False},indent=2))
        return
    settings_path=Path.home()/'.pi/agent/settings.json'
    settings=json.loads(settings_path.read_text()) if settings_path.exists() else {}
    atomic_json(settings_path,local_pi_settings(settings))
    print(json.dumps({'pi_thinking_configured':True,'defaults_unchanged':True},indent=2))


if __name__=='__main__':
    main()

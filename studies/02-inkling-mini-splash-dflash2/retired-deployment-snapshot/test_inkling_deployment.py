"""Deployment-level checks for the repository's sole local Magpie route."""
import json
from pathlib import Path
import unittest

from deployment_profiles import profiles
import stack_controller as controller


class InklingTests(unittest.TestCase):
    def test_pinned_files_are_installed(self):
        profile = profiles()['uncensored']
        controller.validate_paths(profile)
        self.assertEqual(profile.draft.stat().st_size, 989975616)
        self.assertTrue((profile.assembly / 'model.json').exists())

    def test_magpie_exposes_one_model_from_local_port(self):
        profile = profiles()['uncensored']
        data = json.loads((Path.home() / '.config/magpie/providers.json').read_text())
        providers = [p for p in data['providers'] if p.get('chat') == f'http://127.0.0.1:{profile.port}/v1']
        self.assertEqual([p['id'] for p in providers], [profile.magpie_provider])
        self.assertEqual(providers[0]['models'], [profile.api_id])

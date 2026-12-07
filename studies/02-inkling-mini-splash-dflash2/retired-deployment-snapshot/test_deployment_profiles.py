"""The launcher exposes one local text/vision model over authenticated loopback via Splash 1.7.3 + DFlash 2."""
from pathlib import Path
import unittest

from deployment_profiles import command, profiles


class ProfileTests(unittest.TestCase):
    def test_only_local_model_is_pinned_atomicchat_on_splash(self):
        available = profiles(Path('/sandbox/home'))
        self.assertEqual(list(available), ['uncensored'])
        profile = available['uncensored']
        self.assertEqual(profile.backend, 'splash')
        self.assertEqual(profile.source_repo, 'AtomicChat/Inkling-2-Mini-Uncensored-GGUF')
        self.assertEqual(profile.source_revision, '8da1bfa3bfd1a7c5f2533f4b758f2400047d980c')
        self.assertEqual(profile.draft_repo, 'incoai/Inkling-2-Mini-DFlash2')
        self.assertEqual(profile.magpie_provider + '/' + profile.api_id, 'inkling-local/inkling-mini-uncensored')
        self.assertIn('AD-Q4_K', profile.target.name)

    def test_server_uses_local_splash_assembly_and_env_auth(self):
        p = profiles(Path('/sandbox/home'))['uncensored']
        args = command(p)
        self.assertEqual(args[0], str(p.executable))
        self.assertEqual(args[1:4], ['-m', 'server.server', str(p.assembly)])
        for flag, expected in [
            ('--model', p.source_repo),
            ('--binary', p.engine),
            ('--host', '127.0.0.1'),
            ('--port', 7871),
            ('--served-model-name', p.api_id),
            ('--max-context', p.context_window),
            ('--max-concurrent-requests', 1),
            ('--verify-rows', 'auto'),
            ('--idle-release', '10m'),
            ('--max-cache-disk', p.max_cache_disk),
            ('--cache-dir', p.prefix_cache_dir),
        ]:
            self.assertEqual(args[args.index(flag) + 1], str(expected))
        self.assertIn('--announce-served-name', args)
        self.assertIn('--persistent-cache', args)
        self.assertIn('--no-webui', args)
        self.assertNotIn('--api-key', args)
        self.assertNotIn('--allowed-host', args)
        self.assertFalse(any('://' in item for item in args))

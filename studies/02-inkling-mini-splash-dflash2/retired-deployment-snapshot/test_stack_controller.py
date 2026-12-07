from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from deployment_profiles import profiles
import stack_controller as controller


class ControllerTests(unittest.TestCase):
    def test_service_runs_at_login_and_keeps_secrets_out_of_arguments(self):
        profile = profiles()['uncensored']
        job = controller.plist_payload(profile)
        self.assertTrue(job['RunAtLoad'])
        self.assertTrue(job['KeepAlive'])
        self.assertEqual(job['ProgramArguments'][-2:], ['_serve', 'uncensored'])
        self.assertNotIn('SPLASH_API_KEY', str(job))

    def test_existing_credential_is_preserved_and_private(self):
        with tempfile.TemporaryDirectory() as directory:
            key = Path(directory) / 'api-key'
            key.write_text('private-fixture\n')
            self.assertEqual(controller.ensure_key(key), 'private-fixture')
            self.assertEqual(key.read_text(), 'private-fixture\n')
            self.assertEqual(key.stat().st_mode & 0o777, 0o600)

    def test_missing_files_fail_before_launch(self):
        with self.assertRaises(FileNotFoundError):
            controller.validate_paths(profiles(Path('/sandbox/home'))['uncensored'])

    def test_ready_splash_model_reports_loaded(self):
        profile = profiles()['uncensored']
        models = {'data': [{'id': profile.api_id, 'owned_by': 'splash'}]}
        with patch.object(controller, 'request_json', side_effect=[models, {'status': 'ok'}, {'status': 'ready'}]), \
             patch.object(controller, 'loaded', return_value=True):
            result = controller.status(profile)
        self.assertTrue(result['api_ready'])
        self.assertEqual(result['model_status'], 'loaded')
        self.assertEqual(result['backend'], 'splash')

    def test_warming_splash_model_reports_loading_and_not_ready(self):
        profile = profiles()['uncensored']
        with patch.object(controller, 'request_json', side_effect=[None, {'status': 'ok'}, None]), \
             patch.object(controller, 'loaded', return_value=True):
            result = controller.status(profile)
        self.assertFalse(result['api_ready'])
        self.assertEqual(result['model_status'], 'loading')

    def test_ready_service_is_reused_without_restart(self):
        profile = profiles()['uncensored']
        with patch.object(controller, 'validate_paths'), patch.object(controller, 'occupied', return_value=False), \
             patch.object(controller, 'status', return_value={'api_ready': True}), \
             patch.object(controller, 'stop_all') as stop, patch.object(controller, 'install') as install:
            controller.start_locked(profile, quiet=True)
            stop.assert_not_called()
            install.assert_not_called()

    def test_unverified_port_owner_is_never_stopped(self):
        profile = profiles()['uncensored']
        with patch.object(controller, 'validate_paths'), \
             patch.object(controller, 'occupied', side_effect=lambda port: port == 7871), \
             patch.object(controller, 'loaded', return_value=False), \
             patch.object(controller, 'status', return_value={'api_ready': False}), \
             patch.object(controller, 'stop_all') as stop:
            with self.assertRaisesRegex(RuntimeError, 'occupied'):
                controller.start_locked(profile, quiet=True)
            stop.assert_not_called()

    def test_controller_lock_blocks_concurrent_operations(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(controller, 'STATE', Path(directory)):
            with controller.lock():
                with self.assertRaises(RuntimeError):
                    with controller.lock():
                        self.fail('Concurrent operation entered')

    def test_stop_only_targets_inkling(self):
        with patch.object(controller, 'loaded', side_effect=[True, False]), \
             patch.object(controller, 'occupied', return_value=False), \
             patch.object(controller, 'launchctl', return_value=SimpleNamespace(returncode=0)) as launch:
            controller.stop_all()
            launch.assert_called_once_with('bootout', controller.domain() + '/local.klik-models.uncensored')

    def test_stop_waits_for_launchd_unload_after_port_closes(self):
        with patch.object(controller, 'loaded', side_effect=[True, True, True, False]) as loaded, \
             patch.object(controller, 'occupied', return_value=False), \
             patch.object(controller, 'launchctl', return_value=SimpleNamespace(returncode=0)), \
             patch.object(controller.time, 'sleep') as sleep:
            controller.stop_all()
        self.assertEqual(loaded.call_count, 4)
        self.assertEqual(sleep.call_count, 2)


if __name__ == '__main__':
    unittest.main()

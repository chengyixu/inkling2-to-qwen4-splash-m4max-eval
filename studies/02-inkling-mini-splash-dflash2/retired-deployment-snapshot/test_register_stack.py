"""Magpie-only model publication: no CC Switch text rows or direct Pi duplicates."""
from pathlib import Path
import unittest
from deployment_profiles import profiles

class RegistrarTests(unittest.TestCase):
    def module(self):
        import register_local_stack
        return register_local_stack

    def test_registrar_has_no_retired_image_or_database_registration(self):
        source=Path(self.module().__file__).read_text()
        for removed in ['cc-switch','sqlite3','image_tool','local-qwen-image']:
            self.assertNotIn(removed,source)

    def test_stock_settings_and_existing_cloud_preferences_preserved(self):
        m=self.module();old={'defaultProvider':'magpie','defaultModel':'grok/grok-4.7','compaction':{'reserveTokens':16384},'modelThinkingLevels':{'cloud/model':'high'}}
        result=m.local_pi_settings(old)
        for key in ['defaultProvider','defaultModel','compaction']:self.assertEqual(result[key],old[key])
        self.assertEqual(result['modelThinkingLevels']['cloud/model'],'high')
        self.assertEqual(old['modelThinkingLevels'],{'cloud/model':'high'})
        for p in profiles().values():
            if p.kind=='text':self.assertEqual(result['modelThinkingLevels']['magpie/'+p.magpie_provider+'/'+p.api_id],p.default_thinking)

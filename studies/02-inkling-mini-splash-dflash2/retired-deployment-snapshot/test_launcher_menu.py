"""Run the actual launcher against an isolated controller; no live model changes."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

class LauncherMenuTests(unittest.TestCase):
    def run_menu(self,choice):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d);root=home/'Models/real-agent-lab';root.mkdir(parents=True)
            shutil.copy2(Path(__file__).with_name('local-llm.command'),root/'local-llm.command')
            (root/'stack_controller.py').write_text('import sys\nprint("CONTROLLER " + " ".join(sys.argv[1:]))\n')
            return subprocess.run(['bash',str(root/'local-llm.command')],input=choice+'\n\n',capture_output=True,text=True,env={**os.environ,'HOME':str(home)},timeout=10)

    def test_text_menu_starts_only_inkling(self):
        p=self.run_menu('1');self.assertEqual(p.returncode,0,p.stderr)
        self.assertIn('Inkling 2 Mini Uncensored',p.stdout)
        self.assertNotIn('IMAGE service',p.stdout)
        self.assertIn('CONTROLLER start uncensored',p.stdout)
        self.assertNotIn('23–34 minutes',p.stdout)

    def test_stop_and_exit_are_distinct(self):
        stop=self.run_menu('3');self.assertEqual(stop.returncode,0)
        self.assertIn('CONTROLLER stop',stop.stdout)
        self.assertIn('Stop Inkling',stop.stdout)
        exit_=self.run_menu('0');self.assertEqual(exit_.returncode,0)
        self.assertNotIn('CONTROLLER',exit_.stdout)
        self.assertIn('Close this menu (leave services running)',exit_.stdout)

    def test_start_abliterated_and_status_routes(self):
        for choice,command in [('1','start uncensored'),('2','status')]:
            with self.subTest(choice=choice):
                p=self.run_menu(choice);self.assertEqual(p.returncode,0,p.stderr)
                self.assertIn('CONTROLLER '+command,p.stdout)
                if choice=='2':
                    self.assertIn('Inkling',p.stdout)
                    self.assertNotIn('ABLITERATED text model (Ornith',p.stdout)

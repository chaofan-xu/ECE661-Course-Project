import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import types

notebook = json.loads((Path(__file__).resolve().parents[1]/'notebooks/Kaixiang_Rotation_Experiments.ipynb').read_text(encoding='utf-8'))
helper = next(''.join(cell['source']) for cell in notebook['cells']
              if cell['cell_type']=='code' and 'def plan_experiment(' in ''.join(cell['source']))
workflow = types.ModuleType('rotation_notebook_workflow')
exec(compile(helper, '<notebook workflow>', 'exec'), workflow.__dict__)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.experiment = {'name':'rotation_w05_colab_s42', 'weight':0.5, 'config':'configs/rotation_w05.json'}
        self.run = self.root/'runs'/self.experiment['name']

    def fixture(self, epochs, completed=False):
        self.run.mkdir(parents=True, exist_ok=True)
        (self.run/'last.pt').write_bytes(b'fixture checkpoint; never loaded')
        (self.run/'best.pt').write_bytes(b'fixture best; never loaded')
        (self.run/'config.json').write_text(json.dumps({'epochs':160,'method':'rotation','rotation_weight':0.5}))
        meta = {'status':'completed' if completed else 'running', 'completed_epochs':epochs,
                'best_val_accuracy':0.8, 'pilot':False, 'selection_eligible':True, 'official_test_used':False}
        (self.run/'metadata.json').write_text(json.dumps(meta))
        rows = [{'epoch':i, 'train':{'samples':44928,'loss':1.0},
                 'validation':{'samples':5000,'loss':0.5,'accuracy':0.8}} for i in range(1,epochs+1)]
        (self.run/'metrics.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        (self.run/'attempts.jsonl').write_text('{"resume":false,"from_epoch":1}\n')

    def execute(self, plan):
        return workflow.execute_experiment(plan, root=self.root, project=self.root,
                   python=sys.executable, environment=dict(os.environ), recover_stale_locks=True)

    def test_new_run_has_no_resume_argument(self):
        plan = workflow.plan_experiment(self.root, self.experiment, 'auto')
        with patch.object(workflow, 'no_active_trainer'), patch.object(workflow, 'run_logged', side_effect=lambda *a,**k:self.fixture(160,True)) as launch:
            self.execute(plan)
        self.assertNotIn('--resume', launch.call_args.args[0])

    def test_completed_run_and_stale_notebook_plan_do_not_overwrite(self):
        self.fixture(160, True)
        previous = {p.name:p.read_bytes() for p in self.run.iterdir()}
        with patch.object(workflow, 'run_logged') as launch:
            self.execute({**self.experiment, 'action':'resume'})
        launch.assert_not_called()
        self.assertEqual(previous, {p.name:p.read_bytes() for p in self.run.iterdir()})

    def test_resume_archives_previous_history_and_retains_full_epoch_sequence(self):
        self.fixture(37)
        before = (self.run/'metrics.jsonl').read_bytes()
        (self.run/'.running.lock').touch()
        plan = workflow.plan_experiment(self.root, self.experiment, 'auto')
        with patch.object(workflow, 'no_active_trainer'), patch.object(workflow, 'run_logged', side_effect=lambda *a,**k:self.fixture(160,True)) as launch:
            self.execute(plan)
        self.assertIn('--resume', launch.call_args.args[0])
        archives = list((self.root/'environments/recovery').rglob('metrics.jsonl'))
        self.assertEqual(len(archives), 1)
        self.assertEqual(archives[0].read_bytes(), before)
        self.assertFalse((self.run/'.running.lock').exists())
        self.assertEqual([row['epoch'] for row in workflow.read_history(self.run)], list(range(1,161)))

    def test_active_trainer_preserves_lock_and_metadata(self):
        self.fixture(37)
        lock = self.run/'.running.lock'
        lock.touch()
        before = (self.run/'metadata.json').read_bytes()
        with patch.object(workflow, 'no_active_trainer', side_effect=RuntimeError('active')):
            with self.assertRaises(RuntimeError):
                workflow.prepare_resume(self.run, self.root/'archive', True)
        self.assertTrue(lock.exists())
        self.assertEqual(before, (self.run/'metadata.json').read_bytes())

    def test_retrain_requires_unused_name(self):
        self.fixture(160, True)
        with self.assertRaises(FileExistsError):
            workflow.plan_experiment(self.root, self.experiment, 'retrain')
        fresh = dict(self.experiment, name=self.experiment['name']+'_repeat01')
        self.assertEqual(workflow.plan_experiment(self.root, fresh, 'retrain')['action'], 'train')

    def test_results_mode_does_not_start_partial_training(self):
        self.fixture(37)
        plan = workflow.plan_experiment(self.root, self.experiment, 'results')
        with patch.object(workflow, 'run_logged') as launch:
            self.execute(plan)
        launch.assert_not_called()

    def test_rejects_completed_flag_with_missing_epoch(self):
        self.fixture(159, True)
        with self.assertRaises(ValueError):
            workflow.plan_experiment(self.root, self.experiment, 'auto')

    def test_log_capture_appends_output(self):
        log = self.root/'training.log'
        log.write_text('prior session\n')
        workflow.run_logged([sys.executable,'-c',"print('next session')"], project=self.root,
                            environment=dict(os.environ), log_path=log, label='capture test')
        self.assertEqual(log.read_text().splitlines(), ['prior session','next session'])


if __name__ == '__main__':
    with contextlib.redirect_stdout(io.StringIO()):
        unittest.main(verbosity=2)

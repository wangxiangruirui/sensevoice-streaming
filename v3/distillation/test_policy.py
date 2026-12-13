"""Run without torch or checkpoints: python -m unittest test_policy.py"""
import json
import tempfile
import unittest
from pathlib import Path
from policy import decide, LIMIT, ALPHA, INITIAL_BETA, measures
from follow import after_dev, next_weights, final_plan


class DecisionTests(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path=Path(folder.name)
        self.put(32)

    def put(self,e,errors=0,ms=0):
        cells={}
        timing={}
        for split,n,w in [('dev-clean',2703,54402),('dev-other',2864,50948)]:
            for c in (5,6,7,9,11,16):
                for r in range(3):
                    cells[f'{split}_c{c}_r{r}']=dict(utts=n,words=w,errors=3400+errors,wer=100*(3400+errors)/w)
            timing[split]=dict(word=dict(p50=475-ms,p90=700-ms))
        mean=sum(x['wer'] for x in cells.values())/36
        data=dict(epoch=e,cells=cells,mean18=mean,audio_c5_r0=timing)
        (self.path/f'dev_e{e}.json').write_text(json.dumps(data))

    def test_joint_recovery_and_real_continuation(self):
        weights = ALPHA, INITIAL_BETA
        for e, err in enumerate([60, 41, 29, 15, 6, -18], 33):
            self.put(e, err, 20)
            plan = after_dev(self.path, e, weights)
            self.assertEqual(weights, (0.1, 0.025 * 0.5**(e-33)))
            if e < 38:
                self.assertEqual(plan['next_epoch'], e + 1)
                self.assertEqual(plan['recommended'], 32)
                weights = next_weights(plan)
        self.assertEqual(plan['stop'], 'dual_target')
        self.assertIsNone(plan['beta_next'])
        self.assertEqual(plan['recommended'], 38)
        (self.path/'training_done.json').write_text(json.dumps(plan))
        self.assertEqual(final_plan(self.path), plan)
        with self.assertRaises(ValueError):
            next_weights(plan)

    def test_goal_can_stop_early(self):
        self.put(33, -22, 10)
        self.assertEqual(decide(self.path,33)['stop'], 'dual_target')

    def test_two_insufficient_epochs_and_baseline_retention(self):
        self.put(33, 32, 20)
        self.put(34, 31, 20)
        self.put(35, 31, 20)
        self.assertIsNone(decide(self.path,34)['stop'])
        plan = decide(self.path,35)
        self.assertEqual(plan['stop'], 'two_epoch_plateau')
        self.assertEqual(plan['best_distilled'], 34)
        self.assertEqual(plan['recommended'], 32)
        self.assertIsNone(plan['next_epoch'])

    def test_improvement_resets_patience(self):
        for epoch, err in enumerate([40, 42, 16, 17, 0], 33):
            self.put(epoch, err, 5)
        for epoch, stale in enumerate([0, 1, 0, 1, 0], 33):
            self.assertEqual(decide(self.path,epoch)['insufficient_epochs'], stale)

    def test_accurate_but_slower_never_replaces_e32(self):
        self.put(33, -33, -5)
        plan = decide(self.path,33)
        self.assertIsNone(plan['stop'])
        self.assertEqual(plan['beta_next'], 0.025)
        self.assertEqual(plan['recommended'], 32)

    def test_short_regression_alone_triggers_decay(self):
        self.put(33, -20, 20)
        p = self.path/'dev_e33.json'
        d = json.loads(p.read_text())
        for k, row in d['cells'].items():
            if k.endswith('_c5_r0'):
                row['errors'] += 25
                row['wer'] = 100 * row['errors'] / row['words']
        d['mean18'] = sum(x['wer'] for k,x in d['cells'].items()
                          if k.split('_')[1] in ('c5','c11','c16'))/18
        p.write_text(json.dumps(d))
        plan = decide(self.path,33)
        self.assertGreater(plan['gains'][33]['mean_gain_pp'], 0.02)
        self.assertEqual(plan['beta_next'], 0.0125)
        self.assertEqual(plan['recommended'], 32)

    def test_decay_does_not_reverse_on_accuracy_recovery(self):
        self.put(33, 30, 4)
        self.put(34, -1, 3)
        self.assertEqual(decide(self.path,34)['beta_next'], 0.0125)

    def test_reject_bad_inputs(self):
        self.put(33, 22, 20)
        with self.assertRaises(ValueError):
            after_dev(self.path,33,(0.286,0.5))
        d = json.loads((self.path/'dev_e33.json').read_text())
        d['audio_c5_r0']['dev-clean']['word']['p50'] = float('nan')
        with self.assertRaises(ValueError):
            measures(d)
        del d['cells']['dev-clean_c6_r0']
        with self.assertRaises(ValueError):
            measures(d)

    def test_budget(self):
        for e in range(33,LIMIT+1):
            self.put(e, 100 - 6*(e-33), 20)
        self.assertEqual(decide(self.path,LIMIT)['stop'], 'budget_limit')

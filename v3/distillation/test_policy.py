"""Run without torch or checkpoints: python -m unittest test_policy.py"""
import json
import tempfile
import unittest
from pathlib import Path
from policy import decide, LIMIT


class DecisionTests(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path=Path(folder.name)
        self.put(32)
        for epoch in range(33,37):
            self.put(epoch,60,40)

    def put(self,e,errors=0,ms=0):
        cells={}
        timing={}
        for split,n,w in [('dev-clean',2703,54402),('dev-other',2864,50948)]:
            for c in (5,6,7,9,11,16):
                for r in range(3):
                    cells[f'{split}_c{c}_r{r}']=dict(utts=n,words=w,errors=3400+errors,wer=100*(3400+errors)/w)
            timing[split]=dict(word=dict(p50=475-ms,p90=700-ms))
        mean=sum(x['wer'] for x in cells.values())/36
        data=dict(cells=cells,mean18=mean,audio_c5_r0=timing)
        (self.path/f'dev_e{e}.json').write_text(json.dumps(data))

    def test_recover_then_stop(self):
        start=decide(self.path,36)
        self.assertEqual(start['next_epoch'],37)
        self.assertEqual(start['beta_next'],.06)
        self.assertEqual(start['recommended'],32)
        self.put(37,-20,10)
        plan=decide(self.path,37)
        self.assertEqual(plan['stop'],'dual_target')
        self.assertEqual(plan['recommended'],37)

    def test_early_success(self):
        self.put(35,-22,20)
        self.assertEqual(decide(self.path,36)['recommended'],35)

    def test_plateau(self):
        for epoch in [37,38]:
            self.put(epoch,61,40)
        plan=decide(self.path,38)
        self.assertEqual(plan['stop'],'two_epoch_plateau')
        self.assertEqual(plan['recommended'],32)

    def test_late_progress_keeps_faster_candidate_and_baseline(self):
        # Synthetic counts. Faster emission alone must not replace the baseline.
        for epoch, extra_errors in enumerate((45, 30, 20, 16, 18), start=37):
            self.put(epoch, extra_errors, 20)
            plan = decide(self.path, epoch)
            if epoch < 41:
                self.assertEqual(plan['next_epoch'], epoch + 1)
        self.assertEqual(plan['stop'], 'weak_late_progress')
        self.assertIsNone(plan['next_epoch'])
        self.assertEqual(plan['best_distilled'], 40)
        self.assertEqual(plan['recommended'], 32)

    def test_budget(self):
        for e in range(37,LIMIT+1):
            self.put(e,60-6*(e-36),20)
        self.assertEqual(decide(self.path,LIMIT)['stop'],'budget_limit')

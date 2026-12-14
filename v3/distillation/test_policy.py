"""CPU-only checks for sampling, development selection and stopping."""
from pathlib import Path
from collections import Counter
from types import SimpleNamespace
import json
import tempfile
import unittest

from follow import after_dev, final_plan, next_weights, record_decision, resume_weights
from policy import decide, measures, select, LIMIT, SUBSETS, TIERS
from focus import batches


class DecisionTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.put(40)

    def put(self, e, change=0, lag=0, omitted=0):
        cells, pairs = {}, {}
        for split, (n, w) in SUBSETS.items():
            for c in TIERS:
                for r in range(3):
                    name = f'{split}_c{c}_r{r}'
                    errors = 3400 + change + (omitted if c in (6, 7, 9) else 0)
                    cells[name] = dict(utts=n, words=w, errors=errors, wer=100*errors/w)
                    pairs[name] = dict(n=40000,
                        baseline=dict(word=dict(p50=480,p90=700,n=40000)),
                        student=dict(word=dict(p50=480+lag,p90=700+lag,n=40000)))
        data = dict(epoch=e, cells=cells, paired_dev=pairs)
        label = 'avg' if e == 'avg' else f'e{e}'
        (self.path/f'dev_{label}.json').write_text(json.dumps(data))
        return data

    def test_epoch_boundary_log_resume_and_stop(self):
        from contextlib import redirect_stdout
        from io import StringIO

        def save(name, data):
            (self.path/name).write_text(json.dumps(data))

        weights = (0.1, 0.025)
        self.put(41, -2)
        log = StringIO()
        with redirect_stdout(log):
            plan = record_decision(self.path, 41, weights, save)
        self.assertEqual(json.loads(log.getvalue().split('Dev decision ')[1])['metrics']['41'],
                         plan['metrics'][41])
        self.assertFalse((self.path/'training_done.json').exists())
        self.assertEqual(resume_weights(self.path, 41, weights), next_weights(plan))
        save('schedule.json', {})
        with self.assertRaises(ValueError):
            resume_weights(self.path, 41, weights)
        self.put(42, -25)
        with redirect_stdout(log):
            terminal = record_decision(self.path, 42, next_weights(plan), save)
        self.assertEqual(final_plan(self.path), terminal)
        self.assertEqual(terminal['stop'], 'dual_target')
        with self.assertRaises(ValueError):
            resume_weights(self.path, 42, weights)

    def test_prepare_independent_copy_and_reject_partial_rank(self):
        import zipfile
        from prepare_resume import prepare
        from follow import fingerprint

        def save(name, data):
            (self.path/name).write_text(json.dumps(data))

        (self.path/'baseline_archive').mkdir()
        baseline = self.path/'baseline_archive/best_streaming_ctc.pt'
        baseline.write_bytes(b'baseline')
        (self.path/'e41.pt').write_bytes(b'candidate')
        with zipfile.ZipFile(self.path/'latest.pt','w') as z:
            z.writestr('latest/data.pkl', b'state')
        save('baseline_archive/recipe.json', dict(sha256=fingerprint(baseline)))
        save('config.json', dict(initial_sha256=fingerprint(baseline)))
        save('smoke.json', dict(passed=True))
        save('calibration.json', {})
        before = self.put(40)
        save('dev_e40.json', dict(before, sha256=fingerprint(baseline)))
        for key in before['cells']:
            (self.path/f'baseline_{key}.npy').write_bytes(b'timing')
        save('dev_e41.json', dict(self.put(41), sha256=fingerprint(self.path/'e41.pt')))
        plan = after_dev(self.path, 41, (0.1, 0.025))
        save('decision_e41.json', plan)
        save('schedule.json', plan['schedule'])
        for i in range(8):
            save(f'rank{i}.jsonl', dict(loss=0.1, epoch=41, step=1, alpha=0.1, beta=0.025))
        out = self.path/'new'
        receipt = prepare(self.path, out, 41, updates=1)
        self.assertEqual(receipt['next_weights'], (0.1, 0.025))
        self.assertFalse((out/'latest.pt').samefile(self.path/'latest.pt'))
        self.assertTrue((out/'control/resume.sha256').is_file())
        with self.assertRaises(ValueError):
            prepare(self.path, out, 41, updates=1)
        (self.path/'rank7.jsonl').write_text('')
        with self.assertRaisesRegex(ValueError, 'incomplete rank7'):
            prepare(self.path, self.path/'invalid', 41, updates=1)

    def test_all_36_count(self):
        self.put(41, -10, 0, 26)
        self.assertEqual(decide(self.path,41)['beta_next'],0.0125)
        self.assertEqual(decide(self.path,41)['recommended'],40)

    def test_wer_improvement_needs_latency(self):
        self.put(41, -30, 1)
        plan = decide(self.path,41)
        self.assertEqual(plan['recommended'],40)
        self.assertIsNone(plan['stop'])
        self.assertGreater(plan['beta_next'],0.025)
        self.put(42, -18, 0)
        self.assertEqual(decide(self.path,42)['recommended'],42)
        self.assertEqual(decide(self.path,42)['stop'],'dual_target')

    def test_no_speed_bonus(self):
        self.put(41, -8, -40)
        self.put(42, -11, 0)
        self.assertEqual(decide(self.path,42)['recommended'],42)

    def test_plateau_and_replay(self):
        weights = (0.1, 0.025)
        for epoch, delta in enumerate([30, 20, 10, 0, -5, -4], 41):
            self.put(epoch, delta)
            plan = after_dev(self.path, epoch, weights)
            if epoch < LIMIT:
                self.assertIsNone(plan['stop'])
                weights = next_weights(plan)
        self.assertEqual(plan['stop'],'budget_limit')
        self.assertEqual(plan['recommended'],45)
        (self.path/'training_done.json').write_text(json.dumps(plan))
        self.assertEqual(final_plan(self.path),plan)
        with self.assertRaises(ValueError):
            next_weights(plan)

    def test_patience(self):
        for epoch, delta in enumerate([12,13,2,1,0],41):
            self.put(epoch,delta)
        self.assertEqual(decide(self.path,43)['insufficient_epochs'],0)
        self.assertIsNone(decide(self.path,44)['stop'])
        self.assertEqual(decide(self.path,45)['stop'],'two_epoch_plateau')

    def test_keep_safe_incumbent_or_average(self):
        for epoch in [41,42,43]:
            self.put(epoch,20,-5)
        plan = decide(self.path,43)
        self.put('avg', -20, 3)
        self.assertEqual(select(self.path,plan)[1],'e40')
        self.put('avg', -12, 0)
        self.assertEqual(select(self.path,plan)[:2], ('avg','avg'))

    def test_local_regression(self):
        row = self.put(41, -30, -3)
        row['paired_dev']['dev-clean_c6_r2']['student']['word']['p90'] += 18
        self.assertFalse(measures(row)['eligible'])

    def test_bad_inputs(self):
        row = self.put(41)
        with self.assertRaises(ValueError):
            after_dev(self.path,41,(0.286,0.5))
        row['paired_dev']['dev-other_c7_r0']['student']['word']['p50'] = float('nan')
        with self.assertRaises(ValueError):
            measures(row)
        del row['cells']['dev-clean_c6_r0']
        with self.assertRaises(ValueError):
            measures(row)

    def test_sampler(self):
        ds = SimpleNamespace(items=[{'t_est':10+i%300} for i in range(35156)],
                             epoch=40, assigned_tiers={}, augment=False)
        seq = batches(ds, 0, 20261125, 2197)
        self.assertEqual(len(seq),4394)
        self.assertEqual(len({i for batch in seq for i in batch}),4394*8)
        cnt = Counter(ds.assigned_tiers.values())
        self.assertEqual(set(cnt),set(range(5,17)))
        self.assertLess(abs(sum(cnt[t] for t in TIERS)/(4394*8)-0.75),0.002)
        self.assertTrue(all(len({ds.assigned_tiers[i] for i in b})==1 for b in seq))
        self.assertEqual(seq,batches(ds,0,20261125,2197))

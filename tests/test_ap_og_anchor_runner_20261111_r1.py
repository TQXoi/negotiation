import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
import run_ap_og_anchor_20261111_r1 as runner


class RunnerTest(unittest.TestCase):
    def test_live_decisions_keep_all_turns_and_ignore_unfinished_tail(self):
        with TemporaryDirectory() as d:
            p = Path(d)/'decisions.jsonl'
            rows = [dict(task='same_task', round=t) for t in range(3)]
            p.write_text('\n'.join(json.dumps(r) for r in rows)+'\n{"unfinished":')
            self.assertEqual(runner.decision_rows(p), rows)

    def test_opening_ablation_only_changes_opening(self):
        a = next(c for c in runner.SPECS if c['id']=='public_open35').copy()
        b = next(c for c in runner.SPECS if c['id']=='public_open50').copy()
        for c in [a, b]:
            c.pop('id'); c.pop('low_opening')
        self.assertEqual(a, b)

    def test_jobs_route_arm_and_model_and_output_consistently(self):
        with patch.object(runner.engine, 'OUT', runner.OUT):
            for block in ['primary', 'unseen_seller']:
                for c in runner.SPECS:
                    j = runner.job('smoke_'+block, c['id'], 2026111110, block, True)
                    self.assertEqual(j['expected'], 2)
                    self.assertTrue(j['out'].startswith(str(runner.OUT)))
                    self.assertNotIn('AP_PUBLIC_CONFIG', j['env'])
                    self.assertIn(c['id'], j['env']['AP_OG_ANCHOR_CONFIG'])
                    self.assertEqual(j['argv'][j['argv'].index('--buyer-impl')+1],
                                     'og_adapted' if c['id']=='og' else 'bpg')


if __name__ == '__main__':
    unittest.main()

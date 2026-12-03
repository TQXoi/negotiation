import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from framework.bpg.agenticpay_baselines import evaluation_score, make_baseline_respond


class EvaluationScoreTests(unittest.TestCase):
    def test_known_bounds_and_trajectory(self):
        self.assertEqual(evaluation_score('{"predicted_buyer_score":100,"trajectory":[1]}', True), 100)
        self.assertEqual(evaluation_score('{"predicted_buyer_score":-2.85}'), -2.85)
        for raw in ('{"predicted_buyer_score":108.25,"trajectory":[1]}',
                    '{"predicted_buyer_score":NaN}', '{"predicted_buyer_score":50}'):
            with self.assertRaises(ValueError):
                evaluation_score(raw, True)

    def test_invalid_score_gets_one_auditable_repair(self):
        responses = iter(['{"price":50,"accept":false,"message":"I can pay $50."}',
                          '{"predicted_buyer_score":108.25,"trajectory":[1]}',
                          '{"predicted_buyer_score":50,"trajectory":[1]}'])
        agent = SimpleNamespace(name='buyer', buyer_max_price=100, context={'max_price':100},
                                model=SimpleNamespace(generate=lambda *a, **kw: next(responses)))
        with TemporaryDirectory() as temp:
            path = Path(temp)/'trace.jsonl'
            respond = make_baseline_respond('os_adapted', 'test', 'test', path, n=1)
            self.assertIn('BUYER_PRICE($50.00)', respond(agent, [], {}))
            trace = json.loads(path.read_text())
        self.assertEqual(trace['scores'], [50])
        self.assertEqual(len(trace['calls']), 3)
        self.assertIn('validation_error', trace['calls'][1])
        self.assertEqual(trace['calls'][2]['stage'], 'evaluate_0_repair')


if __name__ == '__main__':
    unittest.main()

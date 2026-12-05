import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from framework import ap_os_protocol_20261103 as repair
from framework.bpg import agenticpay_baselines as baseline


class ProtocolTests(unittest.TestCase):
    def test_candidate_unchanged(self):
        prompt = repair.ACTION_SCHEMA + 'Public information: {}'
        self.assertEqual(repair.evaluation_prompt(prompt), prompt)

    def test_repair_removes_conflicting_instruction(self):
        prompt = repair.ACTION_SCHEMA + repair.EVALUATION_MARKER + '\nYour previous response: bad'
        result = repair.evaluation_prompt(prompt)
        self.assertNotIn(repair.ACTION_SCHEMA, result)
        self.assertIn('Your previous response: bad', result)
        self.assertIn('nonempty array', result)

    def test_real_factory_calls_and_budget_are_preserved(self):
        calls = []
        responses = iter(['{"price":50,"accept":false,"message":"Offer 50"}',
                          '{"predicted_buyer_score":80}',
                          '{"predicted_buyer_score":80,"trajectory":[{"round":1,"buyer_price":50,"seller_price":50,"deal":true}]}'])
        def generate(prompt, **kwargs):
            calls.append((prompt, kwargs))
            return next(responses)
        model = SimpleNamespace(generate=generate)
        agent = SimpleNamespace(model=model, name='Buyer', buyer_max_price=100,
                                context={'max_price':100})
        with TemporaryDirectory() as temp, patch.object(baseline, 'make_baseline_respond', baseline.make_baseline_respond):
            repair.install()
            path = Path(temp) / 'trace.jsonl'
            respond = baseline.make_baseline_respond('os_adapted', 'task', 'family', path, 1)
            self.assertIn('BUYER_PRICE($50.00)', respond(agent, [], {}))
            self.assertIs(agent.model, model)
            self.assertIn(repair.ACTION_SCHEMA, calls[0][0])
            for prompt, kwargs in calls[1:]:
                self.assertNotIn(repair.ACTION_SCHEMA, prompt)
                self.assertIn(repair.SCHEMA, prompt)
                self.assertEqual(kwargs, {'temperature':.2, 'max_tokens':2200})
            self.assertEqual(len(calls), 3)
            self.assertEqual(json.loads(path.read_text())['scores'], [80])
            events = [json.loads(s) for s in Path(str(path)+'.effective_prompts.jsonl').read_text().splitlines()]
            self.assertEqual(len(events), 2)
            self.assertEqual(events[1]['prompt'], calls[2][0])

    def test_direct_factory_unchanged(self):
        with patch.object(baseline, 'make_baseline_respond', baseline.make_baseline_respond):
            original = baseline.make_baseline_respond
            repair.install()
            agent = SimpleNamespace(name='Buyer', buyer_max_price=100, context={'max_price':100},
                                    model=SimpleNamespace(generate=lambda *a, **k:'{"price":50}'))
            self.assertEqual(original('direct_safe','t','f')(agent,[],{}),
                             baseline.make_baseline_respond('direct_safe','t','f')(agent,[],{}))


if __name__ == '__main__':
    unittest.main()

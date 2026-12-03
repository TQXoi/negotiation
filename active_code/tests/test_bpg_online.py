import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from framework.bpg.planner import DecisionPlanner, NegotiationState
from framework.bpg.seller_model import GRID
from framework.bpg_online import OnlineDecisionPlanner, OnlinePrediction, prediction_prompt
from Simple_Env.buyer.bpg_online_buyer import BPGOnlineBuyer, public_state


def prediction(accept=0.7):
    return {"cost_mass": [1] * 12,
            "responses": [[[0, .5, .4, .1], [0, .5, .4, .1],
                           [accept, (1-accept)/2, (1-accept)/2, 0],
                           [accept, (1-accept)/2, (1-accept)/2, 0],
                           [accept, (1-accept)/2, (1-accept)/2, 0]] for _ in range(3)],
            "counter_mass": [0, 0, 1, 0, 0, 0]}


def state():
    return NegotiationState(1, 3, 100, 125, "Product", [], None)


class PrivateScenario:
    item_id, title, buyer_budget, reference_price, quantity = "test_1", "Product", 100, 125, 1

    @property
    def seller_cost(self):
        raise AssertionError("Buyer accessed private cost")

    def codename_or_default(self):
        return "product_1"


class FakeClient:
    def __init__(self):
        self.prompts = []

    def generate_messages(self, messages, **kwargs):
        prompt = messages[0]["content"]
        self.prompts.append(prompt)
        if "Predict a SELLER" in prompt:
            text = json.dumps(prediction())
        else:
            import re
            amount = re.search(r"- Move: (?:OFFER|ACCEPT the seller's price of) \$([\d.]+)", prompt)
            text = f"I can agree to ${amount.group(1)}." if amount else "Thank you for your time."
        return SimpleNamespace(text=text, raw={"usage": {"total_tokens": 10}},
                               latency_seconds=0, model="fake")


class OnlineTests(unittest.TestCase):
    def test_distribution_and_shared_core(self):
        p = OnlinePrediction.parse(json.dumps(prediction()))
        self.assertAlmostEqual(p.posterior.sum(), 1)
        self.assertTrue((p.posterior >= 0).all())
        for method in ("schedules", "value_of_schedules", "plan", "_floor_for"):
            self.assertIs(getattr(OnlineDecisionPlanner, method), getattr(DecisionPlanner, method))
        planner = OnlineDecisionPlanner(p, state())
        self.assertIsNone(planner.support_floors)
        self.assertTrue(planner.counter_option)
        x = np.array([.05, .3, .8, 1.0])[:, None]
        acc, walk, counter = planner._probs(x, GRID, .8, 0, .1, 0, 0)
        for a in (acc, walk, counter):
            self.assertTrue(np.isfinite(a).all())
            self.assertTrue((a >= 0).all())
        self.assertTrue(np.all(acc + walk + counter <= 1 + 1e-12))
        self.assertTrue(np.all(acc[np.broadcast_to(x <= GRID, acc.shape)] == 0))
        edges, cp, cu = planner._counter_cum[0]
        np.testing.assert_allclose(cp[:, -1], 1)
        self.assertTrue(np.all(np.diff(cp, axis=1) >= -1e-12))
        prices = GRID + .5 * np.maximum(1.25 - GRID, 0)
        np.testing.assert_allclose(cu[:, -1], 1 - prices)

    def test_invalid_predictions_fail_closed(self):
        for key, value in (("cost_mass", [0]*12), ("counter_mass", [-1]*6),
                           ("cost_mass", [float("nan")]*12), ("responses", [])):
            obj = prediction(); obj[key] = value
            with self.assertRaises(ValueError):
                OnlinePrediction.parse(json.dumps(obj))
        obj = prediction(); obj["responses"][0][0][0] = .1
        projected = OnlinePrediction.parse(json.dumps(obj))
        self.assertEqual(projected.responses[0, 0, 0], 0)
        self.assertEqual(projected.protocol_projections[0]['cells'], 1)
        obj['responses'][0][0] = [1, 0, 0, 0]
        with self.assertRaises(ValueError):
            OnlinePrediction.parse(json.dumps(obj))

    def test_public_only_and_no_artifact_reads(self):
        history = [{"role": "seller", "round": 1,
                    "message": "Thought: SECRET_COST_777\nTalk: I need $90.\nAction: [SELL] $90",
                    "action": {"action": "offer", "price": 90, "secret": "SECRET_METADATA"}},
                   {"role": "seller", "round": 1, "message": "Thought: SECRET_ONLY",
                    "action": {"action": "reject"}}]
        s = public_state(PrivateScenario(), history, 2, 3)
        prompt = prediction_prompt(s)
        self.assertNotIn("SECRET", prompt)
        self.assertIn("I need $90", prompt)
        self.assertEqual(s.seller_counter, 90)
        client = FakeClient()
        with patch("framework.bpg.agent.BPGComponents.load", side_effect=AssertionError("artifact read")), \
             patch("builtins.open", side_effect=AssertionError("file read")):
            buyer = BPGOnlineBuyer(client)
            action, trace = buyer.act(scenario=PrivateScenario(), history=history, round_id=2, max_turns=3)
            self.assertEqual(trace["bpg"]["offline_artifacts"], [])
            self.assertGreaterEqual(len(trace["bpg"]["calls"]), 2)
            self.assertFalse(trace["bpg"]["plan"]["violations"])
            self.assertIn(action.action, ("offer", "accept"))
            # Reuse the object for a fresh episode: no prior history survives.
            buyer.act(scenario=PrivateScenario(), history=[], round_id=1, max_turns=3)
        prediction_prompts = [x for x in client.prompts if "Predict a SELLER" in x]
        self.assertNotIn("I need $90", prediction_prompts[-1])
        self.assertTrue(all("SECRET" not in x for x in client.prompts))

    def test_planner_uses_prediction(self):
        # Identical candidate paths and posterior, different response predictions.
        s = state()
        paths = np.array([[.5, .6, .8], [.8, .9, 1.]])
        a = OnlinePrediction.parse(json.dumps(prediction(.9)))
        b = OnlinePrediction.parse(json.dumps(prediction(.1)))
        va = OnlineDecisionPlanner(a, s).value_of_schedules(paths, a.posterior, s)
        vb = OnlineDecisionPlanner(b, s).value_of_schedules(paths, b.posterior, s)
        self.assertGreater(np.max(np.abs(va-vb)), .01)

    def test_schema_retry_is_logged_and_bounded(self):
        class RepairClient(FakeClient):
            def __init__(self, always_invalid=False):
                super().__init__(); self.attempts = 0; self.always_invalid = always_invalid

            def generate_messages(self, messages, **kwargs):
                result = super().generate_messages(messages, **kwargs)
                if "Predict a SELLER" in messages[0]["content"]:
                    self.attempts += 1
                    if self.attempts == 1 or self.always_invalid:
                        obj = prediction(); obj['cost_mass'] = [0] * 12
                        result.text = json.dumps(obj)
                return result

        client = RepairClient()
        _, trace = BPGOnlineBuyer(client).act(scenario=PrivateScenario(), history=[], round_id=1, max_turns=3)
        self.assertEqual(client.attempts, 2)
        self.assertEqual(len(trace['bpg']['prediction_validation_errors']), 1)
        self.assertIn('Schema validation failed', trace['bpg']['calls'][1]['prompt'])
        bad = RepairClient(always_invalid=True)
        with self.assertRaisesRegex(ValueError, 'Online prediction invalid'):
            BPGOnlineBuyer(bad).act(scenario=PrivateScenario(), history=[], round_id=1, max_turns=3)
        self.assertEqual(bad.attempts, 2)


if __name__ == "__main__":
    unittest.main()

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from framework import ap_og_residual_20261111_r1 as r


def history(scale=1.):
    return [dict(role=role, round=t, content=f'### {role.upper()}_PRICE(${p*scale:.2f}) ###')
            for t, role, p in [(0, 'buyer', 50), (0, 'seller', 90),
                              (1, 'buyer', 52.63), (1, 'seller', 80),
                              (2, 'buyer', 55.26), (2, 'seller', 74)]]


class Model:
    def __init__(self):
        self.calls = []
    def generate(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        return 'This is a fair price.'


class ResidualTest(unittest.TestCase):
    def test_fallback_matches_real_og_prompt_and_output(self):
        for budget in [100., 100.001, 167.19]:
            for t in [0, 3, 19, 20, 21]:
                for ask in [None, 0., 60., budget+1.]:
                    h = [] if ask is None else [dict(role='seller', round=t, content=f'### SELLER_PRICE(${ask}) ###')]
                    model = Model()
                    agent = SimpleNamespace(buyer_max_price=budget, context={'product_info': 'Item'}, model=model, name='buyer')
                    state = dict(current_round=t, max_rounds=20)
                    actual_og = r.confirmation(r.baseline.make_baseline_respond('og_adapted', 'test', 'test')(agent, h, state))
                    d = r.choose({}, h, budget, t)
                    residual = r.narrate(model, r.baseline.view(agent, h, state), h, d)
                    self.assertEqual(actual_og, residual)
                    self.assertEqual(model.calls[0], model.calls[1])
                    self.assertFalse(d['deviated'])

    def test_gate_uses_paired_advantage_and_preserves_og(self):
        weights = np.array([.5, .5])
        # OG's low-return hypothesis is shared; a robust +2 improvement passes.
        i, _ = r.select(np.array([[0., 90.], [2., 92.], [10., 89.]]), weights)
        self.assertEqual(i, 1)
        # Higher average alone does not pass when a plausible case is worse.
        i, _ = r.select(np.array([[0., 90.], [10., 89.]]), weights)
        self.assertEqual(i, 0)
        i, _ = r.select(np.array([[0., 90.], [10., 89.]]), weights, robust=False)
        self.assertEqual(i, 1)

    def test_shared_continuation_identical_first_actions_identical_values(self):
        d = r.action(55., 100., 74.)
        cs = [dict(name='a', **d), dict(name='b', **d)]
        values = r.paired_rollouts(cs, 74., 100., 3, 20,
                                   np.array([40., 60., 90.]), np.array([.1, .5, .9]), .5)
        np.testing.assert_array_equal(values[0], values[1])

    def test_future_rounds_follow_og(self):
        cs = [dict(name='a', action='OFFER', price=55.)]
        used = []
        original = r.og_offer
        def record(budget, t, horizon):
            used.append(t)
            return original(budget, t, horizon)
        with patch.object(r, 'og_offer', side_effect=record):
            r.paired_rollouts(cs, 74., 100., 3, 20, np.array([40.]), np.array([.5]), .5)
        self.assertEqual(used, list(range(4, 20)))

    def test_public_only_and_bounded_adjustment(self):
        with patch('pathlib.Path.read_text', side_effect=AssertionError('Artifact read')):
            d = r.choose({}, history(), 100., 3)
        self.assertEqual(d['offline_artifacts'], [])
        cs = r.candidates(history(), 100., 3, 20, 74.)
        for c in cs:
            self.assertLessEqual(abs(c['price']-cs[0]['price']), 100*.5/19+.011)
            self.assertLessEqual(c['price'], 100.)
        # With the matched cents, scaling must keep the decision structure.
        a = r.choose({}, history(10), 1000., 3)
        self.assertEqual(d['policy'], a['policy'])
        self.assertAlmostEqual(d['price']*10, a['price'], delta=.06)

    def test_official_terminal_callback_still_evaluates_current_action(self):
        d = r.choose({}, history(), 100., 20, 20)
        self.assertLessEqual(d['price'], 100.)
        cs = [dict(name='terminal', action='ACCEPT', price=74.)]
        v = r.paired_rollouts(cs, 74., 100., 20, 20, np.array([40.]), np.array([.5]), 1.)
        expected = r.core.official_buyer_score(np.array([74.]), np.array([40.]), 100., 21)
        np.testing.assert_allclose(v[0], expected)


if __name__ == '__main__':
    unittest.main()

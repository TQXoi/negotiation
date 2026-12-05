"""No-GPU checks for the fixed-state runner of the closure-control triggers. Nothing here starts a process."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import run_closure_fixed_states_20261121 as r  # noqa: E402
from framework import ap_closure_control_20261121 as c  # noqa: E402
from framework import ap_closure_counterfactual_20261121 as cf  # noqa: E402

HAVE_LOGS = (ROOT/'runs/ap_action_repair_20261120/development').exists()


def thread(bids, asks):
    out = []
    for i, (x, s) in enumerate(zip(bids, asks)):
        out += [dict(role='buyer', round=i, content=f'### BUYER_PRICE(${x}) ###'),
                dict(role='seller', round=i, content=f'### SELLER_PRICE(${s}) ###')]
    return out


class FakeModel:
    def generate(self, prompt, temperature=0., max_tokens=300):
        return 'A fair number.'


class FakeAgent:
    name = 'Buyer'
    buyer_max_price = 100.

    def __init__(self):
        self.model = FakeModel()
        self.context = dict(max_price=100., user_requirement='x', product_info=dict(name='p'),
                            seller1_product_info=dict(name='A'), seller2_product_info=dict(name='B'))


@unittest.skipUnless(HAVE_LOGS, 'logged campaigns not present')
class StateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states = r.build_states()

    def test_states_are_rule_selected_and_tied_to_exact_calls(self):
        self.assertEqual(len(self.states), 31)
        self.assertEqual(len({s['id'] for s in self.states}), 31)
        for s in self.states:
            row = r.rows(s['source_trace'])[s['call_index']]
            self.assertEqual((row['role'], row['round']), ('buyer', s['round']))
            self.assertEqual(r.sha(s['source_trace']), s['source_trace_sha256'])
            self.assertFalse(s['oracle_input_to_policy'])
            self.assertNotIn('analysis_only_private', json.dumps(s))

    def test_arms_and_expected_first_actions(self):
        for s in self.states:
            og, closure = s['expected_first_action']['og'], s['expected_first_action']['closure']
            self.assertNotEqual(og, closure)
            if s['trigger'] == 'switch_after_unconfirmed_accepts':
                self.assertEqual(s['arms'], ['og', 'closure'])
                self.assertNotEqual(closure['seller'], og['seller'])
            else:
                self.assertEqual(s['arms'], ['og', 'closure', 'first_action_then_og'])
                self.assertEqual((closure['action'], og['action']), ('ACCEPT', 'OFFER'))
            self.assertLessEqual(closure['price'], s['budget'])

    def test_plan_stays_inside_the_new_run_directory(self):
        manifest = r.manifest_for(self.states)
        out = r.BASE/'fixed_state_test'
        plan = r.jobs(manifest, out)
        self.assertEqual(sum(j['arm'] == 'replay_check' for j in plan), 31)
        self.assertEqual(sum(j['arm'] != 'replay_check' for j in plan), manifest['budget']['live_branches'])
        for j in plan:
            self.assertTrue(j['dest'].startswith(str(out)))
        state = self.states[0]
        argv, env = r.branch_command(state, 'og', r.SEEDS[0], out/state['id']/'og'/'seed_1', out)
        text = ' '.join(argv)+' '+' '.join(env.values())
        self.assertNotIn('ap_action_repair_20261120', text)
        self.assertNotIn('ap_information_ablation_20261119', text)
        self.assertIn('--child', argv)
        config = r.branch_config(state, 'closure')
        self.assertEqual(config['expected_first_action'], state['expected_first_action']['closure'])
        self.assertTrue(r.branch_config(state, 'replay_check')['replay_all'])
        self.assertFalse(set(r.SEEDS) & {2026112021, 2026112022, 2026112023, 2026112024, 2026112025,
                                        2026111901, 2026111902, 2026111903, 2026112011, 2026112012, 2026112013})


class CounterfactualPolicyTests(unittest.TestCase):
    def live_calls(self, arm, expected, histories, recorded=None):
        rising = thread((50, 52, 54), (70, 75, 80))
        cfg = dict(arm=arm, settings=dict(c.DEFAULTS), public_history=recorded if recorded is not None else rising,
                   round=3, budget=100., expected_first_action=expected)
        saved_factory, saved_choose = c.p.core.make_buyer_respond, c.choose
        decisions = []
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'branch.json').write_text(json.dumps(cfg))
            log = Path(tmp)/'decisions.jsonl'
            try:
                with patch.dict(os.environ, dict(AP_COUNTERFACTUAL_FILE=str(Path(tmp)/'branch.json'), BPG_AP_DECISIONS=str(log))):
                    cf.install_policy()
                    respond = c.p.core.make_buyer_respond('e', 'm', str(ROOT), 'Task5_s1_x', 'only_multi_seller')
                    for t, h in histories:
                        state = dict(conversation_history_seller1=h, conversation_history_seller2=[], current_round=t,
                                     max_rounds=20, instruction='choose')
                        respond(FakeAgent(), [dict(m, content='[Seller 1] '+m['content']) for m in h], state)
                decisions = [json.loads(x)['decision'] for x in log.read_text().splitlines()]
            finally:
                c.p.core.make_buyer_respond, c.choose = saved_factory, saved_choose
        return decisions

    def test_arms_differ_only_as_declared(self):
        rising = thread((50, 52, 54), (70, 75, 80))
        later = thread((50, 52, 54, 80), (70, 75, 80, 90))
        still_rising = thread((50, 52, 54, 56), (70, 75, 80, 85))
        accept = dict(action='ACCEPT', price=80., seller=1)
        offer = dict(action='OFFER', price=c.og_action(rising, 100., 3, 20)['price'], seller=1)
        og = self.live_calls('og', offer, [(3, rising), (4, still_rising)])
        self.assertEqual([d['counterfactual']['kind'] for d in og], ['og', 'og'])
        self.assertEqual([d['triggers'] for d in og], [[], []])
        once = self.live_calls('first_action_then_og', accept, [(3, rising), (4, later)])
        self.assertEqual([d['counterfactual']['kind'] for d in once], ['closure', 'og'])
        self.assertEqual(once[0]['triggers'], ['accept_rising_ask'])
        full = self.live_calls('closure', accept, [(3, rising), (4, later)])
        self.assertEqual([d['counterfactual']['kind'] for d in full], ['closure', 'closure'])
        self.assertEqual([d['counterfactual']['live_call'] for d in full], [0, 1])

    def test_mismatched_state_or_action_is_refused(self):
        rising = thread((50, 52, 54), (70, 75, 80))
        accept = dict(action='ACCEPT', price=80., seller=1)
        with self.assertRaises(AssertionError):
            self.live_calls('closure', accept, [(3, rising)], recorded=rising[:-2])
        with self.assertRaises(AssertionError):
            self.live_calls('closure', dict(accept, price=79.), [(3, rising)])
        with self.assertRaises(AssertionError):
            self.live_calls('og', accept, [(3, rising)])


class SummaryTests(unittest.TestCase):
    def manifest(self, n):
        states = [dict(id=f's{i}', block='unseen_seller', trigger='switch_after_unconfirmed_accepts', task='T', round=5,
                       arms=['og', 'closure']) for i in range(n)]
        states.append(dict(id='q', block='primary', trigger='accept_rising_ask', task='T', round=5,
                           arms=['og', 'closure', 'first_action_then_og']))
        return dict(states=states, seeds=[1, 2], reading={})

    def result(self, score, rounds=10):
        outcome = 'timeout' if score < -2 else 'valid_deal' if score > 0 else 'below_minimum_deal'
        return [dict(seed=s, score=score, outcome=outcome, rounds=rounds) for s in (1, 2)]

    def fill(self, manifest, closure_scores):
        results = {}
        for state, score in zip(manifest['states'][:-1], closure_scores):
            results[(state['id'], 'og')] = self.result(-2.9, 21)
            results[(state['id'], 'closure')] = self.result(score)
        results[('q', 'og')] = self.result(70.)
        results[('q', 'closure')] = self.result(80., 6)
        results[('q', 'first_action_then_og')] = self.result(75.)
        return results

    def test_keep_rule(self):
        m = self.manifest(4)
        a = r.summarise(m, self.fill(m, [80., 80., -2.9, -2.9]))
        entry = a['summary']['unseen_seller/switch_after_unconfirmed_accepts']
        self.assertTrue(a['complete'])
        self.assertEqual((entry['improved'], entry['worsened'], entry['unchanged'], entry['keep']), (2, 0, 2, True))
        self.assertEqual(entry['outcomes']['closure'], dict(valid_deal=4, timeout=4))
        weak = r.summarise(m, self.fill(m, [20., -2.9, -2.9, -2.9]))['summary']['unseen_seller/switch_after_unconfirmed_accepts']
        self.assertFalse(weak['keep'])
        self.assertNotIn('keep', a['summary']['primary/accept_rising_ask'])
        q = next(s for s in a['states'] if s['id'] == 'q')
        self.assertEqual((q['closure_minus_og'], q['first_action_minus_og'], q['first_accept_confirmed']), (10., 5., [True, True]))

    def test_incomplete_states_are_left_out_not_zero_filled(self):
        m = self.manifest(2)
        results = self.fill(m, [80., 80.])
        results[('s1', 'closure')] = results[('s1', 'closure')][:1]
        a = r.summarise(m, results)
        self.assertFalse(a['complete'])
        self.assertEqual(a['summary']['unseen_seller/switch_after_unconfirmed_accepts']['states'], 1)

    def test_execute_refuses_without_servers(self):
        manifest = dict(states=[dict(block='primary')], sources={})
        with patch('urllib.request.urlopen', side_effect=OSError('refused')):
            with self.assertRaises(SystemExit):
                r.preflight(manifest)


if __name__ == '__main__':
    unittest.main()

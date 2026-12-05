"""No-GPU checks for the 2026-11-21 closure-control policy.

Covers trigger logic, exact OG equivalence when no trigger fires, the installed
responder on a fake sequential environment, and a replay of every OG decision
logged by the completed 11/19 and 11/20 campaigns.
"""
import glob
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from framework import ap_action_repair_20261120 as repair
from framework import ap_closure_control_20261121 as c

ROOT = Path(__file__).resolve().parents[1]


def thread(bids, asks, start=0):
    out = []
    for r, (x, s) in enumerate(zip(bids, asks), start):
        out.append(dict(role='buyer', round=r, content=f'offer ### BUYER_PRICE(${x}) ###'))
        out.append(dict(role='seller', round=r, content='no price' if s is None else f'ask ### SELLER_PRICE(${s}) ###'))
    return out


class ThreadStateTests(unittest.TestCase):
    def test_counts_unconfirmed_accepts(self):
        s = c.thread_state(thread((50, 55, 80, 78), (90, 80, 78, 76)))
        self.assertEqual((s['accept_attempts'], s['unconfirmed_accepts'], s['ask']), (2, 2, 76.))

    def test_reply_without_price_is_unconfirmed(self):
        s = c.thread_state(thread((50, 80), (80, None)))
        self.assertEqual((s['accept_attempts'], s['unconfirmed_accepts'], s['ask']), (1, 1, 80.))

    def test_confirmed_accept_is_not_a_failure(self):
        s = c.thread_state(thread((50, 80), (80, 80)))
        self.assertEqual((s['accept_attempts'], s['unconfirmed_accepts']), (1, 0))

    def test_rising_run_counts_only_the_latest_streak(self):
        self.assertEqual(c.thread_state(thread((50, 52, 54, 56), (90, 80, 85, 88)))['rising_run'], 2)
        self.assertEqual(c.thread_state(thread((50, 52, 54, 56), (70, 80, 85, 85)))['rising_run'], 0)
        self.assertEqual(c.thread_state([])['rising_run'], 0)


class ChooseTests(unittest.TestCase):
    def test_og_kind_and_untriggered_closure_equal_legacy_og(self):
        h = thread((50, 55, 60), (90, 85, 80))
        for t in [0, 1, 3, 10, 19, 20]:
            want = c.old.choose(dict(kind='og'), h, 100, t)
            for kind in ['og', 'closure']:
                d = c.choose(dict(kind=kind), {1: h, 2: []}, 1, 100, t)
                self.assertEqual((d['action'], d['price'], d['seller'], d['deviated'], d['triggers']),
                                 (want['action'], want['price'], 1, False, []))

    def test_switch_after_two_unconfirmed_accepts(self):
        dead = thread((50, 55, 80, 78), (90, 80, 78, 76))
        d = c.choose(dict(kind='closure'), {1: dead, 2: []}, 1, 100, 12)
        self.assertEqual((d['seller'], d['triggers'], d['deviated']), (2, ['switch_after_unconfirmed_accepts'], True))
        self.assertEqual((d['action'], d['price']), ('OFFER', c.og_action([], 100, 12, 20)['price']))
        self.assertEqual(d['og_reference'], dict(action='ACCEPT', price=76., seller=1))

    def test_one_unconfirmed_accept_does_not_switch_by_default(self):
        once = thread((50, 55, 80), (90, 80, 78))
        self.assertEqual(c.choose(dict(kind='closure'), {1: once, 2: []}, 1, 100, 3)['seller'], 1)
        self.assertEqual(c.choose(dict(kind='closure', switch_after=1), {1: once, 2: []}, 1, 100, 3)['seller'], 2)

    def test_switch_respects_ablation_and_single_thread(self):
        dead = thread((50, 55, 80, 78), (90, 80, 78, 76))
        self.assertEqual(c.choose(dict(kind='closure', switch=False), {1: dead, 2: []}, 1, 100, 4)['seller'], 1)
        self.assertEqual(c.choose(dict(kind='og'), {1: dead, 2: []}, 1, 100, 4)['seller'], 1)
        d = c.choose(dict(kind='closure'), {None: dead}, None, 100, 4)
        self.assertEqual((d['seller'], d['deviated']), (None, False))

    def test_all_threads_exhausted_falls_back_to_og(self):
        dead = thread((50, 55, 80, 78), (90, 80, 78, 76))
        d = c.choose(dict(kind='closure'), {1: dead, 2: dead}, 1, 100, 4)
        self.assertEqual((d['seller'], d['deviated']), (1, False))

    def test_switch_prefers_lowest_key_among_eligible(self):
        dead = thread((50, 55, 80, 78), (90, 80, 78, 76))
        live2, live3 = thread((60,), (95,), 4), thread((60,), (85,), 5)
        self.assertEqual(c.choose(dict(kind='closure'), {1: dead, 2: live2, 3: live3}, 1, 100, 6)['seller'], 3)
        order = {1: (76., 1), 2: (10., 2), 3: (85., 3)}
        self.assertEqual(c.choose(dict(kind='closure'), {1: dead, 2: live2, 3: live3}, 1, 100, 6, order=order)['seller'], 2)

    def test_rising_ask_is_accepted(self):
        h = thread((50, 52, 54), (70, 75, 80))
        d = c.choose(dict(kind='closure'), {None: h}, None, 100, 3)
        self.assertEqual((d['action'], d['price'], d['triggers']), ('ACCEPT', 80., ['accept_rising_ask']))
        self.assertEqual(d['og_reference']['action'], 'OFFER')
        self.assertFalse(c.choose(dict(kind='closure', rising_accept=False), {None: h}, None, 100, 3)['deviated'])
        self.assertFalse(c.choose(dict(kind='closure', rising_k=3), {None: h}, None, 100, 3)['deviated'])

    def test_rising_ask_guards(self):
        over = thread((50, 52, 54), (95, 100, 105))
        self.assertFalse(c.choose(dict(kind='closure'), {None: over}, None, 100, 3)['deviated'])
        tried = thread((50, 70, 54, 56), (70, 60, 75, 80))
        self.assertEqual(c.thread_state(tried)['accept_attempts'], 1)
        self.assertFalse(c.choose(dict(kind='closure'), {None: tried}, None, 100, 4)['deviated'])
        falling = thread((50, 52, 54), (90, 85, 80))
        self.assertFalse(c.choose(dict(kind='closure'), {None: falling}, None, 100, 3)['deviated'])

    def test_price_never_exceeds_budget(self):
        for asks in [(70, 75, 80), (99, 100, 100.5), (300, 200, 100)]:
            for t in [0, 5, 19, 20]:
                d = c.choose(dict(kind='closure'), {1: thread((50, 52, 54), asks), 2: []}, 1, 100, t)
                self.assertTrue(0 <= d['price'] <= 100)

    def test_settings_validation(self):
        for bad in [dict(kind='response'), dict(kind='closure', min_gain=1), dict(kind='closure', switch_after=0),
                    dict(kind='closure', rising_k=True), dict(kind='closure', switch_after=1.5)]:
            with self.assertRaises(ValueError):
                c.settings(bad)
        with self.assertRaises(ValueError):
            c.choose(dict(kind='closure'), {1: []}, 2, 100, 0)
        with self.assertRaises(ValueError):
            c.choose(dict(kind='closure'), {1: []}, 1, 0, 0)

    def test_no_file_reads(self):
        with patch('pathlib.Path.read_text', side_effect=AssertionError('offline read')):
            c.choose(dict(kind='closure'), {1: thread((50, 55, 80, 78), (90, 80, 78, 76)), 2: []}, 1, 100, 4)

    def test_route_guard_matches_official_parser_order(self):
        self.assertTrue(c.routes_elsewhere('I want to negotiate with seller 1. Seller 2 quoted less.', 1))
        self.assertTrue(c.routes_elsewhere('seller 2, unlike the third seller', 2))
        self.assertFalse(c.routes_elsewhere('I want to negotiate with seller 2. Earlier seller 1 said no.', 2))
        self.assertFalse(c.routes_elsewhere('I want to negotiate with seller 1.', 1))


class FakeModel:
    def __init__(self, reply='A fair number for both of us.'):
        self.reply, self.prompts = reply, []

    def generate(self, prompt, temperature=0., max_tokens=300):
        self.prompts.append(prompt)
        return self.reply


class FakeAgent:
    name = 'Buyer'
    buyer_max_price = 100.

    def __init__(self, model):
        self.model = model
        self.context = dict(max_price=100., user_requirement='a phone', product_info=dict(name='combined'),
                            seller1_product_info=dict(name='phone A'), seller2_product_info=dict(name='phone B'))


def sequential_call(h1, h2, t):
    combined = [dict(m, content='[Seller 1] '+m['content']) for m in h1]+[dict(m, content='[Seller 2] '+m['content']) for m in h2]
    state = dict(conversation_history_seller1=h1, conversation_history_seller2=h2, current_round=t,
                 max_rounds=20, instruction='choose one seller')
    return combined, state


class InstallTests(unittest.TestCase):
    def run_policy(self, module, config, h1, h2, t, reply='A fair number for both of us.'):
        saved = c.p.core.make_buyer_respond
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp)/'decisions.jsonl'
            try:
                with patch.dict(os.environ, dict(BPG_AP_DECISIONS=str(log))):
                    module.install(config)
                    respond = c.p.core.make_buyer_respond('endpoint', 'model', str(ROOT), 'Task5_s1_x', 'only_multi_seller')
                    model = FakeModel(reply)
                    history, state = sequential_call(h1, h2, t)
                    text = respond(FakeAgent(model), history, state)
            finally:
                c.p.core.make_buyer_respond = saved
            return text, model.prompts, json.loads(log.read_text().splitlines()[-1])

    def test_untriggered_turn_is_byte_identical_to_the_frozen_og_arm(self):
        h1 = thread((50, 52.63, 55.26), (90, 85, 80))
        for t in [3, 12]:
            want = self.run_policy(repair, dict(id='og', kind='og'), h1, [], t)
            for kind in ['og', 'closure']:
                got = self.run_policy(c, dict(id=kind, kind=kind), h1, [], t)
                self.assertEqual(got[0], want[0])
                self.assertEqual(got[1], want[1])
                self.assertFalse(got[2]['decision']['route_guard'])

    def test_switch_addresses_the_other_seller_with_its_own_thread_and_product(self):
        dead = thread((50, 55, 80, 78), (90, 80, 78, 76))
        text, prompts, row = self.run_policy(c, dict(id='closure', kind='closure'), dead, [], 4)
        self.assertTrue(text.startswith('I want to negotiate with seller 2. '))
        self.assertIn('phone B', prompts[0])
        self.assertNotIn('phone A', prompts[0])
        self.assertIn('(no messages yet)', prompts[0])
        self.assertEqual(row['public_history'], [])
        self.assertEqual(row['decision']['seller'], 2)
        self.assertEqual(row['decision']['offline_artifacts'], [])
        self.assertFalse(row['oracle_used'])
        self.assertEqual(c.p.core.msg_price(text), c.og_action([], 100, 4, 20)['price'])

    def test_route_guard_replaces_a_message_that_would_misroute(self):
        dead = thread((50, 55, 80, 78), (90, 80, 78, 76))
        back = thread((60.53,), (95,), 4)+thread((63.16, 95), (95, 97), 5)
        text, _, row = self.run_policy(c, dict(id='closure', kind='closure', switch_after=1), dead[:6], back, 7,
                                       reply='Seller 2 would not confirm, so I am back.')
        self.assertTrue(row['decision']['route_guard'])
        self.assertEqual(row['decision']['seller'], 1)
        self.assertFalse(c.routes_elsewhere(text, 1))
        self.assertEqual(c.p.core.msg_price(text), row['decision']['price'])


class LoggedOGReplayTests(unittest.TestCase):
    """Every OG decision the two completed campaigns logged must be reproduced exactly."""

    def rows(self):
        pattern = str(ROOT/'runs'/'ap_*_2026111[9]*'/'**'/'og'/'**'/'decisions.jsonl')
        files = glob.glob(pattern, recursive=True)+glob.glob(
            str(ROOT/'runs'/'ap_action_repair_20261120'/'**'/'og'/'**'/'decisions.jsonl'), recursive=True)
        for f in sorted(set(files)):
            for line in Path(f).read_text().splitlines():
                yield f, json.loads(line)

    def test_replay(self):
        n = fired = 0
        for f, x in self.rows():
            d = x['decision']
            if d.get('policy') != 'og' or d.get('deviated'):
                continue
            task = x['task']
            sellers = 1 if task.startswith(('Task1_', 'Task2_')) else 3 if 'three_seller' in task else 2
            legacy = None if sellers == 1 else 1
            dialogues = {legacy: x['public_history']} if sellers == 1 else {
                i: x['public_history'] if i == 1 else [] for i in range(1, sellers+1)}
            horizon = x.get('horizon', 20)
            for config in [dict(kind='og'), dict(kind='closure', switch=False, rising_accept=False)]:
                got = c.choose(config, dialogues, legacy, x['pmax'], x['round'], horizon)
                self.assertEqual((got['action'], got['price'], got['seller']), (d['action'], d['price'], legacy), f)
            full = c.choose(dict(kind='closure'), dialogues, legacy, x['pmax'], x['round'], horizon)
            if full['triggers']:
                fired += 1
                self.assertTrue(full['deviated'])
            else:
                self.assertEqual((full['action'], full['price'], full['seller']), (d['action'], d['price'], legacy), f)
            n += 1
        if n == 0:
            self.skipTest('No logged OG decisions available')
        self.assertGreater(n, 1000)
        self.assertGreater(fired, 0)


if __name__ == '__main__':
    unittest.main()

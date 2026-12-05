"""No-GPU checks for the closure-control development campaign runner. Nothing here starts a process."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
import run_closure_dev_20261121 as d  # noqa: E402


def analysis(switch, rising, complete=True):
    return dict(complete=complete, summary={
        'unseen_seller/switch_after_unconfirmed_accepts': dict(keep=switch),
        'unseen_seller/accept_rising_ask': dict(keep=rising), 'primary/accept_rising_ask': dict(states=3)})


def manifest(arms):
    tasks = d.task_list()
    return dict(arms=arms, blocks=d.BLOCKS, seeds=d.SEEDS, tasks=tasks, reading=d.READING, buyer=d.fixed.BUYER, sellers=d.fixed.SELLERS,
                smoke=dict(seed=d.SMOKE_SEED, tasks=d.SMOKE_TASKS, arms=['og', 'closure'], block='unseen_seller'))


class ArmTests(unittest.TestCase):
    def test_arms_follow_the_keep_rule(self):
        kept, arms = d.arms_from_fixed_state(analysis(True, True))
        self.assertEqual([a['id'] for a in arms], ['og', 'closure', 'closure_switch_only', 'closure_rising_only', 'r1_semantic_online'])
        self.assertEqual((arms[1]['switch'], arms[1]['rising_accept']), (True, True))
        kept, arms = d.arms_from_fixed_state(analysis(False, True))
        self.assertEqual(([a['id'] for a in arms], kept), (['og', 'closure', 'r1_semantic_online'], ['rising_accept']))
        self.assertEqual((arms[1]['switch'], arms[1]['rising_accept']), (False, True))
        kept, arms = d.arms_from_fixed_state(analysis(True, False))
        self.assertEqual((arms[1]['switch'], arms[1]['rising_accept']), (True, False))
        for arm in arms[:2]:
            d.c.settings({k: v for k, v in arm.items() if k != 'wrapper'})

    def test_no_campaign_without_a_kept_trigger_or_a_complete_analysis(self):
        with self.assertRaises(SystemExit):
            d.arms_from_fixed_state(analysis(False, False))
        with self.assertRaises(SystemExit):
            d.arms_from_fixed_state(analysis(True, True, complete=False))


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.m = manifest(d.arms_from_fixed_state(analysis(True, True))[1])
        self.out = d.BASE/'development_test'
        self.jobs = d.plan(self.m, self.out)

    def test_task_set_and_isolation(self):
        self.assertEqual(len(self.m['tasks']), 28)
        self.assertEqual({t.split('/')[0] for t in self.m['tasks']}, set(d.FAMILIES))
        development = [j for j in self.jobs if j['phase'] == 'development']
        self.assertEqual(len(development), 5*2*2)
        self.assertEqual([j['arm'] for j in self.jobs[:2]], ['og', 'closure'])
        for j in self.jobs:
            text = ' '.join(j['argv'])+' '+' '.join(j['env'].values())
            self.assertTrue(j['dest'].startswith(str(self.out)))
            self.assertNotIn('ap_action_repair_20261120/', text.replace('agenticpay_action_repair_repro_20261120', ''))
            self.assertNotIn('fixed_state', text)
            keys = j['argv'][j['argv'].index('--tasks')+1].split(',')
            self.assertEqual(len(keys), j['expected'])
            self.assertTrue(all(k.startswith('/') for k in keys))
        self.assertFalse({d.SMOKE_SEED, *d.SEEDS} & {2026112131, 2026112132, 2026112021, 2026112022, 2026112023, 2026112024, 2026112025})

    def test_task_keys_do_not_match_the_multi_buyer_families(self):
        import glob
        every = glob.glob(str(d.PAPER/'agenticpay/examples/*/Task*.py'))
        keys = ['/'+t for t in self.m['tasks']]
        matched = [p for p in every if any(k in p for k in keys)]
        self.assertEqual(len(matched), 28)
        self.assertFalse([p for p in matched if 'multi_buyer' in p])

    def test_previous_version_uses_its_own_frozen_wrapper(self):
        r1 = next(j for j in self.jobs if j['arm'] == 'r1_semantic_online')
        self.assertTrue(r1['argv'][1].endswith('agenticpay_action_repair_repro_20261120.py'))
        og = next(j for j in self.jobs if j['arm'] == 'og' and j['phase'] == 'development')
        self.assertTrue(og['argv'][1].endswith('agenticpay_closure_control_repro_20261121.py'))


class SummaryTests(unittest.TestCase):
    def episodes(self, m, llama_gain, qwen_gain=0.):
        out = []
        for block, gain in [('unseen_seller', llama_gain), ('primary', qwen_gain)]:
            for i, t in enumerate(m['tasks']):
                family, task = t[:-3].split('/')
                for seed in m['seeds']:
                    out.append(dict(block=block, arm='og', seed=seed, family=family, task=task, score=50., outcome='valid_deal', triggers=[], deviated=False))
                    fired = i % 2 == 0
                    out.append(dict(block=block, arm='closure', seed=seed, family=family, task=task, score=50.+(2*gain if fired else 0.),
                                    outcome='valid_deal', triggers=['accept_rising_ask'] if fired else [], deviated=fired))
        return out

    def test_verdict_and_decomposition(self):
        m = manifest(d.arms_from_fixed_state(analysis(False, True))[1])
        a = d.summarise(m, self.episodes(m, 10.))
        entry = a['blocks']['unseen_seller']['closure']
        self.assertAlmostEqual(entry['difference'], 10.)
        self.assertEqual((entry['improved'], entry['worsened'], entry['unchanged']), (14, 0, 14))
        self.assertEqual((entry['episodes_with_trigger'], entry['non_deviating_not_equal_to_og']), (28, 0))
        self.assertAlmostEqual(entry['deviating_mean_difference'], 20.)
        self.assertGreater(entry['interval'][0], 0)
        self.assertTrue(a['verdict']['positive_development_result'])
        self.assertFalse(d.summarise(m, self.episodes(m, 2.))['verdict']['positive_development_result'])
        self.assertFalse(d.summarise(m, self.episodes(m, 10., -5.))['verdict']['positive_development_result'])

    def test_incomplete_arm_gives_no_verdict(self):
        m = manifest(d.arms_from_fixed_state(analysis(False, True))[1])
        eps = [e for e in self.episodes(m, 10.) if not (e['block'] == 'primary' and e['arm'] == 'closure' and e['task'].startswith('Task9'))]
        a = d.summarise(m, eps)
        self.assertIsNone(a['verdict'])
        self.assertFalse(a['blocks']['primary']['closure']['complete'])

    def test_bootstrap_is_deterministic_and_respects_clusters(self):
        diffs, clusters = [10., 10., -10., -10.], ['a', 'a', 'b', 'b']
        self.assertEqual(d.bootstrap_interval(diffs, clusters), d.bootstrap_interval(diffs, clusters))
        self.assertEqual(d.bootstrap_interval(diffs, clusters), [-10., 10.])


if __name__ == '__main__':
    unittest.main()

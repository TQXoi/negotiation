import unittest
from unittest.mock import patch
import numpy as np
from framework import ap_information_ablation_20261119 as a
from framework import ap_reaction_repair_20261112 as old


def history(asks=(80,76,72),bids=(50,53,55)):
    return [dict(role=role,round=t,content=f'### {role.upper()}_PRICE(${v:.2f}) ###')
            for t,(x,y) in enumerate(zip(bids,asks)) for role,v in [('buyer',x),('seller',y)]]

class InformationTest(unittest.TestCase):
    def test_static_keeps_prior_and_response_weights(self):
        h=history();d=a.choose(dict(kind='adaptive',update=False),h,100,3,scale=100)
        self.assertEqual(d['belief']['observations'],0)
        self.assertEqual(d['public_observations'],2)
        self.assertEqual(d['reason'],'bounded_policy_search')
        self.assertTrue(np.allclose(d['belief']['cost_probabilities'],np.ones(126)/126))
        self.assertEqual(d['belief']['p_agree_equal_above_below'],[.5,.1,.05])
    def test_shared_bank_identical_for_all_four_sources(self):
        h=history();p=np.exp(-.5*((a.p.core.R_GRID-.4)/.05)**2)
        banks=[]
        for prior in (None,p):
            for update in (False,True):
                d=a.choose(dict(kind='adaptive',update=update),h,100,3,scale=100,prior=prior)
                banks.append([(c['policy'],c['first_offer'],c['floor']) for c in d['candidates']])
                self.assertTrue(all(c['first_offer']<=a.p.og_offer(100,3,20)+5.001 for c in d['candidates']))
        self.assertTrue(all(b==banks[0] for b in banks))
    def test_native_bridge_matches_old_policy(self):
        rng=np.random.default_rng(19)
        for t in [1,3,10,19,20]:
            for _ in range(10):
                h=history(asks=rng.uniform(40,120,3),bids=rng.uniform(40,100,3))[:2*t]
                p=rng.random(126)
                x=a.choose(dict(kind='adaptive',update=True,bank='native'),h,100,t,scale=100,prior=p)
                y=old.choose(dict(kind='adaptive',repair='bounded'),h,100,t,scale=100,prior=p)
                self.assertEqual((x['action'],x['price']),(y['action'],y['price']))
                if 'candidates' in y:self.assertEqual(x['candidates'],y['candidates'])
    def test_training_free_no_files(self):
        with patch('pathlib.Path.read_text',side_effect=AssertionError('offline read')):
            d=a.choose(dict(kind='adaptive',update=True),history(),100,3)
            self.assertEqual(d['cost_prior'],'uniform')
    def test_fixed_action_evaluator_duplicate_invariance(self):
        h=history();cs=a.action_candidates(h,100,3)
        vals=a.evaluate_actions(cs+[cs[0]],h,100,3,20,100,None,True)
        self.assertAlmostEqual(vals[0],vals[-1]);self.assertTrue(np.isfinite(vals).all())
        self.assertLessEqual(len(cs),4)

if __name__=='__main__':unittest.main()

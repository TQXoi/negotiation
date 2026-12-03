import json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from framework import ap_action_repair_20261120 as a


def history(asks=(90,85,80),bids=(50,55,60)):
    out=[]
    for r,(x,s) in enumerate(zip(bids,asks)):
        out += [dict(role='buyer',round=r,content=f'### BUYER_PRICE(${x}) ###'),
                dict(role='seller',round=r,content=f'### SELLER_PRICE(${s}) ###')]
    return out

class RepairTests(unittest.TestCase):
    def test_og_exact_legacy(self):
        for t in [0,1,3,19,20]:
            h=history()
            x=a.choose(dict(kind='og'),h,100,t)
            y=a.old.choose(dict(kind='og'),h,100,t)
            self.assertEqual(x,y)
    def test_explicit_offer_not_collapsed(self):
        h=history((80,65,50));cs=a.old.action_candidates(h,100,3)
        i=next(i for i,c in enumerate(cs) if c['name']=='protected_offer')
        values=[0.]*len(cs);values[i]=10.
        with patch.object(a.old,'evaluate_actions',return_value=values):
            d=a.choose(dict(kind='semantic'),h,100,3)
        self.assertEqual(d['action'],'OFFER');self.assertGreater(d['price'],50)
        self.assertEqual(d['price'],cs[i]['price'])
    def test_no_artifact_reads(self):
        with patch('pathlib.Path.read_text',side_effect=AssertionError('offline read')):
            for kind in ['semantic','response']:
                self.assertTrue(np.isfinite(a.choose(dict(kind=kind),history(),100,3)['predicted_gain']))
    def test_posterior_responds_to_repricing(self):
        up=history((60,65,70,75),(50,60,65,70))
        down=history((85,80,75,70),(50,55,60,65))
        bu=a.response_belief(up,100,True)[-1]
        bd=a.response_belief(down,100,True)[-1]
        self.assertGreater(bu['probability_upward_drift'],bd['probability_upward_drift'])
        self.assertGreater(bu['drift_mean'],bd['drift_mean'])
        self.assertEqual(a.response_belief(up,100,False)[-1],a.response_belief(down,100,False)[-1])
    def test_common_continuation_duplicate_invariance(self):
        h=history();cs=a.old.action_candidates(h,100,3)
        v,info=a.response_values(cs+[cs[0]],h,100,3,20,125,True)
        self.assertAlmostEqual(v[0],v[-1]);self.assertTrue(np.isfinite(v).all())
    def test_budget_and_terminal_boundaries(self):
        rng=np.random.default_rng(20261120)
        for _ in range(20):
            h=history(rng.uniform(10,140,3),rng.uniform(0,100,3))
            for t in [3,19,20]:
                d=a.choose(dict(kind='response'),h,100,t)
                self.assertTrue(0<=d['price']<=100)
                self.assertTrue(np.isfinite(d['predicted_gain']))
    def test_posterior_normalized(self):
        _,_,w,info=a.response_belief(history(),100)
        self.assertAlmostEqual(float(w.sum()),1.)
        self.assertTrue(np.all(w>=0));self.assertEqual(info['observations'],2)
    def test_actual_diagnostic_candidates_and_no_hidden_inputs(self):
        m=json.loads(Path('runs/ap_information_ablation_20261119/diagnostics/manifest.json').read_text())
        for s in m['states']:
            for kind in ['semantic','response']:
                d=a.choose(dict(kind=kind),s['public_history'],s['budget'],s['round'],s['horizon'],s['scale'])
                self.assertTrue(any((c['action'],c['price'])==(d['action'],d['price']) for c in d['candidates']))
                self.assertNotIn('diagnostic_label_only',d)

if __name__=='__main__':unittest.main()

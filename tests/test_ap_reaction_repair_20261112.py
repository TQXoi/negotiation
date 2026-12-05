import unittest
import numpy as np
from framework import ap_reaction_repair_20261112 as r


def drift_history(delta):
    asks=[80.,80.+delta,80.+2*delta]
    bids=[50.,80.,80.+delta]
    return [dict(role=role,round=t,content=f'### {role.upper()}_PRICE(${p:.2f}) ###')
            for t,(x,a) in enumerate(zip(bids,asks)) for role,p in [('buyer',x),('seller',a)]]


class RepairTest(unittest.TestCase):
    def test_intercept_is_based_on_repeated_failed_confirmation(self):
        for delta in [1.,-1.]:
            h=drift_history(delta);fit=r.repricing(h,100.)
            self.assertEqual(fit['drift'],delta)
            self.assertIsNone(r.repricing(h[:-2],100.))
            self.assertIsNone(r.repricing(drift_history(0.),100.))

    def test_prediction_changes_offer_in_direction_of_observed_drift(self):
        p=np.exp(-.5*((r.previous.core.R_GRID-.4)/.05)**2)
        for delta in [1.,-1.]:
            h=drift_history(delta)
            d=r.choose(dict(kind='adaptive',repair='intercept'),h,100.,3,scale=100.,prior=p)
            self.assertEqual(d['reason'],'persistent_public_repricing')
            self.assertEqual(d['action'],'OFFER')
            self.assertGreater((d['price']-(80+2*delta))*delta,0.)

    def test_expensive_prior_blocks_invalid_intercept(self):
        p=np.exp(-.5*((r.previous.core.R_GRID-1.1)/.02)**2)
        self.assertIsNone(r.intercept(drift_history(-1.),100.,3,20,100.,p,{}))

    def test_bounded_search_preserves_probe_and_caps_every_future_offer(self):
        config=dict(kind='adaptive',repair='bounded')
        h=drift_history(1.)
        d=r.choose(config,h[:2],100.,1)
        og=r.choose(dict(kind='og'),h[:2],100.,1)
        self.assertEqual(d['price'],og['price'])
        d=r.choose(config,h,100.,3)
        self.assertLessEqual(d['price'],r.previous.og_offer(100.,3,20)+5.01)
        self.assertTrue(all(c['first_offer']<=r.previous.og_offer(100.,3,20)+5.001 for c in d['candidates']))

    def test_no_prior_files_loaded_by_public_intercept(self):
        from unittest.mock import patch
        with patch('pathlib.Path.read_text',side_effect=AssertionError('Unexpected artifact read')):
            r.choose(dict(kind='adaptive',repair='intercept'),drift_history(-1.),100.,3)


if __name__=='__main__':unittest.main()

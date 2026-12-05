import unittest
import numpy as np
from framework.ap_public_portfolio_20261110 import choose,infer

def history(scale=1):
    return [dict(role=role,round=t,content=f'### {role.upper()}_PRICE(${p*scale:.2f}) ###')
            for t,role,p in [(0,'buyer',35),(0,'seller',90),(1,'buyer',40),(1,'seller',80),(2,'buyer',45),(2,'seller',74)]]

class PublicPortfolioTest(unittest.TestCase):
    def test_public_evidence_distinguishes_concessions(self):
        h=history();m,r,w,peq,n=infer(h,100)
        self.assertGreater(n,0);self.assertAlmostEqual(w.sum(),1.)
        stagnant=[{**row,'content':'### SELLER_PRICE($90.00) ###'} if row['role']=='seller' else row for row in h]
        _,rr,ww,_,_=infer(stagnant,100)
        self.assertGreater(float(r@w),float(rr@ww))
    def test_scale_equivariance_and_budget(self):
        for risk in [0.,.35]:
            c=dict(kind='public',risk_weight=risk)
            a=choose(c,history(),100,3);b=choose(c,history(10),1000,3)
            self.assertEqual(a['policy'],b['policy']);self.assertAlmostEqual(a['price']*10,b['price'],delta=.06)
            self.assertLessEqual(a['price'],100);self.assertEqual(a['offline_artifacts'],[])
    def test_last_round_and_expensive_ask(self):
        for t in [0,19]:
            h=[dict(role='seller',round=t,content='### SELLER_PRICE($140.00) ###')]
            d=choose(dict(kind='public'),h,100,t)
            self.assertEqual(d['action'],'OFFER');self.assertLessEqual(d['price'],100)
    def test_no_checkpoints(self):
        from unittest.mock import patch
        with patch('pathlib.Path.read_text',side_effect=AssertionError('Unexpected artifact read')):
            choose(dict(kind='public'),history(),100,3)

if __name__=='__main__':unittest.main()

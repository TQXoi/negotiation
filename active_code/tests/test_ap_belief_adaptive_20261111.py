import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import requests

from framework import ap_belief_adaptive_20261111 as a
from framework.ap_request_cache_20261111 import install as cache_install


def history(asks):
    return [dict(role=role,round=t,content=f'### {role.upper()}_PRICE(${x:.2f}) ###')
            for t,v in enumerate(asks) for role,x in [('buyer',50+2*t),('seller',v)]]


def prior(mean):
    return np.exp(-.5*((a.core.R_GRID-mean)/.04)**2)


class AdaptiveTest(unittest.TestCase):
    def test_prior_changes_real_action_and_can_decline_cheap_invalid_ask(self):
        h=history([65,55,45]); config=dict(kind='adaptive')
        low=a.choose(config,h,100,3,scale=100,prior=prior(.3))
        high=a.choose(config,h,100,3,scale=100,prior=prior(.8))
        self.assertEqual(low['action'],'ACCEPT')
        self.assertEqual(high['action'],'OFFER')
        self.assertGreater(high['price'],45.)
        self.assertGreater(high['price'],low['price'])

    def test_seller_reactions_change_action_under_identical_cost_prior(self):
        moving=a.choose(dict(kind='adaptive'),history([90,85,80]),100,3,scale=100,prior=prior(.8))
        stagnant=a.choose(dict(kind='adaptive'),history([90,90,90]),100,3,scale=100,prior=prior(.8))
        self.assertNotEqual(moving['price'],stagnant['price'])
        self.assertLess(moving['price'],stagnant['price'])
        self.assertGreater(moving['belief']['rate_mean'],stagnant['belief']['rate_mean'])

    def test_unreliable_quotes_do_not_force_reservation_prior_down(self):
        *_,info=a.belief(history([65,55,45]),100,100,prior(.8),True)
        self.assertGreater(info['anchoring_probability'],.9)
        self.assertGreater(info['cost_mean'],70.)

    def test_frozen_belief_and_no_artifact_reads_in_uniform_branch(self):
        with patch('pathlib.Path.read_text',side_effect=AssertionError('Unexpected artifact read')):
            x=a.belief(history([90,80,70]),100,100,None,False)[-1]
            y=a.belief(history([70,70,70]),100,100,None,False)[-1]
            self.assertEqual(x,y)
            a.choose(dict(kind='adaptive'),history([90,80,70]),100,3)

    def test_terminal_callback_and_exact_og_control(self):
        for t in [0,19,20,21]:
            d=a.choose(dict(kind='og'),history([90,80,70]),100,t)
            expected=a.action(a.og_offer(100,t,20),100,70)
            self.assertEqual({k:d[k] for k in expected},expected)
            d=a.choose(dict(kind='adaptive'),history([90,80,70]),100,t)
            self.assertTrue(0<=d['price']<=100)

    def test_policy_bank_has_meaningful_first_action_variation(self):
        h=history([90,85,80]);info=a.belief(h,100,100,prior(.8))[-1]
        rows=a.policies(h,100,3,20,info)
        self.assertGreaterEqual(len({round(float(r[1][0]),2) for r in rows}),4)

    def test_cache_keys_include_seed_and_model(self):
        calls=[]
        def fake(session,url,*args,**kwargs):
            calls.append(kwargs['json']);r=requests.Response();r.status_code=200
            r._content=json.dumps(dict(choices=[dict(message=dict(content=str(len(calls))))])).encode()
            return r
        with TemporaryDirectory() as directory,patch.object(requests.Session,'post',fake),patch.dict(os.environ,{'AP_CACHE_AUDIT':directory+'/audit.jsonl'}):
            cache_install(directory+'/cache')
            s=requests.Session();payload=dict(model='a',seed=1,messages=[])
            x=s.post('http://localhost/chat/completions',json=payload).json()
            y=s.post('http://localhost/chat/completions',json=payload).json()
            self.assertEqual(x,y)
            s.post('http://localhost/chat/completions',json={**payload,'seed':2})
            s.post('http://localhost/chat/completions',json={**payload,'model':'b'})
            self.assertEqual(len(calls),3)
            events=[json.loads(l) for l in Path(directory+'/audit.jsonl').read_text().splitlines()]
            self.assertEqual([e['hit'] for e in events],[False,True,False,False])


if __name__=='__main__':
    unittest.main()

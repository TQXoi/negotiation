import concurrent.futures
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
import numpy as np
from experiments.slm_harness.agent import ARMS,HarnessBuyer
from experiments.slm_harness.core import Action,PublicState,ResponseBelief,structured_candidates,merge_proposals,protocol_validate,public_talk
from experiments.slm_harness.transport import Ledger,Limits,Client,BudgetExceeded,ModelFailure,validate_owned_endpoint
from experiments.slm_harness.data import immutable_json
from experiments.slm_harness.metrics import paired_interval,calibration
from experiments.slm_harness.runner import run_lock

PROFILE=dict(model='fixture',endpoint='http://127.0.0.1:18741/v1')
CTX=dict(campaign_seed=7,item='test',persona='neutral',rollout=0)
STATE=PublicState('test','Public item',100.,120.,1,6)

class PoisonScenario:
    item_id='test';title='Public item';buyer_budget=100;reference_price=120
    @property
    def seller_cost(self):raise AssertionError('Private cost was accessed')
    @property
    def raw(self):raise AssertionError('Private raw was accessed')

class PublicBoundaryTests(unittest.TestCase):
    def test_private_thought_never_public_including_malformed(self):
        for raw in ('Thought: secret cost 73','<think>secret cost 73','Thought: secret\nAction: [SELL] $90'):
            self.assertEqual(public_talk(raw),'')
        self.assertEqual(public_talk('Thought: secret\nTalk: Public offer.\nAction: [SELL] $90'),'Public offer.')
        history=[dict(role='seller',round=1,message='Thought: secret cost 73\nTalk: Offer.\nAction: [SELL] $90',action=dict(action='offer',price=90))]
        state=PublicState.from_simple(PoisonScenario(),history,2,6)
        self.assertNotIn('secret',json.dumps(state.prompt_view()))
        history[0]['message']='Thought: completely different truth\nTalk: Offer.\nAction: [SELL] $90'
        self.assertEqual(state,PublicState.from_simple(PoisonScenario(),history,2,6))





class TransportTests(unittest.TestCase):
    def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
    def ledger(self,**kwargs):return Ledger(Path(self.tmp.name)/'ledger.sqlite',Limits(**kwargs))

    def test_singleflight_and_persistent_budget(self):
        ledger=self.ledger(calls=1);counter=[]
        def perform():counter.append(1);time.sleep(.03);return dict(ok=True)
        def invoke():return ledger.invoke('key',{},100,20,perform)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:results=list(pool.map(lambda _:invoke(),range(4)))
        self.assertEqual(len(counter),1);self.assertEqual(sum(not x[1] for x in results),1)
        again=self.ledger(calls=1);self.assertTrue(again.invoke('key',{},100,20,perform)[1])
        with self.assertRaises(BudgetExceeded):again.invoke('second',{},100,20,perform)
        self.assertEqual(len(counter),1)

    def test_failed_call_not_refunded_or_retried(self):
        ledger=self.ledger(calls=1)
        def fail():raise TimeoutError('fixture timeout')
        with self.assertRaises(ModelFailure):ledger.invoke('failed',{},20,10,fail)
        with self.assertRaises(ModelFailure):ledger.invoke('failed',{},20,10,lambda: {'ok':True})
        with self.assertRaises(BudgetExceeded):ledger.invoke('new',{},20,10,lambda: {'ok':True})
        self.assertEqual(ledger.summary()['physical_requests'],1)

    def test_seed_and_cache_identity_ignore_arm_but_not_rollout(self):
        ledger=self.ledger()
        a=Client(ledger,PROFILE,dict(CTX,arm='a'));b=Client(ledger,PROFILE,dict(CTX,arm='b'))
        a.ask('direct',STATE.prompt_view());b.ask('direct',STATE.prompt_view())
        self.assertEqual(a.stats[0]['key'],b.stats[0]['key']);self.assertTrue(b.stats[0]['cache_hit'])
        c=Client(ledger,PROFILE,dict(CTX,rollout=1));c.ask('direct',STATE.prompt_view())
        self.assertNotEqual(a.stats[0]['key'],c.stats[0]['key'])

    def test_context_refused_before_reservation(self):
        ledger=self.ledger(input_tokens_per_call=20);client=Client(ledger,PROFILE,dict(CTX))
        with self.assertRaises(BudgetExceeded):client.ask('direct',STATE.prompt_view())
        self.assertEqual(ledger.summary()['physical_requests'],0)

    def test_unowned_endpoints_refused(self):
        for p,m in ((dict(PROFILE,endpoint='https://api.example.com/v1'),{}),(PROFILE,{})):
            with self.assertRaises(ValueError):validate_owned_endpoint(p,m)

    def test_manifest_and_process_lock(self):
        path=Path(self.tmp.name)/'manifest.json';immutable_json(path,dict(a=1));immutable_json(path,dict(a=1))
        with self.assertRaises(ValueError):immutable_json(path,dict(a=2))
        with run_lock(self.tmp.name):
            with self.assertRaises(RuntimeError):
                with run_lock(self.tmp.name):pass



class EvaluationTests(unittest.TestCase):
    def test_item_cluster_not_turn_pseudoreplication(self):
        left={(i,'neutral',r):float(i+1) for i in range(2) for r in range(4)};right={k:0. for k in left}
        p=paired_interval(left,right);self.assertEqual(p['paired_items'],2);self.assertEqual(p['paired_episodes'],8);self.assertEqual(p['item_weighted_mean_delta'],1.5)
        right.pop((0,'neutral',0));self.assertEqual(paired_interval(left,right)['omitted_left'],1)
        self.assertEqual(calibration([])['n'],0)



    def test_casino_boundary_and_protocol(self):
        from experiments.slm_harness.casino import CasinoBuyer,strict_action
        class P:
            pool={'Food':3,'Water':3,'Firewood':3};p1_values={'Food':3,'Water':4,'Firewood':5}
            @property
            def p2_values(self):raise AssertionError('Leaked opponent private preference')
        class C:
            context={}
            def ask(self,task,*args,**kwargs):return '{"talk":"Please consider this proposal."}'
        a,t=CasinoBuyer('casino_ev',C()).act(scenario=P(),history=[],round_id=1,max_rounds=6)
        self.assertEqual(len(t['candidates']),65);self.assertEqual(a.type,'offer')
        with self.assertRaises(ValueError):strict_action(dict(type='offer',allocation={'Food':4,'Water':0,'Firewood':0}),P.pool,[],'buyer')
        with self.assertRaises(ValueError):strict_action(dict(type='accept'),P.pool,[],'buyer')


class ReplayTests(unittest.TestCase):

    def test_http_request_shape_and_truncation_failure(self):
        from unittest.mock import patch
        import io
        with tempfile.TemporaryDirectory() as d:
            ledger=Ledger(Path(d)/'db',Limits())
            ownership=dict(purpose='slm-harness-phase1',status='ready',servers=[dict(endpoint=PROFILE['endpoint'],served_model=PROFILE['model'],model_fingerprint='fixture')])
            client=Client(ledger,PROFILE,dict(CTX),'live',ownership)
            seen=[]
            def urlopen(req,timeout):
                seen.append(json.loads(req.data));return io.BytesIO(json.dumps(dict(choices=[dict(message=dict(content='{}'),finish_reason='length')],usage=dict(prompt_tokens=5,completion_tokens=20))).encode())
            with patch('urllib.request.urlopen',urlopen):
                with self.assertRaises(ModelFailure):client.ask('direct',STATE.prompt_view(),max_tokens=20)
            self.assertEqual(seen[0]['max_tokens'],20);self.assertIn('seed',seen[0]);self.assertEqual(ledger.summary()['physical_requests'],1)

if __name__=='__main__':unittest.main()

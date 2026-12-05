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
from experiments.slm_harness.agent import ARMS,HarnessBuyer,action_from_json
from experiments.slm_harness.core import Action,PublicState,ResponseBelief,structured_candidates,merge_proposals,protocol_validate,public_talk
from experiments.slm_harness.transport import Ledger,Limits,Client,BudgetExceeded,ModelFailure,validate_owned_endpoint
from experiments.slm_harness.data import immutable_json
from experiments.slm_harness.metrics import paired_interval,calibration
from experiments.slm_harness.runner import prepare,run_lock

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

    def test_validation_has_no_hidden_policy(self):
        s=replace(STATE,round=6,history=(dict(role='seller',round=5,action='offer',price=80,talk=''),dict(role='buyer',round=5,action='offer',price=70,talk='')))
        self.assertEqual(protocol_validate(Action('offer',50),s).price,50) # no forced monotonicity/accept
        self.assertEqual(protocol_validate(Action('accept',80),s).kind,'accept')
        for a in (Action('accept',90),Action('offer',101),Action('offer',float('nan')),Action('offer',True),Action('offer',0)):
            self.assertFalse(a.valid(s))
        for p in (True,float('nan'),float('inf')):
            with self.assertRaises(ValueError):action_from_json(dict(action='offer',price=p))

    def test_candidate_count_and_public_only_fallback(self):
        s=replace(STATE,history=(dict(role='seller',round=1,action='offer',price=80,talk=''),))
        base=structured_candidates(s)
        self.assertEqual(sum(a.kind=='offer' for a in base),6)
        for mode in ('llm','hybrid'):
            bank,trace=merge_proposals(s,[dict(price=-10),dict(price=10000)],mode,6)
            self.assertEqual(sum(a.kind=='offer' for a in bank),6)
            self.assertEqual([a.public() for a in bank if a.kind!='offer'],[a.public() for a in base if a.kind!='offer'])
            self.assertTrue(all(a.valid(s) for a in bank));self.assertGreater(trace['fallback_slots'],0)

    def test_posterior_update_frozen_and_probability_mass(self):
        model=ResponseBelief();frozen=ResponseBelief(online=False);initial=model.weights.copy()
        for r in range(1,6):
            response=dict(action='offer',price=110)
            model.observe(50,response,r,6,100);frozen.observe(50,response,r,6,100)
            p=model.predict(Action('offer',50),replace(STATE,round=r))
            self.assertAlmostEqual(sum(p[k] for k in ('accept','counter','reject','walk')),1)
        self.assertFalse(np.allclose(model.weights,initial));np.testing.assert_array_equal(frozen.weights,initial)
        self.assertNotEqual(frozen.predict(Action('offer',50),STATE),frozen.predict(Action('offer',50),replace(STATE,round=6)))
        self.assertEqual(structured_candidates(STATE),structured_candidates(STATE))

    def test_lookahead_stops_at_declared_depth(self):
        model=ResponseBelief();a=Action('offer',50)
        self.assertEqual(model.score(a,STATE,1,True),model.score(a,STATE,1,False))
        end=replace(STATE,round=6)
        self.assertEqual(model.score(a,end,6,True),model.score(a,end,1,False))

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

    def test_all_arms_on_fixed_public_state(self):
        ledger=self.ledger();s=replace(STATE,round=3,history=(
            dict(role='buyer',round=1,action='offer',price=40,talk='Offer.'),
            dict(role='seller',round=1,action='offer',price=110,talk='I need more.'),
            dict(role='buyer',round=2,action='offer',price=45,talk='Offer.'),
            dict(role='seller',round=2,action='offer',price=90,talk='I can reduce the price.')))
        for name in ARMS:
            with self.subTest(name=name):
                client=Client(ledger,PROFILE,dict(CTX,round=3));buyer=HarnessBuyer(name,client)
                a,talk,trace=buyer.decide(s);self.assertTrue(a.valid(s));self.assertIsInstance(talk,str)
                if name in ('full_frozen','full_action_only'):self.assertNotIn('read',[c['task'] for c in client.stats])

    def test_forecast_parse_fallback_and_invalid_chooser(self):
        class Broken:
            def ask(self,task,*args,**kwargs):return '{"rows":[],"id":999}'
        b=HarnessBuyer('bank_forecast',Broken());bank=structured_candidates(STATE);table,tr=b.table(STATE,bank)
        self.assertIn('forecast_fallback',tr)
        b=HarnessBuyer('full_llm_choice',Broken());index,tr=b.choose(STATE,table)
        self.assertIn('chooser_fallback',tr);self.assertLess(index,len(table))

class EvaluationTests(unittest.TestCase):
    def test_item_cluster_not_turn_pseudoreplication(self):
        left={(i,'neutral',r):float(i+1) for i in range(2) for r in range(4)};right={k:0. for k in left}
        p=paired_interval(left,right);self.assertEqual(p['paired_items'],2);self.assertEqual(p['paired_episodes'],8);self.assertEqual(p['item_weighted_mean_delta'],1.5)
        right.pop((0,'neutral',0));self.assertEqual(paired_interval(left,right)['omitted_left'],1)
        self.assertEqual(calibration([])['n'],0)

    def test_manifest_real_data_count_and_bounds(self):
        path=Path(__file__).resolve().parents[1]/'configs/phase1.json';config=json.loads(path.read_text())
        m,_=prepare(config,'architecture','mock');self.assertEqual(len(m['jobs']),128);self.assertEqual(m['split']['dev_count'],78)
        self.assertEqual(m['split']['overlap'],0);self.assertEqual(len(set(m['split']['selected_ids'])),8)
        self.assertNotIn('seller_cost',json.dumps(m['split']))

    def test_complete_episode_survives_summary_serialization(self):
        from experiments.slm_harness.runner import execute_job
        from experiments.slm_harness.metrics import summarize
        from experiments.slm_harness.data import atomic_json
        c=json.loads((Path(__file__).resolve().parents[1]/'configs/phase1.json').read_text())
        manifest,rows=prepare(c,'smoke','mock');j=manifest['jobs'][0]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);ledger=Ledger(p/'db',Limits())
            record=execute_job(j,rows[j['item']],c,ledger,'mock',None)
            self.assertEqual(record['execution'],'complete')
            manifest['jobs']=[j];atomic_json(p/'manifest.json',manifest)
            atomic_json(p/'episodes/one.json',record)
            summary=summarize(p);self.assertTrue(summary['comparable_complete_matrix'])
            json.dumps(summary,allow_nan=False)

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
    def test_prediction_before_label_and_round_two_update(self):
        from experiments.slm_harness.replay import replay_file
        def action(role,r,kind,price):return dict(role=role,round=r,message='Talk: Public.',action=dict(action=kind,price=price))
        ep=dict(scenario=dict(item_id='test',title='X',buyer_budget=100,seller_cost=73,reference_price=120),transcript=[action('buyer',1,'offer',50),action('seller',1,'offer',110),action('buyer',2,'offer',50),action('seller',2,'reject',None)])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'ep.json';path.write_text(json.dumps(ep));a=replay_file(path)
            ep['transcript'][1]['action']['price']=70;path.write_text(json.dumps(ep));b=replay_file(path)
            self.assertEqual(a['events'][0]['prediction'],b['events'][0]['prediction'])
            self.assertNotEqual(a['events'][1]['prediction'],b['events'][1]['prediction'])
            self.assertEqual(a['events'][0]['trace']['belief']['observations'],0)
            self.assertEqual(a['events'][1]['trace']['belief']['observations'],1)
            self.assertEqual(replay_file(path,allowed_ids={'another'})['calibration']['n'],0)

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

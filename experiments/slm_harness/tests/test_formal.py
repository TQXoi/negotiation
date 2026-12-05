import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from experiments.slm_harness.formal import FullState,FullClient,FormalHarness,make_buyer,AuditedSeller
from experiments.slm_harness.transport import Ledger,Limits,BudgetExceeded
from experiments.slm_harness.monitor import metrics
from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import RLVRScenario


class FormalProtocolTests(unittest.TestCase):
    def test_two_model_queues_cover_each_job_once(self):
        from experiments.slm_harness.campaign import model_queues
        jobs=[dict(model=m,id=f'{m}-{i}') for i in range(3) for m in ('buyer','buyer30')]
        queues=model_queues(jobs);seen=[]
        for m,q in queues.items():
            for j in q:self.assertEqual(j['model'],m);seen.append(j['id'])
        self.assertEqual(sorted(seen),sorted(j['id'] for j in jobs))

    def test_output_cap_preserves_partial_and_empty_content(self):
        from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import parse_action
        from experiments.slm_harness.transport import ModelFailure
        with tempfile.TemporaryDirectory() as tmp:
            c=self.client(tmp)
            for i,content in enumerate(('Talk: ok\nAction: [BUY] $50 (1x i)', 'Talk: unfinished\nAction: [BU', None)):
                c.post=lambda suffix,body: dict(count=100) if suffix=='/tokenize' else dict(choices=[dict(message=dict(content=content),finish_reason='length')],usage=dict(completion_tokens=4000))
                text=c.generate(str(i));self.assertEqual(text,content or '')
                self.assertTrue(c.stats[-1]['output_truncated'])
                if i==0:self.assertEqual(parse_action('buyer',text).action,'offer')
                else:self.assertEqual(parse_action('buyer',text).action,'invalid')
            c.post=lambda suffix,body: dict(count=100) if suffix=='/tokenize' else dict(choices=[dict(message=dict(content=None),finish_reason='stop')])
            with self.assertRaises(ModelFailure):c.generate('transport-empty')


    def test_full_history_and_private_boundary(self):
        class Scenario:
            item_id='test';title='title'*200;buyer_budget=100;reference_price=120
            def codename_or_default(self):return 'test'
            def description_or_default(self):return 'description'*1000
            def features_or_default(self):return 'features'*1000
            @property
            def seller_cost(self):raise AssertionError('Hidden cost read by buyer')
        hist=[dict(role='seller',round=i,action=dict(action='offer',price=110),
            message='Thought: private_cost_73\nTalk: '+str(i)+'x'*900+'\nAction: [SELL] $110') for i in range(1,6)]
        s=FullState.from_simple(Scenario(),hist,6,6);d=s.prompt_view()
        self.assertEqual(len(d['history'][0]['talk']),901)
        self.assertEqual(len(d['description']),11000)
        self.assertNotIn('private_cost',json.dumps(d));self.assertEqual(len(d['title']),1000)
        self.assertEqual(replace(s,history=s.history[:1]).prompt_view()['description'],d['description'])

    def client(self,tmp):
        profile=dict(model='fixture',endpoint='http://127.0.0.1:18743/v1',max_model_len=32768,disable_thinking=True)
        ownership=dict(purpose='slm-harness-phase1',status='ready',servers=[dict(endpoint=profile['endpoint'],served_model='fixture',model_fingerprint='fixture')])
        return FullClient(Ledger(Path(tmp)/'ledger.sqlite',Limits(calls=10,reserved_tokens=100000,output_tokens=40000,input_tokens_per_call=28768)),profile,
            dict(campaign_seed=1,item='i',persona='neutral',rollout=0,role='buyer',round=1),ownership)

    def test_wire_parameters_and_no_silent_context_trim(self):
        with tempfile.TemporaryDirectory() as tmp:
            c=self.client(tmp);sent=[]
            def post(suffix,body):
                sent.append((suffix,body))
                return dict(count=100) if suffix=='/tokenize' else dict(choices=[dict(message=dict(content='{}'),finish_reason='stop')],usage=dict(prompt_tokens=100,completion_tokens=1))
            c.post=post;c.ask('propose',dict(state='complete'),temperature=.7,max_tokens=320)
            body=sent[-1][1];self.assertEqual(body['temperature'],.7);self.assertEqual(body['max_tokens'],4000)
            self.assertFalse(body['chat_template_kwargs']['enable_thinking'])
            c.ask('choose',dict(state='complete'),max_tokens=160);self.assertEqual(sent[-1][1]['temperature'],0.)
            c.post=lambda suffix,body:dict(count=30000)
            with self.assertRaises(BudgetExceeded):c.generate('never trim this',max_tokens=4000)

    def test_curves_share_narrator_and_are_independent_of_belief(self):
        s=FullState('i','title',100,120,1,6,codename='i')
        for name,price in [('og',50),('a_base',30)]:
            b=FormalHarness(name,None);b.render=lambda s,a:('talk',[])
            action,_,_=b.decide(s);self.assertEqual(action.price,price)
            action,_,_=b.decide(replace(s,round=6));self.assertEqual(action.price,100)


    def test_loss_metric_denominators(self):
        def row(deal,p):return dict(execution='complete',episode=dict(status='deal' if deal else 'no_deal',final_price=p,scenario=dict(seller_cost=50),reward=.2),seller_guard_events=[],buyer_calls=[],seller_calls=[])
        m=metrics([row(True,40),row(True,60),row(False,None)])
        self.assertEqual(m['seller_loss_deal_rate'],.5);self.assertAlmostEqual(m['seller_loss_episode_rate'],1/3)
        self.assertIsNone(metrics([row(False,None)])['seller_loss_deal_rate'])

    def test_seller_guard_records_loss_attempt(self):
        class Client:
            context={};last_raw=''
            def generate(self,*args,**kwargs):
                self.last_raw='Thought: hidden\nTalk: Fine\nAction: [DEAL] $40 (1x i)';return self.last_raw
        seller=AuditedSeller(Client(),'neutral');scenario=RLVRScenario('i','title',100,50,120,codename='i')
        h=[dict(role='buyer',round=1,message='Talk: Offer\nAction: [BUY] $40 (1x i)',action=dict(action='offer',price=40))]
        action,_=seller.act(scenario=scenario,history=h,round_id=1,max_turns=6)
        self.assertTrue(seller.events[0]['raw_loss_accept']);self.assertTrue(seller.events[0]['changed']);self.assertGreaterEqual(action.price,50)


if __name__=='__main__':unittest.main()

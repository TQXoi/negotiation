import json,sys,unittest
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from framework.bpg.agenticpay_baselines import make_baseline_respond,normalize,view,price
from agenticpay_baseline_repro import child
class Fake:
 def __init__(self):self.prompts=[]
 def generate(self,p,**kw):
  self.prompts.append(p)
  if 'LOCKED FIRST ACTION:' in p:return json.dumps({'trajectory':'The seller matches the locked price.','predicted_buyer_score':60})
  return json.dumps({'price':75,'accept':False})
class Tests(unittest.TestCase):
 def obj(self):return SimpleNamespace(name='Buyer',buyer_max_price=100,context={'max_price':100,'seller_min_price':987654321,'product_info':{'name':'X','cost':987654321}},model=Fake())
 def test_no_private_leak_and_shared_public_threads(self):
  a=self.obj();h=[{'role':'seller','content':'### SELLER_PRICE($80) ###'}]
  state={'current_round':2,'seller_min_price':987654321,'conversation_history_seller2':h}
  for mode,n in [('direct_safe',1),('bon_eval',10),('os_adapted',10)]:
   a.model=Fake();out=make_baseline_respond(mode,'task','family')(a,h,state)
   self.assertEqual(price(out),75);self.assertEqual(len(a.model.prompts),n)
   for p in a.model.prompts:self.assertNotIn('987654321',p);self.assertIn('conversation_history_seller2',p)
 def test_accept_exact_price_budget_and_fallback(self):
  self.assertEqual(normalize('{"price":120}',100,80)['price'],80)
  self.assertEqual(normalize('broken',100,None)['price'],100)
  self.assertLessEqual(normalize('{"price":120}',100,None)['price'],100)
  d=normalize('{"price":10,"accept":true}',100,120);self.assertFalse(d['accept'])
 def test_product_and_requirement_are_available_without_hidden_cost(self):
  a=self.obj();a.context.update(user_requirement='Need two jackets',product_info={'products':[{'name':'jacket','price':120,'seller_min_price':987654321,'features':['warm']}]})
  public=view(a,[],{})
  self.assertEqual(public['product']['products'][0]['price'],120)
  self.assertEqual(public['buyer_context']['user_requirement'],'Need two jackets')
  self.assertNotIn('987654321',json.dumps(public))
 def test_classical_shapes(self):
  a=self.obj()
  values={m:price(make_baseline_respond(m,'t','f')(a,[],{'current_round':9,'max_rounds':19})) for m in ['boulware','linear','conceder','fixed_cap']}
  self.assertLess(values['boulware'],values['linear']);self.assertLess(values['linear'],values['conceder'])
  self.assertEqual(values['fixed_cap'],61.5);self.assertEqual(len(a.model.prompts),0)
 def test_og_has_locked_price(self):
  a=self.obj();out=make_baseline_respond('og_adapted','t','f')(a,[],{'current_round':0})
  self.assertEqual(price(out),50);self.assertEqual(len(a.model.prompts),1)
 def test_child_compiles(self):compile(child(),'<child>','exec')
 def test_official_parallel_environment(self):
  sys.path.insert(0,'/work5/qixint/benchmarks/AgenticPay_paper_1a347cf')
  from agenticpay.envs.only_multi_seller.Task1_parallel_two_seller_negotiation import Task1ParallelTwoSellerNegotiation as Env
  class Stub:
   name='stub'
   def initialize(self,context):self.context=context
  env=Env(buyer_agent=Stub(),seller1_agent=Stub(),seller2_agent=Stub(),buyer_max_price=100,seller1_min_price=40,seller2_min_price=50,max_rounds=20,price_tolerance=0.)
  env.reset()
  a=self.obj();out=make_baseline_respond('os_adapted','task','family')(a,[],{'current_round':0})
  obs,reward,terminated,truncated,info=env.step(buyer_action_seller1=out,buyer_action_seller2=out,seller1_action='### SELLER_PRICE($75) ###',seller2_action='### SELLER_PRICE($85) ###')
  self.assertTrue(terminated);self.assertFalse(truncated)
if __name__=='__main__':unittest.main()

import json
import unittest
import numpy as np

from framework.bpg_online import OnlinePrediction,OnlineDecisionPlanner
from framework.bpg_online_search import ConsistentOnlinePlanner,schedules,parse_forecast
from framework.bpg.planner import NegotiationState
from tests.test_bpg_online import prediction,PrivateScenario,FakeClient
from Simple_Env.buyer.bpg_online_search_buyer import ScheduleOnlineBuyer,OGSharedBuyer
from tools.run_simple_unfitted_search_20261102 import public_history


class SearchTests(unittest.TestCase):
 def test_no_free_profit_from_budget_offer(self):
  obj=prediction(0)
  for stage in obj['responses']:
   for i in range(5):stage[i]=[0,1,0,0]
  p=OnlinePrediction.parse(json.dumps(obj));s=NegotiationState(1,3,100,125,'X',[],None)
  paths=np.ones((1,3))
  self.assertGreater(OnlineDecisionPlanner(p,s).value_of_schedules(paths,p.posterior,s)[0],0)
  self.assertAlmostEqual(ConsistentOnlinePlanner(p,s).value_of_schedules(paths,p.posterior,s)[0],0)

 def test_schedules_are_legal_and_og_is_first(self):
  s=NegotiationState(3,6,100,125,'X',[50,60],None)
  x=np.asarray(schedules(s))
  np.testing.assert_allclose(x[0],[70,80,90,100])
  self.assertTrue((x>=60).all() and (x<=100).all() and (np.diff(x,axis=1)>=0).all())
  for raw in ('{"deal_mass":[[.8,.8]]}','{"deal_mass":[[NaN,0]]}'):
   with self.assertRaises(ValueError):parse_forecast(raw,(1,2))
  np.testing.assert_allclose(parse_forecast('{"deal_mass":[[0,0]]}',(1,2)),0)

 def test_private_history_is_removed_for_all_baselines(self):
  h=[{'role':'seller','round':1,'message':'<think>SECRET_A</think>\nThought: SECRET_B\nTalk: Public\nAction: [SELL] $90',
       'action':{'action':'offer','price':90,'raw':'SECRET_C'}}]
  clean=json.dumps(public_history(h))
  self.assertNotIn('SECRET',clean);self.assertIn('Public',clean)

 def test_og_action_uses_shared_generator(self):
  action,trace=OGSharedBuyer(FakeClient()).act(scenario=PrivateScenario(),history=[],round_id=1,max_turns=6)
  self.assertEqual(action.price,50)
  self.assertEqual(len(trace['bpg']['calls']),1)

 def test_schedule_prediction_controls_choice(self):
  class Client(FakeClient):
   def generate_messages(self,messages,**kwargs):
    if 'You predict outcomes' in messages[0]['content']:
     from types import SimpleNamespace
     masses=np.zeros((6,6));masses[1,0]=1
     return SimpleNamespace(text=json.dumps({'deal_mass':masses.tolist()}),raw={},latency_seconds=0,model='fake')
    return super().generate_messages(messages,**kwargs)
  action,tr=ScheduleOnlineBuyer(Client()).act(scenario=PrivateScenario(),history=[],round_id=1,max_turns=6)
  self.assertEqual(action.price,35)
  self.assertEqual(tr['bpg']['plan']['diagnostics']['chosen'],1)


if __name__=='__main__':unittest.main()

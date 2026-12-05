import unittest
from unittest.mock import Mock
import numpy as np
from os_mechanism_20261101 import continuation,canonical,reward_from_trajectory,action_response,public_response,parse_move,bpg_scores
class Controls(unittest.TestCase):
 def test_schedule_and_protocol(self):
  for price in range(1,64):
   path=continuation(price)
   self.assertEqual(path[0],price);self.assertEqual(len(path),4)
   self.assertTrue(all(1<=p<=63 for p in path));self.assertEqual(path,sorted(path))
   for k,p in enumerate(path):
    kind,parsed,_=parse_move(public_response(action_response(f'offer:{price}',k)))
    self.assertEqual((kind,parsed),('offer',p))
 def test_evaluator_cannot_change_continuation(self):
  path=continuation(30)
  with self.assertRaises(ValueError):reward_from_trajectory({'seller_responses':[{'buyer_price':31,'action':'accept'}]},path)
  self.assertEqual(reward_from_trajectory({'seller_responses':[{'buyer_price':30,'action':'counter'},{'buyer_price':path[1],'action':'accept'}]},path),63-path[1])
  with self.assertRaises(ValueError):reward_from_trajectory({'seller_responses':[{'buyer_price':30,'action':'counter'}]},path)
 def test_canonical_constraints(self):
  self.assertEqual(canonical('offer',90,50),'accept');self.assertEqual(canonical('offer',-3,80),'offer:1')
  self.assertEqual(canonical('accept',None,80),'walk')
 def test_bpg_receives_exact_executed_prices(self):
  dt=Mock();dt.value_of_schedules.return_value=np.array([.5]);post=np.array([1.]);state=object()
  score=bpg_scores(['walk','accept','offer:30'],50,post,state,dt)
  np.testing.assert_array_equal(dt.value_of_schedules.call_args[0][0],np.array([continuation(30)])/63)
  self.assertFalse(dt.counter_option);self.assertEqual(score['offer:30'],31.5);self.assertEqual(score['accept'],13.)
if __name__=='__main__':unittest.main()

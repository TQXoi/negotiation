import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import run_ap_action_repair_20261120 as r

class RunnerTests(unittest.TestCase):
    def test_no_cherry_pick_seller(self):
        means={'primary':dict(og=50,r1_semantic_online=70,r2_response_online=51),
               'unseen_seller':dict(og=50,r1_semantic_online=40,r2_response_online=51)}
        self.assertIsNone(r.select_version(means)['selected'])
    def test_minimum_setting_priority(self):
        means={'primary':dict(og=50,r1_semantic_online=55,r2_response_online=53),
               'unseen_seller':dict(og=50,r1_semantic_online=50,r2_response_online=53)}
        self.assertEqual(r.select_version(means)['selected'],'r2_response_online')
    def test_seeds_disjoint(self):
        self.assertFalse(set(r.DEV)&set(r.CONFIRM));self.assertNotIn(r.SMOKE,r.DEV+r.CONFIRM)

if __name__=='__main__':unittest.main()

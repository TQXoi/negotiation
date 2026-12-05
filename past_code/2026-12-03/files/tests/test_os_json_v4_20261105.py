import sys
from pathlib import Path
import unittest
from framework.ap_os_json_v4_20261105 import constrain,CANDIDATE_MARKER

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from agenticpay_os_json_v4_repro_20261105 import patch_child
from agenticpay_baseline_repro import child


class GuidedContract(unittest.TestCase):
    def test_candidate_preserves_sampling_budget_and_input(self):
        p=dict(messages=[dict(role='user',content=CANDIDATE_MARKER)],temperature=.7,max_tokens=1024,seed=12)
        result=constrain(p,buyer=True)
        self.assertNotIn('guided_json',p)
        self.assertEqual({k:v for k,v in result.items() if k!='guided_json'},p)
        self.assertEqual(set(result['guided_json']['required']),{'price','accept','strategy','message'})

    def test_seller_not_modified(self):
        p=dict(messages=[dict(content=CANDIDATE_MARKER)])
        self.assertIs(constrain(p,buyer=False),p)

    def test_evaluator_not_modified(self):
        p=dict(messages=[dict(content='OUTPUT CONTRACT FOR THIS EVALUATION')])
        self.assertIs(constrain(p,buyer=True),p)

    def test_runtime_child_compiles(self):
        compile(patch_child(child()),'child','exec')


if __name__=='__main__':unittest.main()

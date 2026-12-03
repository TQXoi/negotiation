from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from run_llama_os_control_20261107 import build_manifest,scenario_comparison


class MatchedControl(unittest.TestCase):
    def test_manifest_exact_seed_task_and_model_match(self):
        m=build_manifest()
        self.assertEqual([c['seed'] for c in m['formal']],[202611045,202611046,202611047])
        self.assertEqual(sum(c['expected'] for c in m['formal']),42)
        for c in m['formal']:
            ref=next(r for r in m['reused'] if r['arm']=='v1_probe' and r['seed']==c['seed'])
            for key in ['--tasks','--served-model','--seller-served-model','--endpoint','--seller-endpoint','--seed']:
                self.assertEqual(c['argv'][c['argv'].index(key)+1],ref['argv'][ref['argv'].index(key)+1])
            self.assertFalse(any(k.startswith(('BPG_AP_','AP_RESEARCH_','AP_REFINEMENT_')) for k in c['env']))

    def test_basic_tasks_are_not_four_independent_scenarios(self):
        tasks=[f'Task{i}_basic' for i in range(1,5)]+[f'Task{i+4}_s{i}_case' for i in range(1,11)]
        def sample(offset):return {(t,s):dict(summary=dict(buyer_score=s+offset)) for t in tasks for s in range(3)}
        r=scenario_comparison(sample(1),sample(0))
        self.assertEqual(r['scenario_clusters'],11)
        self.assertEqual(r['mean_delta'],1)
        self.assertEqual(r['exact_sign_flip_p'],2/(2**11))
        self.assertEqual(r['exploratory_ci95'],[1.,1.])

    def test_missing_pair_is_rejected(self):
        with self.assertRaises(AssertionError):scenario_comparison({}, {})


if __name__=='__main__':unittest.main()

import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from analyze_wrapup_gaps_20261105 import contrast


def sample(offset):
    return {(f'task{task}',seed):dict(summary=dict(buyer_score=task+seed+offset),
             inference=dict(buyer=dict(tokens=10))) for task in range(14) for seed in range(3)}


class PairedAnalysis(unittest.TestCase):
    def test_identical_paired_results(self):
        r=contrast(sample(0),sample(0),np.random.default_rng(1))
        self.assertEqual(r['mean_delta'],0.)
        self.assertEqual(r['exploratory_ci95'],[0.,0.])
        self.assertEqual(r['exact_sign_flip_p'],1.)
        self.assertEqual(r['task_clusters'],14)

    def test_seeds_do_not_inflate_independence(self):
        r=contrast(sample(1),sample(0),np.random.default_rng(1))
        self.assertEqual(r['mean_delta'],1.)
        self.assertEqual(r['exploratory_ci95'],[1.,1.])
        self.assertEqual(r['exact_sign_flip_p'],2/(2**14))

    def test_missing_pair_is_rejected(self):
        b=sample(0);b.pop(('task0',0))
        with self.assertRaises(AssertionError):contrast(sample(1),b,np.random.default_rng(1))


if __name__=='__main__':unittest.main()

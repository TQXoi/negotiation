"""Regression tests for the analysis adapter, not a policy change."""
import copy
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from resume_ap_action_repair_analysis_20261120 import compatible_manifest


def test_missing_advantages_are_derived_without_mutating_input():
    manifest = {'states': [{'predictions': {'a': {'values': [4., 7., 2.]}}}]}
    before = copy.deepcopy(manifest)
    result = compatible_manifest(manifest)
    assert manifest == before
    assert result['states'][0]['predictions']['a']['predicted_advantages'] == [0., 3., -2.]
    assert compatible_manifest(result) == result


def test_existing_advantages_are_preserved():
    manifest = {'states': [{'predictions': {'a': {'values': [4., 7.], 'predicted_advantages': [0., 3.]}}}]}
    assert compatible_manifest(manifest) == manifest

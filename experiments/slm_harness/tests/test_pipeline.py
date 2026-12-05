from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch
import pytest

from experiments.slm_harness.pipeline import choose_controls,stage_records
from experiments.slm_harness.campaign import validate_p0_evidence
from experiments.slm_harness.data import atomic_json
from experiments.slm_harness.monitor import snapshot_campaign


def test_model_environment_does_not_inherit_report_dependencies():
    from experiments.slm_harness.serve import model_runtime_env
    with patch.dict('os.environ',{'PYTHONPATH':'/tmp/pdf-deps','PYTHONHOME':'/tmp/other-python'}):
        env=model_runtime_env(CUDA_VISIBLE_DEVICES='4')
    assert 'PYTHONPATH' not in env and 'PYTHONHOME' not in env
    assert env['PYTHONNOUSERSITE']=='1' and env['CUDA_VISIBLE_DEVICES']=='4'


def test_control_choices_and_counter_tie():
    records=[]
    for mode in ('natural_t10','firm_t03','minimal'):
        for persona in ('neutral','begging','insulting'):
            for model in ('buyer','buyer30'):
                records.append(dict(job=dict(narrator_mode=mode,persona=persona,model=model),
                    episode=dict(reward=.3,framework_trace=[])))
    assert choose_controls(records,'narrator_mode')['selected']=='natural_t10'
    for r in records:
        if r['job']['narrator_mode']=='firm_t03':r['episode']['reward']=.4
    assert choose_controls(records,'narrator_mode')['selected']=='firm_t03'
    with pytest.raises(ValueError):choose_controls(records[:6],'narrator_mode')
    for r in records:
        r['job']['arm']={'natural_t10':'p0_h1','firm_t03':'p0_h6','minimal':'p0_h6_counter'}[r['job']['narrator_mode']]
        r['episode']['reward']=.3
    assert choose_controls(records,'arm')['selected'] is False
    for r in records:
        if r['job']['arm']=='p0_h6_counter':r['episode']['reward']=.31
    assert choose_controls(records,'arm')['selected'] is True


def test_complete_negative_probe_does_not_exclude_main_variants(tmp_path):
    personas=['neutral','begging','insulting'];evidence={}
    for stage in ('narrator','planner'):
        folder=tmp_path/stage;j=dict(job_id='one',stage=stage)
        atomic_json(folder/'manifest.json',dict(git_commit='head',stages=[stage],
            config=dict(personas=personas,narrator_mode='minimal'),jobs=[j]))
        atomic_json(folder/'episodes/one.json',dict(job=j,execution='complete'))
        evidence[stage]=str(folder)
        assert len(stage_records(tmp_path,stage,'head'))==1
    probe=dict(git_commit='head',complete=True,gate_pass=False,personas=personas,narrator_mode='minimal')
    path=tmp_path/'probe.json';atomic_json(path,probe);evidence['probes']=str(path)
    validate_p0_evidence(evidence,'head','minimal',personas)
    probe['complete']=False;atomic_json(path,probe)
    with pytest.raises(ValueError,match='incomplete'):validate_p0_evidence(evidence,'head','minimal',personas)


def test_campaign_monitor_has_all_planned_personas_and_arms(tmp_path):
    config=json.loads((Path(__file__).resolve().parents[1]/'configs/dev78.json').read_text())
    atomic_json(tmp_path/'pipeline_manifest.json',dict(config=config))
    atomic_json(tmp_path/'pipeline_status.json',dict(state='starting_services',stage='narrator'))
    with patch('experiments.slm_harness.monitor.gpu_inventory',return_value=[]):data,_=snapshot_campaign(tmp_path)
    assert sum(r['expected'] for r in data['results'] if r['stage'] in ('dev16','dev62'))==10296
    assert {r['persona'] for r in data['results']}=={'neutral','begging','insulting'}
    assert any(r['arm']=='b_belief_proposal' for r in data['results'])
    assert all(r['completed']==0 and r['reward'] is None for r in data['results'])

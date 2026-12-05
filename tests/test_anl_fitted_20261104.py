import sys
from pathlib import Path
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from anl2025_revalidate_20261104 import EXTERNAL
for p in [EXTERNAL,EXTERNAL/'official/anl-2025-platform/src',
          EXTERNAL/'official/anl-platform-current/src',EXTERNAL/'official/negmas/src']:
    sys.path.insert(0,str(p))
from framework.anl_fitted_20261104 import CalibratedBelief, FEATURES, fitted_center
import run_anl_fitted_20261104 as driver


def test_splits_and_untrained_opponent_are_disjoint():
    cases=lambda stage:{(j['scenario'],j['scenario_seed']) for j in driver.jobs(stage)}
    training=cases('train') | cases('tune')
    development=cases('calibration_dev') | cases('policy_dev')
    test=cases('test')
    assert not (training & development or training & test or development & test)
    assert sum(len(driver.jobs(s)) for s in ['train','calibration_dev','tune','policy_dev','test'])==452
    for stage in ['train','tune','calibration_dev','policy_dev']:
        assert all(j['profile']!='conceder2025' for j in driver.jobs(stage))


def test_fit_ignores_dev_labels_and_does_not_require_hidden_utility(tmp_path,monkeypatch):
    monkeypatch.setattr(driver,'OUT',tmp_path)
    train=dict(job=dict(stage='train',scenario_seed=7),training_records=[
        dict(features=[1.,t,t*t,.5,.5*t,0.,0.,0.],accepted=t>.5)
        for t in [.1,.2,.3,.4,.6,.7,.8,.9]])
    dev=dict(job=dict(stage='calibration_dev',scenario_seed=8),training_records=[
        dict(features=[1.]*8,accepted=False)]*100)
    first=driver.fit_acceptance([train,dev])
    dev['training_records'][0]['accepted']=True
    second=driver.fit_acceptance([train,dev])
    assert first==second
    assert first['training_labels']==8 and first['hidden_utility_labels'] is False


def test_features_and_logistic_prediction_use_public_history():
    b=CalibratedBelief(outcomes=(('a',),('b',)),mode='continuous')
    before=b.features(('a',),.2)
    b.observe_edge_offer(('a',),.2)
    after=b.features(('a',),.3)
    assert before[-2:]==[0.,0.] and after[-2:]==[1.,1.]
    b.model=dict(features=FEATURES,weights=[0.]*8,model_id='test')
    assert b.acceptance_probability(('a',),.3)==.5
    assert b.expected_information_gain(('a',),.3)==0.


def test_censored_rejection_excluded_but_explicit_response_recorded():
    cls=fitted_center(belief_kind='shrink',collector=True)
    def build(explicit):
        c=object.__new__(cls);c.training_records=[];c._explicit_counteroffer=explicit
        c.beliefs=[SimpleNamespace(observe_response=lambda *args,**kwargs:None)]
        c._pending_proposals={0:dict(outcome=('a',),recorded=False,predicted_probability=.2,
                                   training_features=[1.]*8,proposal_step=0)}
        return c
    censored=build(False);censored._record_pending_response(0,accepted=False,relative_time=.2)
    assert not censored.training_records
    rejected=build(True);rejected._record_pending_response(0,accepted=False,relative_time=.2)
    assert rejected.training_records[0]['label_source']=='explicit_counteroffer'
    accepted=build(False);accepted._record_pending_response(0,accepted=True,relative_time=.2)
    assert accepted.training_records[0]['label_source']=='accepted_our_offer'

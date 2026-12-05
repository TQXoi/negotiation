import json
from pathlib import Path
import sys
import hashlib
import numpy as np
import pytest
from framework import ap_refinement_20261104 as new
from framework import ap_research_20261103 as old


def test_conditional_probabilities_broadcast_and_stay_valid():
    class Base:
        def p_agree(self,x,a,m,t):return np.full(np.broadcast(x,a,m).shape,.4)
    model=new.ConditionalResponse(Base(),dict(coef=[0,2,-2,1,-2,0,0]),100)
    p=model.p_agree(np.array([[40],[80]]),100,np.array([[20,60,90]]),2)
    assert p.shape==(2,3) and np.all((p>0)&(p<1))
    assert p[1,0]>p[0,0]


def test_evaluation_preserves_original_dynamics_after_first_reply():
    root=Path(__file__).resolve().parents[1]
    artifact=next((root/'configs/wrapup_focus_20261102/artifacts').glob('seller_model*.json'),None)
    if artifact is None:
        artifact=next(p for p in (root/'configs/wrapup_focus_20261102/artifacts').glob('*.json')
                      if 'p_agree_equal' in json.loads(p.read_text()))
    model=old.core.SellerModel(json.loads(artifact.read_text()))
    bank=old.candidate_bank(180,150,18,90,110,20,True)
    post=model.prior()
    np.testing.assert_allclose(new.evaluate(model,post,180,150,18,110,bank,None),
                               old.evaluate_bank(model,post,180,150,18,110,bank,None))


def test_probe_only_before_observing_a_quote(monkeypatch):
    def original_factory(*args):
        old.core.plan=lambda *args,**kwargs:dict(action='OFFER',price=123)
        return lambda *args:'unused'
    monkeypatch.setattr(old,'install',lambda x:None)
    monkeypatch.setattr(old.core,'make_buyer_respond',original_factory)
    monkeypatch.setattr(old.core,'plan',old.core.plan)
    new.install('v1_probe');old.core.make_buyer_respond('e','m','r','t','f')
    assert old.core.plan(None,None,180,150,0,None,None)['price']==75
    assert old.core.plan(None,None,180,150,1,75,130)['price']==123


def test_og_receives_identical_confirmation():
    text='I accept. ### BUYER_PRICE($99.00) ### MAKE_DEAL'
    assert 'exactly $99.00' in new.confirmation(text)
    assert new.confirmation('offer only')=='offer only'


def test_archive_preserves_bytes_and_rejects_overwrite(tmp_path,monkeypatch):
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
    import bpg_version_archive_20261104 as archive
    monkeypatch.setattr(archive,'STORE',tmp_path/'archive')
    source=tmp_path/'code.py';source.write_text('original')
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    archive.freeze('v0',{str(source):digest},{'variant':'v0'})
    source.write_text('changed')
    dest=archive.restore('v0',tmp_path/'restored')
    assert (dest/str(source).lstrip('/')).read_text()=='original'
    with pytest.raises(AssertionError):archive.freeze('v0',{str(source):digest},{'variant':'changed'})
    with pytest.raises(FileExistsError):archive.restore('v0',dest)

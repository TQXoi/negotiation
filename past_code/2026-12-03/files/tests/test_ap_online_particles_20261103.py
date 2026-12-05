import numpy as np
from framework.ap_online_particles_20261103 import belief,decide


def event(role,price,t):
    return dict(role=role,round=t,content=f'### {role.upper()}_PRICE(${price}) ###')


def test_cold_start_probe_and_no_cross_episode_state():
    first=decide([],180,150,0)
    assert first['price']==75 and first['value'] is None and not first['offline_fitted']
    decide([event('buyer',75,0),event('seller',90,0)],180,150,1)
    assert decide([],180,150,0)==first


def test_repeated_failure_to_match_reduces_match_belief():
    initial=[event('buyer',75,0),event('seller',120,0)]
    p,w,_=belief(initial,180,150);before=p['equal']@w
    history=initial.copy()
    for t in range(1,5):
        history += [event('buyer',120-(t-1)*3,t),event('seller',120-t*3,t)]
    p,w,_=belief(history,180,150)
    assert p['equal']@w < before
    assert np.isclose(w.sum(),1) and np.isfinite(w).all()


def test_offers_remain_finite_within_budget_at_deadline():
    history=[event('buyer',75,0),event('seller',200,0)]
    d=decide(history,180,150,19)
    assert 0<=d['price']<=150 and np.isfinite(d['value']) and d['action']=='OFFER'

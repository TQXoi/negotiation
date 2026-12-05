"""Common logged-action calibration. Predictions precede labels; no policy OPE."""
import json
from pathlib import Path
from .agent import HarnessBuyer
from .core import Action, PublicState
from .runner import scenario_from_row,run_lock,verify_servers
from .metrics import calibration
from .transport import Client,Ledger,Limits
from .data import immutable_json,atomic_json,source_hashes

MODES=dict(numeric='bank_numeric',frozen='full_frozen',level='bank_stance_level',delta='bank_stance_delta',forecast='bank_forecast')


def replay_file(path,arm='numeric',allowed_ids=None,client_factory=None,horizon=6):
    if arm not in MODES:raise ValueError('Unknown replay mode')
    if arm in ('level','delta','forecast') and client_factory is None:raise ValueError('Language replay requires a bounded model client')
    path=Path(path);data=json.loads(path.read_text()) if path.suffix=='.json' else [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    if isinstance(data,dict):data=[data]
    events=[];skipped=[];calls=[]
    for index,record in enumerate(data):
        ep=record.get('episode',record)
        if 'scenario' not in ep or not isinstance(ep['scenario'],dict) or 'transcript' not in ep:
            skipped.append('Unsupported episode format');continue
        scenario=scenario_from_row(ep['scenario'])
        if allowed_ids is not None and scenario.item_id not in allowed_ids:
            skipped.append('Item outside selected development pool: '+scenario.item_id);continue
        client=client_factory(scenario.item_id,index) if client_factory else None
        buyer=HarnessBuyer(MODES[arm],client);history=[];pending=None
        for row in ep['transcript']:
            a=row['action'];r=row['round']
            if r>horizon:raise ValueError('Logged horizon exceeds configured horizon')
            if row['role']=='buyer':
                pending=None
                if a['action']=='offer' and a.get('price') is not None:
                    state=PublicState.from_simple(scenario,history,r,horizon)
                    if client:client.context['round']=r
                    update=buyer.update(state)
                    table,extra=buyer.table(state,[Action('offer',a['price'])])
                    pending=(table[0],dict(update,**extra))
            elif pending:
                pred,trace=pending
                outcome={'offer':'counter','walk_away':'walk'}.get(a['action'],a['action'])
                if outcome in ('accept','counter','reject','walk'):
                    events.append(dict(item=scenario.item_id,episode_index=index,round=r,prediction=pred,outcome=outcome,trace=trace))
                pending=None
            history.append(row)
        if client:calls.extend(client.stats)
    return dict(arm=arm,source=str(path),calibration=calibration(events),events=events,skipped=skipped,calls=calls,
                scope='Public next-action labels on logged executed offers; no unobserved candidate/reward evaluation. Language modes use buyer model calls, never new seller calls.')


def run_replay(config,out,path,arm,allowed_ids,backend,ownership):
    out=Path(out);path=Path(path)
    with run_lock(out):
        if backend=='live' and arm in ('level','delta','forecast'):verify_servers(config,ownership)
        immutable_json(out/'manifest.json',dict(command='replay',config=config,arm=arm,backend=backend,source=str(path.resolve()),
            data_sha256=__import__('hashlib').sha256(path.read_bytes()).hexdigest(),allowed_ids=sorted(allowed_ids),source_hashes=source_hashes()))
        ledger=Ledger(out/'requests.sqlite',Limits(**config['limits']))
        factory=lambda item,index:Client(ledger,config['models']['buyer'],dict(campaign_seed=config['campaign_seed'],item=item,persona='logged',rollout=index),backend,ownership)
        result=replay_file(path,arm,allowed_ids,factory if arm in ('level','delta','forecast') else None,config['max_turns'])
        result['ledger']=ledger.summary();result['result_label']='MOCK_PREDICTIONS_NOT_RESEARCH' if backend=='mock' and arm in ('level','delta','forecast') else 'OBSERVATIONAL_CALIBRATION'
        atomic_json(out/'replay.json',result);return result

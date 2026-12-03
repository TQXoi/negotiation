"""Probe immediate responses to frozen frontier decisions on OUR pilot server only."""
import copy
import json
import os
from pathlib import Path
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
from run_frontier_smoke_20261128 import selected_states
from launch_component_pilot_20261128 import OUT as SERVER_OUT,NAME,PORT
from experiments.model_clients import ModelClient, GenerationResult
from Simple_Env.seller.factory import make_seller


class ProbeClient(ModelClient):
    provider='local-owned'
    model_id=NAME

    def generate_messages(self,messages,max_tokens,temperature,top_p,**kwargs):
        start=time.monotonic()
        body=dict(model=NAME,messages=messages,max_tokens=max_tokens,temperature=temperature,top_p=top_p,
                  seed=20261128)
        req=urllib.request.Request(f'http://127.0.0.1:{PORT}/v1/chat/completions',
                                   data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=120) as response:data=json.load(response)
        return GenerationResult(data['choices'][0]['message']['content'],'local-owned',NAME,time.monotonic()-start)


def main():
    out=ROOT/'runs/frontier_smoke_20261128/seller_probe.json'
    if out.exists():raise RuntimeError('Probe already completed')
    owned=json.loads((SERVER_OUT/'server.json').read_text())
    os.kill(owned['pid'],0)
    assert NAME in owned['command']
    with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/v1/models',timeout=5) as r:
        assert NAME in [m['id'] for m in json.load(r)['data']]
    client=ProbeClient()
    records=[]
    for state in selected_states():
        seller=make_seller('default',client,1024,.7,1.,state['id'].split('_')[0])
        for mode in ('bpg','direct'):
            decision=json.loads((out.parent/f'{state["id"]}_{mode}.json').read_text())
            action=decision['action']
            if action['action']!='offer':raise ValueError('This probe expects frozen OFFER decisions')
            history=copy.deepcopy(state['history'])
            history.append(dict(role='buyer',round=state['round'],message=action['raw'],action=action))
            # Keep the unregulated model response to expose any environment repair.
            captured=[]
            original=client.generate
            def capture(*args,**kwargs):
                raw=original(*args,**kwargs);captured.append(raw);return raw
            client.generate=capture
            try:
                reply,raw=seller.act(scenario=state['scenario'],history=history,
                                     round_id=state['round'],max_turns=6)
            finally:client.generate=original
            records.append(dict(state_id=state['id'],mode=mode,buyer_price=action['price'],
                                seller_action=reply.to_dict(),seller_raw=raw,model_raw=captured,
                                regulated=bool(captured and captured[-1]!=raw),
                                immediate_deal=reply.action=='accept'))
            out.with_suffix('.partial.json').write_text(json.dumps(records,ensure_ascii=False,indent=2))
            print(state['id'],mode,reply.action,reply.price,flush=True)
    out.write_text(json.dumps(dict(seller=NAME,frontier_calls=0,records=records,
                                   limitation='One response only, no full-game reward; seller conditions differ from original trajectory generation.'),ensure_ascii=False,indent=2))


if __name__=='__main__':main()

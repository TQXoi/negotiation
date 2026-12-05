"""Exact public-history replay followed by an actual official-environment branch.

Run in an isolated task process. Private source labels are never passed into
choose/evaluate_actions. The benchmark's own scorer still uses its private data.
"""
import json
import os
from pathlib import Path
from framework.ap_information_ablation_20261119 import p


def install_policy():
    cfg=json.loads(Path(os.environ['AP_COUNTERFACTUAL_FILE']).read_text())
    fired=[False]
    def factory(endpoint,served_model,repo_root,task,family):
        def respond(agent,history,state):
            proxy,h,sid=p.public_adapter(agent,history,state)
            public=p.base.view(proxy,h,state)
            if not fired[0]:
                assert public['current_dialogue']==cfg['public_history'],'Branch public history mismatch'
                assert public['round']==cfg['round'] and public['buyer_budget']==cfg['budget']
                d=cfg['action'];fired[0]=True
                event=dict(event='first_action',action=d,round=public['round'],oracle_used=False)
            else:
                d=p.choose(dict(kind='og'),public['current_dialogue'],public['buyer_budget'],public['round'],public['max_rounds'])
                event=dict(event='og_continuation',action=d,round=public['round'],oracle_used=False)
            text=p.narrate(proxy.model,public,h,d,sid)
            with open(os.environ['BPG_AP_DECISIONS'],'a') as f:f.write(json.dumps(event)+'\n')
            return text
        return respond
    p.core.make_buyer_respond=factory


def install_replay(ns):
    cfg=json.loads(Path(os.environ['AP_COUNTERFACTUAL_FILE']).read_text())
    rows=[json.loads(l) for l in Path(cfg['source_trace']).read_text().splitlines()]
    stop=len(rows) if cfg.get('replay_all') else cfg['call_index']
    cursor=[0]
    def wrap(role,original):
        def respond(agent,conversation_history,current_state):
            history,state=conversation_history,current_state
            i=cursor[0]
            if i<stop:
                row=rows[i]
                hist=[[h.get('role'),h.get('round'),p.core.msg_price(h.get('content'))] for h in history or []]
                assert row['role']==role and row['agent']==agent.name,(i,role,row['role'])
                assert row['round']==state.get('current_round') and row['hist']==hist,(i,'state differs')
                assert row['thread']==ns['_thread'](history,state),(i,'thread differs')
                cursor[0]+=1
                ns['_log'](role,agent,history,state,row['output'])
                return row['output']
            if cfg.get('replay_all'):raise AssertionError('Replay produced extra callbacks')
            if i==stop:
                assert role=='buyer'
                # New seeded suffix, same across candidate actions. Prefix performs no inference.
                ns['_audit_counts'].update(buyer=0,seller=0)
            cursor[0]+=1
            return original(agent,history,state)
        return respond
    ns['_ba'].BuyerAgent.respond=wrap('buyer',ns['_ba'].BuyerAgent.respond)
    ns['_sa'].SellerAgent.respond=wrap('seller',ns['_sa'].SellerAgent.respond)

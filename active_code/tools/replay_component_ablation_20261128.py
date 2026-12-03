"""Offline decision interventions with historical reader outputs; never calls a model."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'tools'))
from run_frontier_smoke_20261128 import selected_states
from Simple_Env.buyer.bpg_concession_20261124 import _cost_quantiles
from framework.bpg.component_ablation_20261128 import ARMS, ComponentAblationAgent
from framework.bpg.concession_controller_20261124 import Reading
from framework.bpg.dialogue import episode_from_simple_history
from framework.bpg.planner import NegotiationState


def main():
    cq=_cost_quantiles()
    results=[]
    for s in selected_states():
        rows=[json.loads(line) for line in (ROOT/s['source']).open()]
        row=next(r for r in rows if r['scenario']['item_id']==s['item_id'] and r['rollout']==s['rollout'])
        sc=asdict(s['scenario']); sc['max_turns']=6
        ep=episode_from_simple_history(sc,s['history'])
        offers=[u.price for u in ep.dialogue if u.role=='buyer' and u.action=='offer']
        counters=[r.price for r in ep.responses if r.action=='counter']
        state=NegotiationState(round_id=s['round'],max_turns=6,budget=ep.budget,list_price=ep.list_price,
                               title=ep.title,my_offers=offers,seller_counter=counters[-1] if counters else None,
                               seller_counters=counters,transcript=ep.transcript())
        readings={i:tr['bpg']['plan']['diagnostics']['reading'] for i,tr in enumerate(row['framework_trace'])}
        def saved_reader(ep,last):
            reading=readings[last.round]
            if reading is None:raise ValueError('Historical reader output missing')
            return Reading.parse(json.dumps(reading))
        historical=row['framework_trace'][s['round']-1]['bpg']['plan']
        for arm in ARMS:
            agent=ComponentAblationAgent(None,cq,arm,runner=object())
            agent.read=saved_reader
            plan,_=agent.decide(ep,state)
            if arm=='z3_full' and (plan.action!=historical['action'] or abs(plan.price-historical['price'])>1e-6):
                raise AssertionError(f'Historical full-arm parity failed at {s["id"]}')
            results.append(dict(state_id=s['id'],arm=arm,action=plan.action,price=plan.price,
                                price_over_budget=plan.price/ep.budget,diagnostics=plan.diagnostics,
                                flags=asdict(ARMS[arm])))
    out=ROOT/'runs/component_ablation_20261128'
    out.mkdir(parents=True,exist_ok=True)
    (out/'fixed_state_decisions.json').write_text(json.dumps(dict(
        historical_full_parity=True,states=5,arms=len(ARMS),model_calls=0,
        limitation='Decision replay only: no counterfactual seller continuation or reward. Generator arms have identical plans by design.',
        decisions=results),ensure_ascii=False,indent=2))
    print(json.dumps(dict(decisions=len(results),historical_full_parity=True,output=str(out))))


if __name__=='__main__':main()

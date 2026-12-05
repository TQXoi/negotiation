"""Offline invariants: historical parity, interventions, privacy, and persistent quota."""
import json
import sys
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from framework.bpg.component_ablation_20261128 import ComponentAblationAgent, ARMS
from framework.bpg.concession_controller_20261124 import ConcessionAgent, Reading
from framework.bpg.concession_v3_20261125 import Z3_PARAMS, z3_belief_factory
from framework.bpg.dialogue import Episode, SellerResponse
from framework.bpg.planner import NegotiationState
from framework.bpg.frontier_smoke_20261128 import CallLedger, public_state, validate_plan, validate_schema, PLAN_SCHEMA


def fixture(t):
    responses = [SellerResponse(i, i, "counter", 95-i*2, "Final price", 25+i*7,
                               None if i==1 else 25+(i-1)*7, None if i==1 else 95-(i-1)*2,
                               2*(i-1), i-1) for i in range(1,t)]
    ep = Episode("test", "it", "c", "item", 100, 125, 6, "test", "test", responses=responses)
    state = NegotiationState(round_id=t, max_turns=6, budget=100, list_price=125, title="item",
                             my_offers=[r.buyer_offer for r in responses],
                             seller_counter=responses[-1].price if responses else None,
                             seller_counters=[r.price for r in responses])
    return ep, state


class Tests(unittest.TestCase):
    def test_full_parity_including_language(self):
        cq = {"it": (.55,.74,.90)}
        for t in range(1,7):
            old = ConcessionAgent(None,z3_belief_factory(cq),cq,Z3_PARAMS,runner=object())
            new = ComponentAblationAgent(None,cq,"z3_full",runner=object())
            for agent in (old,new):
                agent.read = lambda ep, last: Reading.parse('{"stance":"final","leaving":true}')
            ep, state = fixture(t)
            a,b = old.decide(ep,state)[0],new.decide(ep,state)[0]
            self.assertEqual((a.action,a.price,a.diagnostics),(b.action,b.price,b.diagnostics))

    def test_prior_removed_from_all_paths(self):
        for t in range(1,7):
            plans=[]
            for cq in ({"it":(.1,.2,.3)},{"it":(.8,.9,1.1)}):
                a=ComponentAblationAgent(None,cq,"z3_no_prior")
                self.assertEqual(a.cost_q,{})
                plans.append(a.decide(*fixture(t))[0].to_dict())
            self.assertEqual(plans[0],plans[1])

    def test_all_arms_legal_and_schedule_flat(self):
        for arm in ARMS:
            a=ComponentAblationAgent(None,{"it":(.55,.74,.9)},arm)
            for t in range(1,7):
                plan,_=a.decide(*fixture(t))
                self.assertTrue(0 <= plan.price <= 100)
            if not ARMS[arm].schedule:
                self.assertEqual([a.schedule(t,6,.37) for t in range(1,7)],[.37]*6)

    def test_persistent_cap_and_failed_reservation(self):
        with tempfile.TemporaryDirectory() as directory:
            for i in range(24):
                ledger=CallLedger(directory)
                n=ledger.reserve("test","x")
                self.assertEqual(n,i+1)
                ledger.event(dict(event="completed",call=n))
            with self.assertRaises(RuntimeError):
                CallLedger(directory).reserve("overflow","x")
        with tempfile.TemporaryDirectory() as directory:
            CallLedger(directory).reserve("crashed","x")
            with self.assertRaises(RuntimeError):
                CallLedger(directory).reserve("restart","x")

    def test_private_information_never_serialized(self):
        s=SimpleNamespace(title="item",description="desc",features="feature",quantity=1,
                          buyer_budget=100,reference_price=125,seller_cost=SECRET)
        h=[dict(role="seller",round=1,action=dict(action="offer",price=90,raw="SECRET"),
                message="Thought: PRIVATE_COST_SECRET\nTalk: My ask is 90.\nAction: [SELL] $90")]
        a=public_state(s,h,2,6)
        s.seller_cost=99999
        self.assertEqual(a,public_state(s,h,2,6))
        self.assertNotIn("SECRET",json.dumps(a))
        self.assertNotIn("seller_cost",json.dumps(a))

    def test_reject_invalid_plan_without_price_repair(self):
        state=dict(budget=100,standing_seller_offer=90)
        for plan in (dict(action="ACCEPT",price=89),dict(action="OFFER",price=101),
                     dict(action="OFFER",price=float("nan")),dict(action="WALK",price=1)):
            with self.assertRaises(ValueError):validate_plan(plan,state)
        validate_plan(dict(action="ACCEPT",price=90),state)
        with self.assertRaises(ValueError):
            validate_schema(dict(action="OFFER",price=50,decision_summary="x",extra=1),PLAN_SCHEMA)


SECRET=13.123456789
if __name__ == "__main__":unittest.main()

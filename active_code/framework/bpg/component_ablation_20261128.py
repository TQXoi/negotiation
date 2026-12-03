"""Frozen Z3 component interventions. No global monkey-patches; historical Z3 stays unchanged."""
from dataclasses import asdict, dataclass, replace
import numpy as np
from . import concession_controller_20261124 as c
from .concession_v3_20261125 import Z3_PARAMS, z3_belief_factory
from .planner import Plan, enforce


@dataclass(frozen=True)
class Ablation:
    prior: bool = True
    schedule: bool = True
    language: bool = True
    action_signal: bool = True
    online_belief: bool = True
    risk: bool = True
    early_accept: bool = True
    min_step: bool = True
    belief_bounds: bool = True
    terminal_accept: bool = True
    llm_generator: bool = True


ARMS = {
    'z3_full': Ablation(),
    'z3_no_prior': Ablation(prior=False),
    'z3_no_schedule': Ablation(schedule=False),
    'z3_no_prior_no_schedule': Ablation(prior=False, schedule=False),
    'z3_no_language': Ablation(language=False),
    'z3_no_action_signal': Ablation(action_signal=False),
    'z3_frozen_belief': Ablation(online_belief=False),
    'z3_no_risk': Ablation(risk=False, early_accept=False),
    'z3_no_early_accept': Ablation(early_accept=False),
    'z3_no_min_step': Ablation(min_step=False),
    'z3_no_belief_bounds': Ablation(belief_bounds=False),
    'z3_no_terminal_accept': Ablation(terminal_accept=False),
    'z3_template_generator': Ablation(llm_generator=False),
    'z3_skeleton_only': Ablation(language=False, action_signal=False, online_belief=False,
                               risk=False, early_accept=False, min_step=False, belief_bounds=False),
}


class ComponentAblationAgent(c.ConcessionAgent):
    def __init__(self, generator, cost_quantiles, arm, runner=None):
        self.ablation = ARMS[arm]
        a = self.ablation
        # No-prior removes ALL three channels: opening, cost floor, hazard cost features.
        cq = cost_quantiles if a.prior else {}
        params = replace(Z3_PARAMS, use_language=a.language, w_a=1.0 if a.action_signal else 0.0,
                         w_h=Z3_PARAMS.w_h if a.risk else 0.0,
                         walk_cap_tol=Z3_PARAMS.walk_cap_tol if a.risk else None,
                         accept_early_from=3 if a.early_accept and a.risk else None,
                         min_step=Z3_PARAMS.min_step if a.min_step else 0.0)
        super().__init__(generator, z3_belief_factory(cq), cq, params, runner=runner, name=arm)

    def schedule(self, t, T, x1):
        # Removing time escalation keeps a fixed opening anchor. Other components can still concede.
        return c.skeleton(t, T, x1, self.p) if self.ablation.schedule else x1

    def decide(self, ep, state):
        from .agent import BPGAgent
        a, p, B = self.ablation, self.p, state.budget
        t, T = state.round_id, state.max_turns
        q = self.cost_q.get(ep.item_id)
        c10, c50 = (q[0], q[1]) if q else (None, None)
        x1 = c.opening(c50, p)
        s = self.schedule(t, T, x1)
        belief = self.belief_factory(ep if a.online_belief else replace(ep, responses=[]))
        if not a.online_belief:
            # Public previous offer is needed for the fixed hazard feature, not a posterior update.
            belief.prev_x = state.last_offer / B if state.last_offer is not None else np.nan
        post, aT = belief.posterior, belief.g.aT
        q_stop = c.weighted_quantile(aT, post, p.stop_q)
        q_last = c.weighted_quantile(aT, post, p.last_q)
        counters = tuple(r.price/B for r in ep.responses if r.action=='counter' and r.price is not None)
        last = ep.responses[-1] if ep.responses else None
        action = c.action_signal(counters, last.action if last else None, t, T, p) if a.action_signal else 0.0
        reading, language = None, 0.0
        if a.language and self.runner is not None and last is not None:
            reading = self.read(ep, last)
            prev = self.read(ep, ep.responses[-2]).score() if len(ep.responses)>=2 else None
            language = c.language_signal(reading.score(), prev, p)
        counter_b = state.seller_counter/B if state.seller_counter is not None else None
        risk = (lambda xs: belief.walk_prob(xs,t,T)) if a.risk else None
        h = c.walk_signal(risk,s,counter_b,p) if risk is not None else None
        delta, sig = c.combine(action,language,h,p)
        last_b = state.last_offer/B if state.last_offer is not None else None
        lo, hi = c.bounds(t,T,last_b,q_stop,q_last,c10,p) if a.belief_bounds else (last_b or 0.0,1.0 if t<T else p.last_cap)
        hi0=hi
        if risk is not None: hi=max(hi,c.walk_cap(hi,t,T,risk,counter_b,p))
        x=c.min_step_floor(c.offer_price(s,delta,lo,hi),t,T,last_b,p)
        diag=dict(x1=round(x1,4),skeleton=round(s,4),signals=sig,lower=round(lo,4),upper=round(hi,4),
                  upper_before_walk_cap=round(hi0,4),stop_q_price=round(q_stop,4),last_q_price=round(q_last,4),
                  cost_q10=c10,cost_q50=c50,offer_over_B=round(x,4),reading=asdict(reading) if reading else None)
        early=False
        if state.seller_counter is not None and p.accept_early_from is not None:
            q_fut=c.weighted_quantile(aT,post,p.accept_q)
            # Z3 has horizon=1. Reject extension rather than reintroduce the removed schedule in a future step.
            assert p.accept_horizon==1
            early,diag['early_accept']=c.early_accept(counter_b,t,T,x,last_b,x1,q_fut,
                lambda xs,k,prev:belief.walk_prob(xs,k,T,prev_x=np.nan if prev is None else prev),p)
        if a.terminal_accept and t>=T and state.seller_counter is not None and state.seller_counter<=B+1e-9:
            plan=Plan('ACCEPT',state.seller_counter,rationale='last round: accept any standing ask within budget',diagnostics=diag)
        elif early:
            plan=Plan('ACCEPT',state.seller_counter,rationale='walk risk: accepting now beats continuing',diagnostics=diag)
        else:
            plan=Plan('OFFER',x*B,rationale=f'skeleton {s:.3f} {delta:+.3f} -> {x:.3f} B',diagnostics=diag)
        plan.talking_points=BPGAgent._talking_points(state,[])
        return enforce(plan,state),{'belief':belief.summary(t,T),'ablation':asdict(a)}

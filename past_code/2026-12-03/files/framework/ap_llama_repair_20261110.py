"""Model-independent repairs for unreliable exact-price responses.

No current-task hidden labels, seller identity, or cross-episode memory.
This remains an offline-prior-assisted planner. All constants are predeclared.
"""
import threading
import numpy as np
from framework import ap_iterative_20261109 as previous

old = previous.old
core = old.core


def public_failures(history):
    """Protocol closes on price equality, not on the presence of MAKE_DEAL."""
    return [(r,x,s,prev) for r,x,s,prev in core.thread_pairs(history)
            if x is not None and prev is not None and abs(x-prev) <= .011 and abs(x-s) > .011]


def anchored_posterior(model, L, history, t_max=core.T_MAX, prior=None, hazard=None):
    """Keep uncertainty about minimum when exact-price replies are unstable.

    Mix the current softened posterior with the posterior before the first
    failed exact-price response. Weight n/(n+2) uses two pseudo-observations,
    just as the parent response updater. No hard inferred minimum/floor.
    """
    full, ledger = old.softened_posterior(model, L, history, t_max, prior, hazard)
    failures = public_failures(history)
    if not failures: return full, ledger
    first = failures[0][0]
    prefix = [h for h in history if int(h.get('round', 0) or 0) < first]
    anchor, _ = old.softened_posterior(model, L, prefix, t_max, prior, hazard)
    weight = len(failures)/(len(failures)+2.)
    mixed = (1-weight)*full+weight*anchor
    return mixed/mixed.sum(), ledger


def failed_quote_shifts(history, L):
    """Two signed empirical scenarios, shrunk with two zero-shift priors.

    Unlike a gap-based concession, an exact-price rejection can raise OR lower
    a quote even though offer equals ask. Work in public list-price units.
    """
    shifts = [(s-prev)/L for _,x,s,prev in public_failures(history)[-6:]]
    if not shifts: return (0., 0.)
    return tuple(float(x) for x in np.quantile([0.,0.]+shifts, [.25,.75]))


def evaluate(model, post, L, budget, t, ask, bank, info, history):
    offers, meets, reactive, _ = bank
    minimum = core.R_GRID[None,:]*L
    rates, peq = previous.response_estimates(model, info, L, t)
    shifts = failed_quote_shifts(history,L)
    values = []
    # Full crossing prevents coupling good concession with favourable quote drift.
    for offset in (0., .15):
        for shift in shifts:
            rate = np.clip(rates+offset,-.5,1.)[None,:]
            a = np.full((len(offers),len(core.R_GRID)),ask,dtype=float)
            alive = np.ones_like(a); value = np.zeros_like(a)
            for k in range(offers.shape[1]):
                match = meets[:,k,None] | (reactive[:,None] & (a <= offers[:,k,None]))
                x = np.where(match,np.minimum(a,budget),offers[:,k,None])
                equal = np.abs(x-a)<1e-6
                pa = np.where(equal,peq,model.p_agree(x,a,minimum,t+k))
                value += alive*pa*core.official_buyer_score(x,minimum,budget,t+k+1)
                alive *= 1-pa
                ordinary = a-rate*np.maximum(a-np.maximum(x,minimum),0.)
                a = np.maximum(0.,np.where(equal,a+shift*L,ordinary))
            values.append((value+alive*core.NO_DEAL)@post)
    return np.mean(values,axis=0)


def decide(config, base_plan, model, post, L, budget, t, last, ask, t_max, history):
    # Parent evaluator ablation is exactly unchanged, including candidate ordering.
    if not config.get('failed_quote_transition') or ask is None:
        result = previous.decide(dict(id=config['id'],public_dynamics=True),base_plan,
                                 model,post,L,budget,t,last,ask,t_max,history)
    else:
        info = previous.feedback(history,budget)
        bank = old.candidate_bank(L,budget,t,last,ask,t_max,extended=True)
        values = evaluate(model,post,L,budget,t,ask,bank,info,history)
        offers,meets,reactive,names = bank
        accepts = (ask <= budget) & (meets[:,0] | (reactive & (ask <= offers[:,0])))
        first = np.where(accepts,ask,np.minimum(budget,offers[:,0]))
        i = int(np.argmax(values))
        result = dict(action='ACCEPT' if accepts[i] else 'OFFER',price=round(float(first[i]),2),
                      value=float(values[i]),policy=names[i],candidate_count=len(names),
                      iterative_version=config['id'],failed_quote_shift_scenarios=list(failed_quote_shifts(history,L)))
    failures = public_failures(history)
    result.update(public_exact_failures=len(failures),anchor_weight=(len(failures)/(len(failures)+2.)
                  if config.get('anchor_belief') else 0.),failed_quote_transition=bool(config.get('failed_quote_transition')))
    return result


def install(config):
    if config.get('baseline') in ('v1','og'):
        previous.install(config); return
    if config.get('baseline') == 'r1_dynamics':
        previous.install(dict(id='r1_dynamics',public_dynamics=True)); return
    previous.parent.install('v1_probe')
    if config.get('anchor_belief'): core.posterior = anchored_posterior
    factory = core.make_buyer_respond
    def make(*args,**kwargs):
        respond = factory(*args,**kwargs)
        base_plan = core.plan
        local = threading.local()
        def plan(model,post,L,budget,t,last,ask,t_max=20):
            return decide(config,base_plan,model,post,L,budget,t,last,ask,t_max,getattr(local,'history',[]))
        core.plan = plan
        def wrapped(agent,history,state):
            _,public_history,_ = old.public_adapter(agent,history,state)
            local.history = public_history
            try: return respond(agent,history,state)
            finally: local.history = []
        return wrapped
    core.make_buyer_respond = make

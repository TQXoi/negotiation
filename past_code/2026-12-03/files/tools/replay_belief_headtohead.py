"""Offline head-to-head: deployed belief model vs feasibility x willingness."""
import sys, glob, json, ast, random, collections
sys.path.insert(0,'/work5/qixint/negotiation_final')
import numpy as np
from framework.feasibility_willingness_belief import (
    FeasibilityWillingnessBelief, ReservationPosterior, WillingnessModel)
from framework.schemas import CanonicalState, IssueSpec, NegotiationObservation

def load():
    eps=[]
    for f in glob.glob('/work5/qixint/negotiation_final/runs/simple/**/universal_framework_v5_9_episodes.jsonl', recursive=True):
        for line in open(f,errors='ignore'):
            try: d=json.loads(line)
            except Exception: continue
            sc=d['scenario']; B=float(sc['buyer_budget'])
            ev=[]
            for t in d['transcript']:
                a=t['action']
                if isinstance(a,str):
                    try: a=ast.literal_eval(a)
                    except Exception: continue
                ev.append((int(t['round']), t['role'], a.get('action'),
                           (a.get('price')/B if a.get('price') is not None else None)))
            # deployed model's own p_accept for the selected action, per round
            dep={}
            for tr in (d.get('framework_trace') or []):
                sel=next((c for c in tr['ranked_candidates']
                          if c['candidate']['candidate_id']==tr['selected_candidate_id']), None)
                if sel and sel['candidate']['action_type']=='offer':
                    dep[int(tr['turn'])]=sel['p_accept']
            eps.append(dict(sid=sc['item_id'], B=B, r=float(sc['seller_cost'])/B,
                            ev=ev, dep=dep, n=int(d['rounds'] or 1)))
    return eps

def state_for(turn, n):
    return CanonicalState(session_id='s', environment_id='simple', self_id='buyer', role='buyer',
                          counterparty_id='seller', turn=turn, max_turns=max(n,1),
                          issues=[IssueSpec(name='price', kind='price')], own_value_scale=1.0)

def obs(rtype, price=None, tested=None):
    return NegotiationObservation(observation_id='o', turn=0, actor_id='seller',
                                  counterparty_id='seller', response_type=rtype)

def replay(e, prior, wm, collect_feas=False):
    """Return rows (turn, feasibility, willingness, p_new, y, p_dep)."""
    b=FeasibilityWillingnessBelief(posterior=ReservationPosterior(mass=list(prior.mass), prior=list(prior.prior)),
                                   willingness=wm)
    rows=[]; pend=None
    for (rnd,role,act,p) in e['ev']:
        if role=='buyer':
            if act=='offer' and p is not None:
                st=state_for(rnd, e['n'])
                feas=b.posterior.cdf(p); will=b.willingness.value(st, b.remaining_room())
                rows.append([rnd, feas, will, feas*will, None, e['dep'].get(rnd)])
                pend=(len(rows)-1, p, rnd)
        else:
            if pend is not None:
                i,p,rnd=pend
                rows[i][4] = 1 if act=='accept' else 0
                st=state_for(rnd, e['n'])
                b.observe(obs('accept' if act=='accept' else 'reject'), st, p,
                          p if act in ('offer','counter') else None)
                pend=None
            elif act in ('offer','counter') and p is not None:
                b.observe(obs('counter'), state_for(rnd,e['n']), None, p)
    return [r for r in rows if r[4] is not None], b

def main():
    eps=load()
    scens=sorted({e['sid'] for e in eps}); rng=random.Random(0)
    B_dep=[];B_new=[];B_con=[];B_lr=[]
    widths=collections.defaultdict(list); rel=collections.defaultdict(list)
    for rep in range(120):
        sh=scens[:]; rng.shuffle(sh); cut=int(0.7*len(sh)); trs=set(sh[:cut])
        tr=[e for e in eps if e['sid'] in trs]; te=[e for e in eps if e['sid'] not in trs]
        # population prior from TRAIN scenarios only (opponent types seen before)
        prior=ReservationPosterior.from_population([e['r'] for e in tr])
        # --- fit W by MLE given F: iterate twice (F depends on W through refusals)
        wm=WillingnessModel()
        for _ in range(2):
            num=np.zeros(6); den=np.zeros(6)
            for e in tr:
                rows,_=replay(e, prior, wm)
                for (rnd,feas,will,pn,y,pd) in rows:
                    bkt=min(5,max(0,rnd-1)); num[bkt]+=y; den[bkt]+=feas
            wm=WillingnessModel(by_progress=tuple(
                float(min(0.97,max(0.005,(num[i]+0.5)/(den[i]+2.0)))) for i in range(6)))
        P=[];Y=[];D=[]
        for e in te:
            rows,bel=replay(e, prior, wm)
            for (rnd,feas,will,pn,y,pd) in rows:
                P.append(pn); Y.append(y); D.append(pd if pd is not None else np.nan)
                lo,hi=bel.posterior.interval(); widths[rnd].append(hi-lo)
                rel[rnd].append(bel.calibration.reliability)
        P=np.array(P);Y=np.array(Y,float);D=np.array(D,float)
        m=~np.isnan(D)
        ytr=[]
        for e in tr:
            rows,_=replay(e,prior,wm); ytr+= [r[4] for r in rows]
        base=float(np.mean(ytr))
        B_new.append(float(np.mean((P[m]-Y[m])**2)))
        B_dep.append(float(np.mean((D[m]-Y[m])**2)))
        B_con.append(float(np.mean((base-Y[m])**2)))
    def ci(v):
        v=sorted(v); return float(np.mean(v)), v[int(.025*len(v))], v[int(.975*len(v))-1]
    print(f"paired on identical rows, 120 scenario-level 70/30 splits\n")
    print(f"{'model':<44}{'Brier':>9}")
    print(f"{'deployed V5.9 belief model':<44}{np.mean(B_dep):>9.4f}")
    print(f"{'constant base rate':<44}{np.mean(B_con):>9.4f}")
    print(f"{'NEW  feasibility x willingness':<44}{np.mean(B_new):>9.4f}")
    for lab,a,b_ in [('NEW vs deployed',B_dep,B_new),('NEW vs constant',B_con,B_new)]:
        d=[x-y for x,y in zip(a,b_)]; m,l,h=ci(d)
        print(f"  {lab:<28} Δ {m:+.4f}  [{l:+.4f}, {h:+.4f}]  wins {sum(1 for x in d if x>0)}/{len(d)}")
    print("\nposterior 90% interval width by round (confidence growth):")
    for k in sorted(widths):
        if len(widths[k])>50: print(f"  round {k}: n={len(widths[k]):5d}  width={np.mean(widths[k]):.3f}  measured_reliability={np.mean(rel[k]):.3f}")

main()

import sys,json,glob
from load import *
def show(s,a,sd,t,E,verbose=False):
    e=E[(s,a,sd,t)];B=e['B']
    tr=[json.loads(l) for l in open(glob.glob(e['dir']+f"traces/*__{e['task']}.jsonl")[0])]
    mins=' '.join(f"{k[:7]}={v/B:.3f}" for k,v in sorted(e['mins'].items()))
    print(f"### {s} {a} {sd} {t} B={B} {mins} -> {e['status']} sel={e['sel']} price={(e['price'] or 0)/B:.3f}B r={e['rounds']} score={e['score']:.1f}")
    di=0;decs=e['dec']
    for x in tr:
        if x['role']=='buyer':
            d=decs[di]['decision'] if di<len(decs) else {};di+=1
            cand=''
            if d.get('candidates'):
                cand=' | '+' '.join(f"{c.get('name',c.get('policy'))}:{c.get('action','')[:1]}{(c.get('price',c.get('first_offer')) or 0)/B:.3f}={c['value']:.1f}" for c in d['candidates'])
            pg=d.get('probability_gain') or (d.get('belief') or {}).get('probability_gain')
            print(f" r{x['round']:<2} {x['thread'][-8:]:8s} BUYER  {d.get('action','?'):6s} {(x['price'] or 0)/B:.3f}B deal={x['make_deal']} pol={d.get('policy')} why={d.get('reason')} gain={d.get('predicted_gain')}{cand if verbose else ''}")
        else:
            print(f" r{x['round']:<2} {x['thread'][-8:]:8s}   SELLER        {(x['price'] or 0)/B:.3f}B min={x['limit']/B:.3f}B")
if __name__=='__main__':
    E=load()
    for spec in sys.argv[1:]:
        s,a,sd,t=spec.split(',');show(s,a,SEEDS[int(sd)],t,E,verbose=True)

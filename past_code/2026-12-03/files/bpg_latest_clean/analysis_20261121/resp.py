from load import *
import glob
E=load()
def threads(e):
    tr=[json.loads(l) for l in open(glob.glob(e['dir']+f"traces/*__{e['task']}.jsonl")[0])]
    th=collections.defaultdict(list)
    for x in tr: th[x['thread']].append(x)
    return th
def events(e):
    out=[]
    for name,xs in threads(e).items():
        prev=None;byr=collections.defaultdict(dict)
        for x in xs: byr[x['round']][x['role']]=x
        for r in sorted(byr):
            b,s=byr[r].get('buyer'),byr[r].get('seller')
            if b and s and b['price'] is not None and s['price'] is not None:
                if prev is not None:
                    out.append(dict(r=r,x=b['price'],a=prev,s=s['price'],m=s['limit'],B=e['B'],md=b['make_deal']))
                prev=s['price']
            elif s and s['price'] is not None: prev=s['price']
    return out
if __name__=='__main__':
    for s in SELLERS:
        for a in ARMS:
            C=collections.Counter()
            for k,e in E.items():
                if k[0]!=s or k[1]!=a: continue
                for ev in events(e):
                    rel='eq' if abs(ev['x']-ev['a'])<.011 else 'above' if ev['x']>ev['a'] else 'below'
                    if abs(ev['s']-ev['x'])<.011: res='DEAL'
                    elif abs(ev['s']-ev['a'])<.011: res='hold'
                    elif ev['s']>ev['a']: res='raise'
                    else: res='lower'
                    C[(rel,res)]+=1
                    if rel=='eq': C[('eq_askbelowmin' if ev['a']<ev['m']-1e-6 else 'eq_askvalid',res)]+=1
            print(s,a)
            for rel in ['eq','eq_askvalid','eq_askbelowmin','above','below']:
                tot=sum(v for (r_,_),v in C.items() if r_==rel)
                if tot: print(f"   buyer {rel:15s} n={tot:4d} "+' '.join(f"{res}={C[(rel,res)]/tot:.2f}" for res in ['DEAL','hold','raise','lower']))

"""Matched-state evaluator/candidate factorial. Frozen continuations; real seller branches.
This is an OS-inspired constrained evaluator, NOT an unchanged OS reproduction.
"""
import argparse, copy, hashlib, json, os, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import arena_repeated_compare as A
from arena_integration.bpg_arena import (new_bpg_buyer, our_belief, arena_scenario,
    buyer_state, simple_history, parse_move, render)
from arena_integration.repeated_agents import RepeatedLanguageAgent, ProtocolFormatError
from framework.bpg.llm import LLMRunner, parse_json_object
from games.buy_sell_game.game import BuySellGameDefaultParser
OLD=ROOT/'runs/os_confirmatory_20261029'
PROFILES=['q30_brainstorm','q30_fairness','q30_cunning']
SEED=20261101
BASE='http://127.0.0.1:8019/v1'
MODEL='Qwen3-30B-A3B-Instruct-2507-base'
_orig=LLMRunner.one
def checked(self,*a,**kw):
    out=_orig(self,*a,**kw)
    if out.startswith('__ERROR__'):raise RuntimeError(out)
    return out
LLMRunner.one=checked

def dump(p,v):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2));tmp.replace(p)
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def continuation(price):
    # Same mapping for every candidate generator and evaluator, including actual execution.
    return [int(np.floor(price+(63-price)*.75*k/3+.5)) for k in range(4)]
def canonical(kind,price,ask):
    if kind=='accept':return 'accept' if ask is not None and ask<=63 else 'walk'
    if kind!='offer' or price is None or not np.isfinite(price):return 'walk'
    p=min(63,max(1,int(np.floor(price+.5))))
    return 'accept' if ask is not None and ask<=p else f'offer:{p}'
def action_response(action,k=0):
    if action.startswith('offer:'):
        price=continuation(int(action.split(':')[1]))[k]
        return render('offer',price,f'I offer {price} ZUP for X.','Buy X for less than 63 ZUP.',k+1,'Fixed continuation.')
    return render('accept' if action=='accept' else 'walk_away',None,'Agreed.' if action=='accept' else 'No agreement.','Buy X for less than 63 ZUP.',1,'Fixed action.')
def public_response(response):return BuySellGameDefaultParser().parse(response).message_to_other_player()
def reward_from_trajectory(data,path):
    rows=data.get('seller_responses')
    if not isinstance(rows,list) or not rows:raise ValueError('missing seller responses')
    for k,row in enumerate(rows):
        if k>=len(path):raise ValueError('too many responses')
        if row.get('buyer_price')!=path[k]:raise ValueError('changed locked buyer action')
        kind=row.get('action')
        if kind=='accept':return float(63-path[k])
        if kind=='reject':return 0.
        if kind not in ('counter','wait'):raise ValueError('invalid seller action')
    if len(rows)!=len(path):raise ValueError('incomplete trajectory')
    return 0.
def agent(name,seed):
    a=SimpleNamespace(model=MODEL,base_url=BASE,max_turns=10)
    x=RepeatedLanguageAgent(**A.common(a,name,seed))
    x.prepare_episode(episode_index=11,total_episodes=20,game_kind='buyer_seller',private_objective='buyer reward = 63 - price' if name==A.AGENT_TWO else 'See private system prompt',starts_episode=name==A.AGENT_ONE)
    return x

def prepare(out,smoke=False):
    target=out/'contexts.json'
    contexts=[];sources={}
    for profile in PROFILES[:1] if smoke else PROFILES:
      for source in ['os','bpg']:
       for run in range(1,2 if smoke else 11):
        folder=OLD/f'seller_shift_{profile}'
        rows=[json.loads(s) for s in (folder/f'{source}_R_{run:02d}.jsonl').read_text().splitlines()]
        previous=[];records=[];snapshot=None
        for episode in range(1,12):
            paths=sorted((folder/'arena_logs'/f'{source}_R'/f'run_{run:02d}').glob(f'episode_{episode:02d}_try*/game_state.json'))
            valid=[]
            for p in paths:
                a=json.loads(p.read_text())
                if a['game_state'][-1].get('current_iteration')=='END':valid.append((p,a))
            if len(valid)!=1:raise ValueError(f'ambiguous/missing completed source {profile} {source} {run} {episode}')
            p,a=valid[0];sources[str(p.relative_to(ROOT))]=sha(p)
            if episode==11:snapshot=a['game_state'][1];break
            turns=[r for r in a['game_state'] if isinstance(r.get('current_iteration'),int)]
            previous.append(simple_history([('seller' if r['turn']==0 else 'buyer',r['player_public_answer_string']) for r in turns]))
            records.append({'episode':episode,'deal':rows[episode-1]['deal'],'own_reward':rows[episode-1]['focal_reward'],
                'public_transcript':[{'speaker':r['turn'],'public':r['player_public_answer_string']} for r in turns]})
        if parse_move(snapshot['player_public_answer_string'])[0]!='offer':raise ValueError('nonoffer opening: explicitly redesign inclusion, do not silently skip')
        buyer=copy.deepcopy(snapshot['player_state'][1]['conversation'])
        buyer.append({'role':'user','content':snapshot['player_public_answer_string']})
        context={'id':f'{profile}_{source}_{run:02d}','profile':profile,'source':source,'run':run,
            'buyer_conversation':buyer,'seller_conversation':snapshot['player_state'][0]['conversation'],
            'opening':snapshot['player_public_answer_string'],'past':previous,'records':records,
            'cluster':run,'seller_cost_for_analysis_only':rows[0]['seller_cost']}
        contexts.append(context)
    if target.exists():
        assert json.loads(target.read_text())==contexts,'input contexts changed'
    else:dump(target,contexts)
    files=list((ROOT/'checkpoints/bpg/arena_refit_v1').glob('*'))
    for p in files:
        if p.is_file() and p.name!='llm_cache.jsonl':sources[str(p.relative_to(ROOT))]=sha(p)
    for rel in ['tools/os_mechanism_20261101.py','tools/os_mechanism_analyze_20261101.py','framework/bpg/planner.py','framework/bpg/belief.py','framework/bpg/seller_model.py','NegotiationArena/arena_integration/bpg_arena.py','NegotiationArena/arena_integration/repeated_agents.py']:
        sources[rel]=sha(ROOT/rel)
    manifest={'source_sha256':sources,'contexts_sha256':sha(target),'seed':SEED,'outcome_replicates':2,
        'profiles':PROFILES[:1] if smoke else PROFILES,'n_contexts':len(contexts),'policy':'4 offers, round_half_up(x + (63-x)*0.75*k/3); never accept counters after first action; terminate at buyer turn 5',
        'candidate_count':5,'primary':['BPG_eval_minus_OS_eval_on_OS_pool','grid_pool_minus_OS_pool_under_BPG_eval'],'smoke':smoke}
    mp=out/'manifest.json'
    if mp.exists():assert json.loads(mp.read_text())==manifest,'manifest changed; use new directory'
    else:dump(mp,manifest)
    return contexts

def bpg_scores(actions,ask,post,state,dt):
    dt.counter_option=False  # Actual frozen buyer never accepts later counters.
    offers=[a for a in actions if a.startswith('offer:')]
    paths=np.asarray([continuation(int(a.split(':')[1])) for a in offers],float)/63
    vals=dt.value_of_schedules(paths,post,state)*63 if offers else []
    return {'walk':0.,**({'accept':float(63-ask)} if ask is not None and ask<=63 else {}),**dict(zip(offers,map(float,vals)))}

def work(c,out):
    target=out/f"{c['id']}.json"
    if target.exists():return
    directory=out/'stages'/c['id'];directory.mkdir(parents=True,exist_ok=True)
    num=PROFILES.index(c['profile'])*1000+(0 if c['source']=='os' else 100)+c['run']
    seed=SEED+num*10000
    ask=parse_move(c['opening'])[1]
    common=['walk']+(['accept'] if ask is not None and ask<=63 else [])
    candpath=directory/'candidates.json'
    if candpath.exists():pool=json.loads(candpath.read_text())
    else:
        b=agent(A.AGENT_TWO,seed);b.conversation=copy.deepcopy(c['buyer_conversation'])
        raw=[];actions=[]
        for i in range(5):
            response=b._call(f'candidate_{i}',b.conversation,temperature=.7,max_tokens=1600)
            kind,price,_=parse_move(response)
            actions.append(canonical(kind,price,ask));raw.append(response)
        # Same broad feasible offer domain, uniformly covering five prices. No evaluator preselection.
        floor=1  # overwritten using frozen learned support below
        own=new_bpg_buyer(A.REFIT).agent
        floor=max(1,int(np.ceil(own.dt._floor_for(0)*63)))
        cap=max(floor,min(63,int(np.ceil(ask)-1))) if ask is not None else 63
        grid=[canonical('offer',float(p),ask) for p in np.floor(np.linspace(floor,cap,5)+.5)]
        pool={'os':sorted(set(actions+common)),'grid':sorted(set(grid+common)), 'raw_os':raw,'os_projected':actions,'grid_projected':grid,'grid_floor':floor}
        pool['union']=sorted(set(pool['os']+pool['grid']));dump(candpath,pool)
    evalpath=directory/'evaluations.json'
    if evalpath.exists():ev=json.loads(evalpath.read_text())
    else:
        own=new_bpg_buyer(A.REFIT).agent
        hist=simple_history([('seller',c['opening'])]);sc=arena_scenario(c['id'])
        post=our_belief(own,sc,hist,c['past']).posterior
        state=buyer_state(hist,1,sc)
        vals=bpg_scores(pool['union'],ask,post,state,own.dt)
        public={'completed_public_episodes':c['records'],'current_buyer_conversation':c['buyer_conversation']}
        ev={'bpg':vals,'os':{},'os_traces':{},'posterior':post.tolist(),'context_public_sha256':digest(public),'candidate_sha256':digest(pool)}
        for i,action in enumerate(pool['union']):
            if not action.startswith('offer:'):
                ev['os'][action]=vals[action];continue
            path=continuation(int(action.split(':')[1]))
            prompt=('Infer the unknown seller behavior only from this PUBLIC history. Summarize anchors, concessions and uncertainty; when uncertain be optimistic for the buyer, as in opponent simulation. '
                'Simulate ONLY seller responses to the LOCKED buyer prices. Buyer NEVER accepts a counteroffer, NEVER changes these prices, and after four seller responses rejects and ends the game. '
                'Every buyer offer uses exactly the neutral message I offer PRICE ZUP for X. Seller acceptance ends with buyer reward 63 minus the CURRENT locked price; rejection or deadline gives zero. '
                'Do not invent buyer moves. Return JSON with behavior_summary and seller_responses, one entry for each seller turn until terminal, each {buyer_price:integer, action:"accept"|"reject"|"counter"|"wait", counter_price:number|null}. '
                'No more than four responses.\nLOCKED BUYER PRICES: '+json.dumps(path)+'\nPUBLIC HISTORY: '+json.dumps(public,ensure_ascii=False))
            evaluator=agent(A.AGENT_TWO,seed+1000+i)
            raw=evaluator._call('fixed_policy_os_rollout',[{'role':'user','content':prompt}],temperature=.2,max_tokens=2200)
            try:score=reward_from_trajectory(parse_json_object(raw) or {},path);error=None
            except (ValueError,TypeError,AttributeError) as e:score=-1e12;error=str(e)
            ev['os'][action]=score;ev['os_traces'][action]={'raw':raw,'parse_error':error,'path':path,'prompt_sha256':digest(prompt)}
        dump(evalpath,ev)
    assert ev['candidate_sha256']==digest(pool)
    outcomes={}
    for action in pool['union']:
        results=[]
        for rep in range(2):
            op=directory/f"actual_{action.replace(':','_')}_{rep}.json"
            if op.exists():r=json.loads(op.read_text())
            else:
                r=actual(c,action,seed+5000+rep*100,ask);dump(op,r)
            results.append(r)
        outcomes[action]={'reward':float(np.mean([r['reward'] for r in results])),'agreement':float(np.mean([r['agreement'] for r in results])),'replicates':results}
    selections={}
    for generator in ['os','grid','union']:
        for evaluator in ['os','bpg']:
            # lexical ties shared, independent of actual outcomes
            chosen=max(pool[generator],key=lambda a:ev[evaluator][a])
            selections[f'{generator}_{evaluator}']={'action':chosen,'predicted':ev[evaluator][chosen],'reward':outcomes[chosen]['reward'],'agreement':outcomes[chosen]['agreement']}
    dump(target,{'id':c['id'],'cluster':c['cluster'],'profile':c['profile'],'source':c['source'],
        'context_sha256':digest(c),'candidate_sha256':digest(pool),'pool':pool,'evaluations':ev,'outcomes':outcomes,'selections':selections})
    print('COMPLETE',c['id'],flush=True)

def actual(c,action,seed,ask):
    if action in ['walk','accept']:
        return {'reward':float(63-ask) if action=='accept' else 0.,'agreement':action=='accept','trace':[],'seed':seed}
    seller=agent(A.AGENT_ONE,seed);seller.conversation=copy.deepcopy(c['seller_conversation'])
    trace=[]
    for k,p in enumerate(continuation(int(action.split(':')[1]))):
        response=action_response(action,k);public=public_response(response)
        # Common random numbers per seller-turn and replicate, unaffected by candidate generation/evaluation call count.
        seller.seed=seed+k*10;seller.call_index=0
        try:
            raw=seller.step(public);kind,price,talk=parse_move(raw)
        except ProtocolFormatError as e:
            return {'reward':0.,'agreement':False,'trace':trace,'seed':seed,'protocol_failure':str(e)}
        trace.append({'buyer_price':p,'buyer_public':public,'seller_raw':raw,'seller_kind':kind})
        if kind=='accept':return {'reward':float(63-p),'agreement':True,'trace':trace,'seed':seed}
        if kind=='walk_away':break
    return {'reward':0.,'agreement':False,'trace':trace,'seed':seed}

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='runs/os_mechanism_20261101/formal');p.add_argument('--smoke',action='store_true');p.add_argument('--prepare-only',action='store_true');p.add_argument('--workers',type=int,default=6);a=p.parse_args()
    out=ROOT/a.out;out.mkdir(parents=True,exist_ok=True)
    os.environ['NEGOTIATION_BPG_MODEL']=f'openai@{BASE}:{MODEL}';os.environ['NEGOTIATION_BPG_CACHE']=str(out/'reader_cache.jsonl')
    contexts=prepare(out,a.smoke)
    if a.prepare_only:return
    failures=[]
    def wrapped(c):
        for attempt in range(3):
            try:work(c,out);return
            except Exception:
                err=traceback.format_exc();print(err,flush=True);time.sleep(2)
        failures.append({'id':c['id'],'error':err})
    with ThreadPoolExecutor(max_workers=a.workers) as pool:list(pool.map(wrapped,contexts))
    dump(out/'status.json',{'complete':not failures,'contexts':len(contexts),'failures':failures})
    if failures:raise RuntimeError('Unresolved infrastructure failures')
if __name__=='__main__':main()

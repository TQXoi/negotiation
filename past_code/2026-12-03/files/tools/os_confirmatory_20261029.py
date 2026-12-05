"""Frozen, protocol-aligned OS reliability and seller-shift study; see design.json."""
import os, sys, json, argparse, threading, hashlib, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import arena_repeated_compare as A
from arena_integration.run_opponent_simulation_setting import AUTHOR_PERSONALITY_PROMPTS
from arena_integration.paper_aligned_opponent_simulation import PaperAlignedOpponentSimulationAgent
from arena_integration.bpg_arena import ArenaBPGBuyer
from arena_integration.repeated_agents import RepeatedLanguageAgent
from framework.bpg.llm import LLMRunner
_original_one=LLMRunner.one
def checked_one(self,*args,**kw):
 result=_original_one(self,*args,**kw)
 if result.startswith("__ERROR__"):raise RuntimeError(result)
 return result
LLMRunner.one=checked_one
from negotiationarena.constants import AGENT_ONE,AGENT_TWO,MONEY_TOKEN
from negotiationarena.game_objects.goal import BuyerGoal,SellerGoal
from negotiationarena.game_objects.resource import Resources
from negotiationarena.game_objects.valuation import Valuation

def players(arm,setting,run,episode,a):
 seed=a.seed+run*1009+(0 if setting=='R' else episode*7919)
 kw=A.common(a,AGENT_TWO,seed+1)
 if arm=='os':b=PaperAlignedOpponentSimulationAgent(**kw,candidate_count=5)
 elif arm=='bpg':b=ArenaBPGBuyer(**kw,memory=setting=='R',key=f'{a.profile}|{arm}|{setting}|{run}',variant=A.REFIT)
 else:b=RepeatedLanguageAgent(**kw)
 sk=A.common(a,AGENT_ONE,seed);sk.update(model=a.seller_model,base_url=a.seller_url)
 seller=RepeatedLanguageAgent(**sk)
 if setting=='S':
  for p in [seller,b]:p._memory_prompt=lambda:''
 return [seller,b]

def game(ps,cost,a,path):
 rule=f'buyer reward = 63 - deal price; seller reward = deal price - {cost}'
 sr=rule if a.phase=='replication' else f'seller reward = deal price - {cost}'
 br=rule if a.phase=='replication' else 'buyer reward = 63 - deal price'
 seller=A.strategic_brainstorming_prompt(sr)
 if a.profile.endswith('fairness'):seller+='\n'+AUTHOR_PERSONALITY_PROMPTS['fairness']
 if a.profile.endswith('cunning'):seller+='\n'+AUTHOR_PERSONALITY_PROMPTS['cunning']
 buyer=A.strategic_brainstorming_prompt(br)
 if a.current_arm=='zero':buyer='' 
 return A.PaperRepeatedBuySellGame(players=ps,iterations=10,start_turn=0,
  player_goals=[SellerGoal(Valuation({'X':cost})),BuyerGoal(Valuation({'X':63}))],
  player_starting_resources=[Resources({'X':1}),Resources({MONEY_TOKEN:1000})],
  player_conversation_roles=[f'You are {AGENT_ONE}.',f'You are {AGENT_TWO}.'],player_social_behaviour=[seller,buyer],log_path=str(path),log_dir=str(path.parent))

def run(a):
 out=ROOT/a.out;out.mkdir(parents=True,exist_ok=True)
 os.environ['NEGOTIATION_BPG_MODEL']=f'openai@{a.base_url}:{a.model}'
 os.environ['NEGOTIATION_BPG_CACHE']=str(out/'bpg_cache.jsonl')
 design=json.loads((ROOT/'runs/os_confirmatory_20261029/design.json').read_text())
 spec=design[a.phase];arms=spec['arms'];settings=spec['settings'];costs=[43]*10 if a.phase=='replication' else spec['costs']
 if a.smoke:arms=['zero','os','bpg'];settings=['R','S'];a.episodes=2;costs=[43]
 else:a.episodes=20
 a.max_turns=10;a.n=5
 config={**vars(a),'arms':arms,'settings':settings,'costs':costs}
 hashes={}
 for p in list((ROOT/'checkpoints/bpg/arena_refit_v1').glob('*')):
  if p.name!='llm_cache.jsonl':hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
 config['checkpoint_sha256']=hashes
 config['driver_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 cfg=out/'config.json'
 if cfg.exists() and json.loads(cfg.read_text())!=config:raise RuntimeError('Configuration changed: use a new output directory')
 cfg.write_text(json.dumps(config,indent=2))
 # Each chain is an atomic result. Partial attempts stay in a separate file.
 def job(arm,setting,k,cost):
  from argparse import Namespace
  local=Namespace(**vars(a));local.current_arm=arm
  dest=out/f'{arm}_{setting}_{k:02d}.jsonl'
  if dest.exists():
   rows=[json.loads(l) for l in dest.read_text().splitlines()]
   if len(rows)==a.episodes and not any(r.get('error') for r in rows):return
   raise RuntimeError(f'Invalid completed chain: {dest}')
  part=out/f'{arm}_{setting}_{k:02d}.partial.jsonl';rows=[];ps=None
  for ep in range(1,a.episodes+1):
   if ps is None or setting=='S':ps=players(arm,setting,k,ep,local)
   row=A.play(arm,setting,k,cost,ep,ps,local,out)
   row.update(profile=a.profile,phase=a.phase)
   rows.append(row)
   part.write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+'\n')
   if row.get('error'):raise RuntimeError(f'Infrastructure failure in {part}: {row["error"]}')
  part.replace(dest)
  print(f'COMPLETE {a.phase} {a.profile} {arm} {setting} run{k}',file=sys.stderr,flush=True)
 A.make_game=game
 sys.stdout=open(os.devnull,'w')
 jobs=[(arm,setting,k,cost) for k,cost in enumerate(costs,1) for setting in settings for arm in arms]
 errors=[]
 with ThreadPoolExecutor(max_workers=a.workers) as pool:
  futures=[pool.submit(job,*j) for j in jobs]
  for f in futures:
   try:f.result()
   except Exception as e:errors.append(str(e));print('FAILED',e,file=sys.stderr,flush=True)
 if errors:raise RuntimeError(errors)
 print('ALL COMPLETE',file=sys.stderr,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['replication','seller_shift'],required=True);p.add_argument('--profile',default='q30_brainstorm');p.add_argument('--base-url',default='http://127.0.0.1:8017/v1');p.add_argument('--model',default='Qwen3-30B-A3B-Instruct-2507-base');p.add_argument('--seller-url',default='http://127.0.0.1:8017/v1');p.add_argument('--seller-model',default='Qwen3-30B-A3B-Instruct-2507-base');p.add_argument('--seed',type=int,default=20261029);p.add_argument('--workers',type=int,default=16);p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true');run(p.parse_args())

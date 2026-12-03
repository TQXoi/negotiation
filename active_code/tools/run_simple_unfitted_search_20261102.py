"""Frozen development screen then disjoint confirmation of unfitted policies.

No fitting. Development selects one of three online methods; confirmation is
automatic with no prompt/source edits. This is a small exploratory comparison,
not a new blind benchmark: the source pool has been used by earlier research.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
 os.environ[name]='1'
os.environ['NEGOTIATION_REDACT_PRIVATE_THOUGHT']='1'
os.environ['OPENAI_API_KEY']='dummy'
os.environ['OPENAI_REQUEST_TIMEOUT']='300'
for name in ('NEGOTIATION_RESPONSE_CACHE_JSONL','NEGOTIATION_REQUEST_SEED_BASE','NEGOTIATION_MAX_CONTEXT_TOKENS','NEGOTIATION_MAX_OUTPUT_TOKENS'):
 os.environ.pop(name,None)

import argparse,fcntl,hashlib,json,re,sys,time,traceback,urllib.request
from concurrent.futures import ThreadPoolExecutor,as_completed
from dataclasses import asdict,fields
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from experiments.model_clients import ModelClient,make_model_client
from experiments.external_comparisons.run_rlvr_negotiation_paper_eval import RLVRScenario,run_episode
from Simple_Env.buyer.factory import make_buyer
from Simple_Env.seller import make_seller

OUT=ROOT/'runs/simple_unfitted_search_20261102'
REPORT=ROOT/'docs/shared/2026-11-02_无离线拟合策略筛选_实时报告_CN.md'
ARMS=['direct_prompt','opponent_simulation','og_shared_narrator',
      'bpg_online_episode','bpg_online_consistent','bpg_online_schedules']
NEW=ARMS[3:]
MODEL='openai@http://127.0.0.1:8004/v1:Qwen3-30B-A3B-Instruct-2507-base'


def atomic(path,value):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(value);tmp.replace(path)


def public_history(history):
 result=[]
 for row in history:
  message=re.sub(r'<think>.*?(?:</think>|\Z)','',str(row.get('message','')),flags=re.I|re.S)
  message=re.sub(r'^[ \t]*Thought\s*:.*?(?=^[ \t]*(?:Talk|Action)\s*:|\Z)','',message,flags=re.I|re.M|re.S)
  act=row.get('action') or {}
  result.append({'role':row.get('role'),'round':row.get('round'),'message':message,
      'action':{**{k:act.get(k) for k in ('role','action','price','valid','item_spec')},'raw':message}})
 return result


class PublicAgent:
 def __init__(self,agent):self.agent=agent
 def act(self,**kwargs):
  kwargs['history']=public_history(kwargs['history'])
  return self.agent.act(**kwargs)


class AuditedClient(ModelClient):
 def __init__(self,path,role,item,seed):
  self.base=make_model_client(MODEL);self.path=path;self.role=role;self.item=item;self.seed=seed
  self.provider,self.model_id=self.base.provider,self.base.model_id
  self.index=0;self.events=[]
 def generate_messages(self,messages,max_tokens,temperature,top_p,**kwargs):
  self.index+=1
  # Independent OS candidates, paired seller random streams. Identical OS
  # candidate prompts must not get a prompt-hash seed reused for all N samples.
  kwargs.setdefault('seed',int(hashlib.sha256(f'{self.seed}|{self.item}|{self.role}|{self.index}'.encode()).hexdigest()[:7],16))
  kwargs['extra_body']={'chat_template_kwargs':{'enable_thinking':False}}
  start=time.monotonic();event={'role':self.role,'call':self.index,'messages':messages,
   'max_tokens':max_tokens,'temperature':temperature,'seed':kwargs['seed'],'error':None}
  try:
   result=self.base.generate_messages(messages,max_tokens,temperature,top_p,**kwargs)
   event.update(output=result.text,usage=(result.raw or {}).get('usage',{}))
   return result
  except BaseException as exc:
   event['error']=repr(exc);raise
  finally:
   event['seconds']=time.monotonic()-start;self.events.append(event)
   with self.path.open('a') as f:f.write(json.dumps(event,ensure_ascii=False)+'\n')


def evaluate(phase,arm,scenario,seed):
 target=OUT/phase/arm/scenario.item_id;target.mkdir(parents=True,exist_ok=True)
 start=time.monotonic()
 buyer_client=AuditedClient(target/'usage.jsonl','buyer',scenario.item_id,seed)
 seller_client=AuditedClient(target/'usage.jsonl','seller',scenario.item_id,seed)
 try:
  buyer=PublicAgent(make_buyer(arm,buyer_client,4000,.7,1.,candidate_offer_k=5))
  seller=PublicAgent(make_seller('default',seller_client,4000,.7,1.,'neutral'))
  episode=run_episode(variant=arm,scenario=scenario,rollout=0,buyer=buyer,seller=seller,max_turns=6)
  data=asdict(episode);atomic(target/'episode.json',json.dumps(data,ensure_ascii=False,indent=2))
  traces=data['framework_trace'];diagnostics={
   'prediction_retries':sum(len(t.get('bpg',{}).get('prediction_validation_errors',[])) for t in traces),
   'generator_fallbacks':sum(t.get('bpg',{}).get('generator',{}).get('source')=='template' for t in traces),
   'protocol_projected_cells':sum(x['cells'] for t in traces for x in t.get('bpg',{}).get('prediction',{}).get('protocol_projections',[])),
   'os_parse_defaults':sum('trajectory' not in x for e in buyer_client.events if 'Return JSON only:' in e['messages'][0]['content'] and 'opponent-policy simulation' in e['messages'][0]['content'] for x in [_json_object(e.get('output',''))])}
  row={'phase':phase,'arm':arm,'item':scenario.item_id,'seed':seed,'mi':scenario.mi,
       'status':episode.status,'reward':episode.reward,'deal':episode.status=='deal','rounds':episode.rounds,
       'final_price':episode.final_price,'first_offer_ratio':episode.first_turn_offer_ratio,
       'failure':None,'diagnostics':diagnostics}
 except Exception as exc:
  atomic(target/'failure.txt',traceback.format_exc())
  row={'phase':phase,'arm':arm,'item':scenario.item_id,'seed':seed,'mi':scenario.mi,
       'status':'policy_failure','reward':0.,'deal':False,'failure':repr(exc)[:500]}
 events=buyer_client.events+seller_client.events
 row.update(seconds=time.monotonic()-start,transport_errors=sum(e['error'] is not None for e in events),
   usage={role:{'calls':len(ev:=[e for e in events if e['role']==role]),
                'tokens':sum((e.get('usage') or {}).get('total_tokens',0) for e in ev)} for role in ('buyer','seller')})
 atomic(target/'result.json',json.dumps(row,ensure_ascii=False,indent=2));return row


def _json_object(text):
 try:return json.loads(text[text.index('{'):text.rindex('}')+1])
 except (ValueError,TypeError):return {}


def summarize(rows):
 groups=[]
 for phase in ('development','confirmation'):
  for arm in ARMS:
   rr=[r for r in rows if r['phase']==phase and r['arm']==arm]
   if not rr:continue
   valid=[r for r in rr if not r['transport_errors']]
   mi=[r for r in valid if r['mi']]
   groups.append({'phase':phase,'arm':arm,'completed':len(rr),'valid_transport':len(valid),
    'policy_failures':sum(r['failure'] is not None for r in valid),
    'reward':float(np.mean([r['reward'] for r in valid])) if valid else None,
    'mi_reward':float(np.mean([r['reward'] for r in mi])) if mi else None,'mi_n':len(mi),
    'deal_rate':float(np.mean([r['deal'] for r in valid])) if valid else None,
    'buyer_calls':sum(r['usage']['buyer']['calls'] for r in rr),
    'buyer_tokens':sum(r['usage']['buyer']['tokens'] for r in rr),
    'seller_tokens':sum(r['usage']['seller']['tokens'] for r in rr)})
 return groups


def report(rows,status,selection=None):
 groups=summarize(rows)
 analysis={'status':status,'selection':selection,'groups':groups,'rows':rows}
 if selection and status['stage']=='complete':
  pairs=[];arm=selection['selected']
  for baseline in ARMS[:3]:
   a={r['item']:r for r in rows if r['phase']=='confirmation' and r['arm']==arm and not r['transport_errors']}
   b={r['item']:r for r in rows if r['phase']=='confirmation' and r['arm']==baseline and not r['transport_errors']}
   keys=sorted(set(a)&set(b));diff=np.array([a[k]['reward']-b[k]['reward'] for k in keys])
   rng=np.random.default_rng(202611029);boot=rng.choice(diff,(10000,len(diff)),replace=True).mean(axis=1)
   pairs.append({'candidate':arm,'baseline':baseline,'n_items':len(keys),'delta':float(diff.mean()),
                 'exploratory_bootstrap_ci95':np.quantile(boot,[.025,.975]).tolist()})
  analysis['confirmation_paired']=pairs
 atomic(OUT/'analysis.json',json.dumps(analysis,ensure_ascii=False,indent=2))
 text=['# SimpleEnv 无离线拟合策略筛选（持续更新）','',
  '目的：寻找不提前拟合卖方参数、只用当前局公开对话的实用策略。不是验证所有 belief 必须有增益。',
  '',f"状态：`{status['stage']}`；更新时间：{status['updated_utc']}。",'',
  '历史证据：OG-Narrator v2 在历史 30B、128 商品 × 4 局上 reward=0.485、成交率=0.79；BPG+reader=0.610。OG 不拟合卖方模型，ZS 的 0.559/0.451 参数却来自历史训练轨迹，不能计为无离线拟合。历史 ASTRA 价格移植的底价估计也曾偏高，不能据此认定所有在线对手预测都无效。',
  '', '本轮：独立原始 Qwen3-30B-A3B-Instruct-2507 买卖方，最多 6 轮，双方 temperature=0.7，OS N=5。所有策略都只收到脱敏后的公开历史；Thought 和 think 块在 buyer/seller 入口统一移除。OS 仍保留本地实现的每条历史 400 字符限制，是单局适配版，不是官方重复博弈完整复现。',
  '', '开发集：固定 dev64 前 8 项，6 方法 × 8=48 局。按开发均值从 3 个在线方案中选一个，再与 Direct、OS、OG 在接下来的 16 项比较，4 × 16=64 局。两个集合按商品不重叠；只有单 seed，属于小规模探索，不能冒充新的盲测基准。原始数据池此前已被项目使用过。首两项此前做过接口调试，均留在开发集。',
  '', '所有提示、候选路径和源码在启动前冻结；不根据确认集调参。选择只选方法，不更新模型权重或响应参数。源代码人工设计和开发选择仍是任务开发投入，不能说“完全无先验／无调参”。',
  '', '方法：Direct / OS 使用现有本地实现；OG 使用固定 0.5→1.0 线性报价和共享 BPG 话术生成器（是 OG-adapted，不与历史 OG 原 narrator 数值混称）。online_episode 是初版；online_consistent 只修正未来还价不能比当前买方报价更低的假设；online_schedules 直接预测 6 条明确报价路径的首次成交分布，由代码算预期节省。最后一种改变了预测表示和候选集，不能作为单独修复某个参数的消融。',
  '', '在线路径预测使用预算归一化节省，不估计隐藏成本分母；正式报告的 reward 仍由环境按真实成本计算。这是决策目标的近似，必须披露。未来还价不低于当前买方报价也是理性假设，不是环境硬约束。',
  '', '失败处理：传输失败不能作为算法零分，存在此类失败就暂停后续阶段；合法请求后的策略／预测失败在全样本均值中按零分并单列数量，避免只对成功解析的局取均值。每次 HTTP 调用在返回或出错时立即落盘，保留失败局成本；不使用响应缓存。',
  '', '| 阶段 | 方法 | 已完成 | Reward | 有成交空间的 Reward / n | 成交率 | 策略失败 | 买方 tokens | 卖方 tokens |',
  '|---|---|---:|---:|---:|---:|---:|---:|---:|']
 for g in groups:
  fmt=lambda x:'—' if x is None else f'{x:.3f}'
  text.append(f"| {g['phase']} | {g['arm']} | {g['completed']} | {fmt(g['reward'])} | {fmt(g['mi_reward'])} / {g['mi_n']} | {fmt(g['deal_rate'])} | {g['policy_failures']} | {g['buyer_tokens']} | {g['seller_tokens']} |")
 if selection:text+=['',f"开发集选定：`{selection['selected']}`；选择记录已在确认前写入 `selection.json`。"]
 if analysis.get('confirmation_paired'):
  text+=['','确认集配对差值（bootstrap 按商品，探索性区间，未做多重比较校正）：']
  for x in analysis['confirmation_paired']:text.append(f"- 相对 {x['baseline']}：{x['delta']:+.3f}，95% CI {x['exploratory_bootstrap_ci95']}，n={x['n_items']}。")
 text+=['','未完成组的均值不可排名；最终结论需同时看确认集收益、成交、失败率和推理成本。',
  '', '[全部结果与成本](/work5/qixint/negotiation_final/runs/simple_unfitted_search_20261102/analysis.json) · [冻结配置](/work5/qixint/negotiation_final/runs/simple_unfitted_search_20261102/manifest.json)',
  '', 'AgenticPay 在独立 14B 服务继续运行；本轮不改其冻结模型／策略。']
 atomic(REPORT,'\n'.join(text)+'\n')


def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=8);ap.add_argument('--stop-owned-server',action='store_true');args=ap.parse_args()
 OUT.mkdir(exist_ok=True);lock=(OUT/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 files=[Path(__file__),ROOT/'framework/bpg_online.py',ROOT/'framework/bpg_online_search.py',
   *sorted((ROOT/'framework/bpg').glob('*.py')),*sorted((ROOT/'Simple_Env/buyer').glob('*.py')),
   ROOT/'experiments/model_clients.py',ROOT/'experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py',
   ROOT/'Simple_Env/research_splits/dev64_from802.jsonl']
 hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
 source=[json.loads(l) for l in (ROOT/'Simple_Env/research_splits/dev64_from802.jsonl').read_text().splitlines()]
 keys={f.name for f in fields(RLVRScenario)}
 scenarios=[RLVRScenario(**{k:v for k,v in row.items() if k in keys}) for row in source[:24]]
 manifest={'source_sha256':hashes,'model':MODEL,'development_items':[s.item_id for s in scenarios[:8]],
  'confirmation_items':[s.item_id for s in scenarios[8:24]],'arms':ARMS,'selection_candidates':NEW,
  'development_seed':202611028,'confirmation_seed':202611029,'workers':args.workers,
  'selection_rule':'highest development mean reward among NEW; policy failures=0; tie in declared order; freeze before confirmation',
  'no_offline_artifacts':True,'max_turns':6,'max_tokens_per_call':4000,'seller_persona':'neutral','buyer_seller_temperature':.7,'os_n':5}
 mp=OUT/'manifest.json'
 if mp.exists() and json.loads(mp.read_text())!=manifest:raise RuntimeError('Frozen config changed; do not mix runs')
 if not mp.exists():
  atomic(mp,json.dumps(manifest,indent=2))
  for f in hashes:
   t=OUT/'snapshot'/f;t.parent.mkdir(parents=True,exist_ok=True);t.write_bytes((ROOT/f).read_bytes())
 rows=[json.loads(l) for l in (OUT/'results.jsonl').read_text().splitlines()] if (OUT/'results.jsonl').exists() else []
 selection=json.loads((OUT/'selection.json').read_text()) if (OUT/'selection.json').exists() else None
 def status(stage,**kw):
  data={'stage':stage,'updated_utc':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),**kw}
  atomic(OUT/'status.json',json.dumps(data,indent=2));report(rows,data,selection);print(json.dumps(data),flush=True)
 def check_sources():
  changed=[f for f,h in hashes.items() if hashlib.sha256((ROOT/f).read_bytes()).hexdigest()!=h]
  if changed:raise RuntimeError('Frozen source changed: '+str(changed))
 def phase(name,arms,pool,seed):
  check_sources();status('running',phase=name,expected=len(arms)*len(pool))
  done={(r['phase'],r['arm'],r['item']) for r in rows}
  jobs=[(arm,sc) for sc in pool for arm in arms if (name,arm,sc.item_id) not in done]
  with ThreadPoolExecutor(args.workers) as executor:
   futures=[executor.submit(evaluate,name,arm,sc,seed) for arm,sc in jobs]
   for future in as_completed(futures):
    row=future.result();rows.append(row)
    with (OUT/'results.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    status('running',phase=name,completed=sum(r['phase']==name for r in rows),expected=len(arms)*len(pool))
  check_sources()
  if any(r['transport_errors'] for r in rows):raise RuntimeError('Transport errors: exclude from inference; review before continuing')
 try:
  status('waiting_for_service')
  ready=False
  for _ in range(240):
   try:
    models=json.load(urllib.request.urlopen('http://127.0.0.1:8004/v1/models',timeout=2))
    if any(m['id']=='Qwen3-30B-A3B-Instruct-2507-base' for m in models['data']):ready=True;break
   except Exception:pass
   time.sleep(5)
  if not ready:raise RuntimeError('30B service unavailable')
  phase('development',ARMS,scenarios[:8],202611028)
  if selection is None:
   scores={a:float(np.mean([r['reward'] for r in rows if r['phase']=='development' and r['arm']==a])) for a in NEW}
   selection={'selected':max(NEW,key=lambda a:scores[a]),'development_scores':scores,'frozen_before_confirmation':True}
   atomic(OUT/'selection.json',json.dumps(selection,indent=2))
  phase('confirmation',ARMS[:3]+[selection['selected']],scenarios[8:24],202611029)
  check_sources();status('complete')
 except BaseException:
  status('needs_attention',error=traceback.format_exc());raise
 finally:
  if args.stop_owned_server and (OUT/'server.pid').exists():
   pid=int((OUT/'server.pid').read_text())
   try:
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
    if b'vllm.entrypoints.openai.api_server' in cmd and b'8004' in cmd:os.kill(pid,15)
   except FileNotFoundError:pass


if __name__=='__main__':main()

"""Update only the marked live section, plus all task results and an event journal.
Local-file synchronization; does not send chat notifications or launch experiments.
"""
import argparse,csv,fcntl,hashlib,io,json,os,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/wrapup_focus_20261102';CFG=ROOT/'configs/wrapup_focus_20261102'
REPORT=ROOT/'docs/shared/2026-11-02_BPG_Wrapup综合报告_持续更新_CN.md'
START='<!-- LIVE_RESULTS_START -->';END='<!-- LIVE_RESULTS_END -->'
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M:%S 北京时间')
def records(p):
 if not p.exists():return []
 result=[];lines=p.read_text().splitlines()
 for i,l in enumerate(lines):
  try:result.append(json.loads(l))
  except json.JSONDecodeError:
   if i!=len(lines)-1:raise
 return result

def atomic(p,content):
 tmp=p.with_name(p.name+'.sync.tmp');tmp.write_text(content);tmp.replace(p)
def collect():
 commands=json.loads((CFG/'commands.json').read_text());plan=json.loads((CFG/'plan.json').read_text())
 rows=[];groups={};events=[];calls=0;transport_errors=0
 for c in commands:
  key=(c['block'],c['arm']);g=groups.setdefault(key,{'block':key[0],'arm':key[1],'planned':0,'valid':0,'invalid':0,'scores':[],'success':[],'buyer_tokens':0,'seller_tokens':0,'worker_seconds':0})
  g['planned']+=c['expected'];out=Path(c['out']);latest={}
  for r in records(out/'tasks.jsonl'):latest[(r['family'],r['task'])]=r
  for r in latest.values():
   s=r.get('summary') or {};valid=r.get('returncode')==0 and bool(s) and not s.get('error') and isinstance(s.get('buyer_score'),(float,int))
   inf=r.get('inference') or {};row={'block':c['block'],'arm':c['arm'],'seed':c['seed'],'family':r['family'],'task':r['task'],'valid':valid,'returncode':r.get('returncode'),'buyer_score':s.get('buyer_score'),'success':s.get('success'),'rounds':s.get('total_rounds'),'elapsed':r.get('elapsed'),'buyer_tokens':inf.get('buyer',{}).get('tokens',0),'seller_tokens':inf.get('seller',{}).get('tokens',0),'error':r.get('error') or s.get('error'),'source':str(out/'tasks.jsonl')}
   rows.append(row);g['valid' if valid else 'invalid']+=1
   if valid:
    g['scores'].append(row['buyer_score']);g['success'].append(bool(row['success']));g['buyer_tokens']+=row['buyer_tokens'];g['seller_tokens']+=row['seller_tokens'];g['worker_seconds']+=row['elapsed'] or 0
  for p in (out/'traces').glob('*.usage.jsonl'):
   es=records(p);calls+=len(es);transport_errors+=sum(bool(e.get('error')) for e in es)
 status=json.loads((RUN/'status.json').read_text()) if (RUN/'status.json').exists() else {'stage':'not_started'}
 pid=status.get('pid');alive=False
 if pid:
  try:os.kill(pid,0);alive=True
  except ProcessLookupError:pass
  except PermissionError:alive=True
 simple=[]
 for f in sorted((ROOT/'runs/simple_online_20261102').glob('*/status.json')):
  s=json.loads(f.read_text());episodes=records(f.parent/'bpg_online_episode_episodes.jsonl');failed=records(f.parent/'failed_episodes.jsonl')
  simple.append({'run':f.parent.name,'status':s,'completed':len(episodes),'failed_records':len(failed),'rewards':[r['reward'] for r in episodes],
   'prediction_repairs':sum(len(t.get('bpg',{}).get('prediction_validation_errors',[])) for r in episodes for t in r.get('framework_trace',[])),
   'buyer_calls':sum(len(t.get('bpg',{}).get('calls',[])) for r in episodes for t in r.get('framework_trace',[])),
   'path':str(f.parent)})
 return {'status':status,'supervisor_alive':alive,'groups':list(groups.values()),'rows':rows,'calls_including_inflight':calls,'transport_errors_including_inflight':transport_errors,'blocks':plan['blocks'],'simple_online_development':simple}
def sync():
 data=collect();fingerprint=hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest();fp=RUN/'report_sync.fingerprint'
 if fp.exists() and fp.read_text()==fingerprint:return False
 stamp=now();status=data['status'];lines=[f'最近检测到结果变化：**{stamp}**。',f"调度状态：`{status.get('stage')}`；当前阶段 `{status.get('block','—')}`，方法 `{status.get('arm','—')}`。监督进程存活：{'是' if data['supervisor_alive'] else '否'}。",f"累计模型请求（含正在执行的任务）：{data['calls_including_inflight']}；记录到的传输错误：{data['transport_errors_including_inflight']}。"]
 if status.get('error'):lines+=['**需要处理：** '+status['error'].splitlines()[-1]]
 lines+=['','| 阶段 | 有效完成 / 计划 | 当前无效任务 |','|---|---:|---:|']
 for b in data['blocks']:
  gs=[g for g in data['groups'] if g['block']==b['id']];lines.append(f"| {b['id']} | {sum(g['valid'] for g in gs)} / {b['episodes']} | {sum(g['invalid'] for g in gs)} |")
 lines+=['','下面仅列已经产生任务记录的方法。未完成组的均值可能受任务完成顺序影响，不是可比的最终排名。','','| 阶段 | 方法 | 有效完成 / 计划 | 平均 BuyerScore | 成交比例 | 买方 tokens | 卖方 tokens |','|---|---|---:|---:|---:|---:|---:|']
 for g in data['groups']:
  if not(g['valid'] or g['invalid']):continue
  mean=f"{sum(g['scores'])/len(g['scores']):.3f}" if g['scores'] else '—';deal=f"{sum(g['success'])/len(g['success']):.1%}" if g['success'] else '—'
  lines.append(f"| {g['block']} | {g['arm']} | {g['valid']} / {g['planned']} | {mean} | {deal} | {g['buyer_tokens']} | {g['seller_tokens']} |")
 lines+=['','逐任务完整记录：[CSV](/work5/qixint/negotiation_final/runs/wrapup_focus_20261102/live_tasks.csv)、[JSON](/work5/qixint/negotiation_final/runs/wrapup_focus_20261102/live_results.json)；变化日志：[JSONL](/work5/qixint/negotiation_final/runs/wrapup_focus_20261102/report_events.jsonl)。','', '正式显著性分析需等待完整的配对任务集合；此区不会把 smoke 分数或未完成均值升级为结论。']
 if data['simple_online_development']:
  lines+=['','SimpleEnv 单局预测开发验证（不是正式收益比较；因服务停止而中断的批次不等于算法失败）：','','| 批次 | 状态 | 完整对话 | 失败记录 | 完整对话中预测重试 | 买方调用 |','|---|---|---:|---:|---:|---:|']
  for s in data['simple_online_development']:
   lines.append(f"| [{s['run']}]({s['path']}/status.json) | {s['status']['stage']} | {s['completed']} | {s['failed_records']} | {s['prediction_repairs']} | {s['buyer_calls']} |")
 report=REPORT.read_text();assert report.count(START)==report.count(END)==1
 before,tail=report.split(START);_,after=tail.split(END)
 atomic(REPORT,before+START+'\n\n'+'\n\n'.join(lines[:3])+'\n'+'\n'.join(lines[3:])+'\n'+END+after)
 atomic(RUN/'live_results.json',json.dumps({'updated':stamp,**data},ensure_ascii=False,indent=2)+'\n')
 csvbuf=io.StringIO();fields=['block','arm','seed','family','task','valid','returncode','buyer_score','success','rounds','elapsed','buyer_tokens','seller_tokens','error','source'];writer=csv.DictWriter(csvbuf,fieldnames=fields);writer.writeheader();writer.writerows(data['rows']);atomic(RUN/'live_tasks.csv',csvbuf.getvalue())
 with (RUN/'report_events.jsonl').open('a') as f:f.write(json.dumps({'time':stamp,'status':status,'valid_tasks':sum(g['valid'] for g in data['groups']),'invalid_tasks':sum(g['invalid'] for g in data['groups']),'calls':data['calls_including_inflight']},ensure_ascii=False)+'\n')
 fp.write_text(fingerprint);return True

def main():
 p=argparse.ArgumentParser();p.add_argument('--watch',action='store_true');p.add_argument('--interval',type=int,default=30);p.add_argument('--days',type=float,default=7);a=p.parse_args()
 RUN.mkdir(parents=True,exist_ok=True);lock=(RUN/'report_sync.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 deadline=time.monotonic()+a.days*86400
 while True:
  changed=sync();atomic(RUN/'report_sync_status.json',json.dumps({'pid':os.getpid(),'heartbeat':now(),'changed':changed,'interval':a.interval,'watch':a.watch},ensure_ascii=False,indent=2))
  if not a.watch or time.monotonic()>=deadline:break
  time.sleep(a.interval)
if __name__=='__main__':main()

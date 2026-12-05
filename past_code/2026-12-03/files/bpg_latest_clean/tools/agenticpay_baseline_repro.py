#!/usr/bin/env python
"""Separate runner: native/BPG/OS-adapted/control policies on unchanged paper tasks.
Keeps historical reproduction driver untouched. No GPU server is started implicitly.
"""
import argparse,glob,hashlib,json,os,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import agenticpay_paper_repro as base
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from framework.bpg.agenticpay_baselines import MODES

def child():
 s=base.CHILD
 anchor='def _buyer_respond(self, conversation_history, current_state):'
 assert s.count(anchor)==1
 s=s.replace(anchor,'''if buyer_impl not in ("native", "bpg"):
    from framework.bpg.agenticpay_baselines import make_baseline_respond
    _orig_buyer = make_baseline_respond(buyer_impl, os.path.basename(task_path), os.path.basename(os.path.dirname(task_path)), trace_path + ".baseline.jsonl", int(os.environ["AP_BASELINE_N"]))
'''+anchor)
 # Preserve seed=0 historical seller behavior at default; allow independent replications.
 s=s.replace('"max_tokens": max_tokens, "seed": 0}', '"max_tokens": max_tokens, "seed": int(os.environ["AP_BASELINE_SEED"]) + (0 if is_seller else _buyer_calls[0])}')
 s=s.replace('_session = requests.Session()', '_session = requests.Session()\n_buyer_calls = [0]')
 s=s.replace('r = _session.post(seller_endpoint', 'if not is_seller: _buyer_calls[0] += 1\n    r = _session.post(seller_endpoint')
 # Intercept both upstream calls and BPG's independent requests.Session path.
 audit = r'''
_original_post = requests.Session.post
_audit_counts = {"buyer": 0, "seller": 0}
def _audit_post(session, url, *args, **kwargs):
    if url not in (endpoint, seller_endpoint):
        return _original_post(session, url, *args, **kwargs)
    import time as _time
    role = "seller" if getattr(_role, "seller", False) else "buyer"
    data = dict(kwargs.get("json") or {})
    data["seed"] = int(os.environ["AP_BASELINE_SEED"]) + _audit_counts[role]
    _audit_counts[role] += 1
    kwargs["json"] = data
    started = _time.monotonic(); event = {"role": role, "seed": data["seed"], "model": data.get("model"), "error": None}
    try:
        result = _original_post(session, url, *args, **kwargs)
        result.raise_for_status()
        event["usage"] = result.json().get("usage", {})
        return result
    except Exception as exc:
        event["error"] = type(exc).__name__ + ": " + str(exc)
        raise
    finally:
        event["elapsed"] = _time.monotonic() - started
        with open(trace_path + ".usage.jsonl", "a") as sink:
            sink.write(json.dumps(event) + "\n")
requests.Session.post = _audit_post
'''
 s=s.replace('_session = requests.Session()', audit+'\n_session = requests.Session()')
 return s

def main():
 p=argparse.ArgumentParser();p.add_argument('--buyer-impl',choices=['native','bpg',*MODES],required=True)
 p.add_argument('--paper-root',default=base.PAPER_ROOT);p.add_argument('--endpoint',default='http://127.0.0.1:8006/v1/chat/completions');p.add_argument('--served-model',required=True)
 p.add_argument('--seller-endpoint');p.add_argument('--seller-served-model');p.add_argument('--thinking',choices=['off','on','default'],default='off')
 p.add_argument('--tasks',default='only_multi_seller/');p.add_argument('--out',required=True);p.add_argument('--workers',type=int,default=4);p.add_argument('--limit',type=int,default=0);p.add_argument('--task-timeout',type=int,default=7200)
 p.add_argument('--seed',type=int,default=0);p.add_argument('--n',type=int,default=5);p.add_argument('--dry-run',action='store_true')
 a=p.parse_args();a.label=a.buyer_impl
 tasks=sorted(glob.glob(f'{a.paper_root}/agenticpay/examples/*/Task*.py'));keys=a.tasks.split(',')
 tasks=[t for t in tasks if any(k in t for k in keys)]
 if a.limit:tasks=tasks[:a.limit]
 if not tasks:raise ValueError('No matching tasks')
 if a.dry_run:print(json.dumps({'arm':a.buyer_impl,'tasks':tasks},indent=2));return
 out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True);a.out=str(out)
 config=vars(a).copy();config['tasks_selected']=tasks
 config['baseline_cap']=os.environ.get('AP_BASELINE_CAP','0.615')
 config['bpg_environment']={k:v for k,v in os.environ.items() if k.startswith('BPG_AP_')}
 sources=[Path(__file__),ROOT/'tools/agenticpay_paper_repro.py',*sorted((ROOT/'framework/bpg').glob('*.py')),*sorted((Path(a.paper_root)/'agenticpay').rglob('*.py'))]
 if a.buyer_impl=='bpg':
  artifact=Path(os.environ.get('BPG_AP_ARTIFACTS','checkpoints/bpg/agenticpay_paper_v1'))
  if not artifact.is_absolute():artifact=ROOT/artifact
  sources.extend(sorted(artifact.glob('*.json')))
 config['sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
 cp=out/'config.json'
 if cp.exists() and json.loads(cp.read_text())!=config:raise ValueError('Configuration changed: choose a new output directory')
 cp.write_text(json.dumps(config,indent=2))
 os.environ['AP_BASELINE_N']=str(a.n);os.environ['AP_BASELINE_SEED']=str(a.seed)
 base.CHILD=child();done=set();dest=out/'tasks.jsonl'
 if dest.exists():
  for line in dest.read_text().splitlines():
   r=json.loads(line)
   if r['returncode']==0 and r['summary']:done.add((r['family'],r['task']))
 todo=[t for t in tasks if (Path(t).parent.name,Path(t).stem) not in done]
 def run(t):
  # Per-task baseline traces must not accumulate aborted attempts on resume.
  tr=out/'traces'/f'{Path(t).parent.name}__{Path(t).stem}.jsonl.baseline.jsonl'
  if tr.exists():tr.replace(tr.with_suffix(tr.suffix+'.previous'))
  usage=out/'traces'/f'{Path(t).parent.name}__{Path(t).stem}.jsonl.usage.jsonl'
  if usage.exists():usage.replace(usage.with_suffix(usage.suffix+'.previous'))
  try:
   row=base.run_task(t,a)
   events=[json.loads(l) for l in usage.read_text().splitlines()] if usage.exists() else []
   row['inference']={role:{'calls':len(ev := [e for e in events if e['role']==role]),'tokens':sum(e.get('usage',{}).get('total_tokens',0) for e in ev),'latency_sum':sum(e['elapsed'] for e in ev),'errors':sum(e['error'] is not None for e in ev)} for role in ['buyer','seller']}
   if any(e['error'] for e in events):row['returncode']=-2;row['error']='Transport error recorded, including any swallowed generator failure; exclude and replay task'
   return row
  except Exception as e:return {'family':Path(t).parent.name,'task':Path(t).stem,'returncode':-1,'summary':{},'error':str(e)}
 failures=[]
 with ThreadPoolExecutor(max_workers=a.workers) as pool,dest.open('a') as f:
  for r in pool.map(run,todo):
   r['label']=a.label;f.write(json.dumps(r)+'\n');f.flush();print(r['family'],r['task'],r['returncode'],flush=True)
   if r['returncode']!=0 or not r['summary']:failures.append(r['task'])
 if failures:raise RuntimeError(f'Incomplete tasks: {failures}')
if __name__=='__main__':main()

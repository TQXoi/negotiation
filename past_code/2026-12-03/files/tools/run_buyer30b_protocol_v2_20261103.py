"""Durable reduced-matrix runner: source freeze -> smoke gate -> 14-task primary + cap.
Other blocks require explicit --blocks and already available services. No training.
"""
import argparse,fcntl,hashlib,json,os,subprocess,time,traceback
from pathlib import Path
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1];CFG=ROOT/'configs/buyer30b_protocol_v2_20261103';RUN=ROOT/'runs/buyer30b_protocol_v2_20261103'
def main():
 p=argparse.ArgumentParser();p.add_argument('--blocks',default='smoke,primary,cap');p.add_argument('--stop-owned-14b',action='store_true');a=p.parse_args()
 RUN.mkdir(parents=True,exist_ok=True);lock=(RUN/'supervisor.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 plan=json.loads((CFG/'plan.json').read_text());commands=json.loads((CFG/'commands.json').read_text());blocks=a.blocks.split(',')
 def status(stage,**kw):
  payload={'stage':stage,'updated_utc':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),'blocks':blocks,**kw}
  tmp=RUN/'status.tmp';tmp.write_text(json.dumps(payload,indent=2));tmp.replace(RUN/'status.json');print(json.dumps(payload),flush=True)
 def check_sources():
  for f,h in plan['sources'].items():
   if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:raise RuntimeError('Frozen source changed: '+f)
 def audit(c,smoke=False):
  dest=Path(c['out']);rows={}
  for l in (dest/'tasks.jsonl').read_text().splitlines():
   r=json.loads(l);rows[(r['family'],r['task'])]=r
  if len(rows)!=c['expected']:raise RuntimeError('Missing tasks '+str(dest))
  for r in rows.values():
   if r['returncode'] or not r['summary'] or r['summary'].get('error'):raise RuntimeError('Invalid task '+r['task'])
   if 'buyer_score' not in r['summary']:raise RuntimeError('Missing official score '+r['task'])
   inf=r['inference']
   if any(x['errors'] for x in inf.values()) or not inf['seller']['tokens']:raise RuntimeError('Invalid usage '+r['task'])
   if c['arm']!='fixed_cap' and not inf['buyer']['tokens']:raise RuntimeError('Missing buyer usage '+r['task'])
  failures=0;candidate_fallbacks=0;total=0
  for f in (dest/'traces').glob('*.baseline.jsonl'):
   for l in f.read_text().splitlines():
    r=json.loads(l);total+=len(r['scores']);failures+=sum(v<=-1e11 for v in r['scores']);candidate_fallbacks+=sum(d.get('repair')=='parse_fallback' for d in r['candidates'])
  if smoke and (failures or candidate_fallbacks):raise RuntimeError(f'Smoke parser gate: evaluator={failures}, candidate={candidate_fallbacks} in {dest}')
  return {'tasks':len(rows),'evaluator_failures':failures,'candidate_fallbacks':candidate_fallbacks,'scores':total}
 try:
  check_sources()
  if 'smoke' not in blocks:
   gate=json.loads((RUN/'smoke_gate.json').read_text());assert gate['passed']
  for b in blocks:
   selected=[c for c in commands if c['block']==b]
   if not selected:raise ValueError('Unknown block '+b)
   audits=[]
   for c in selected:
    check_sources();out=Path(c['out']);out.mkdir(parents=True,exist_ok=True)
    status('running',block=b,arm=c['arm'],seed=c['seed'],output=str(out))
    env={k:v for k,v in os.environ.items() if not k.startswith('BPG_AP_')};env.update(c['env']);env['OPENAI_API_KEY']='dummy'
    with (out/'driver.log').open('a') as f:subprocess.run(c['argv'],env=env,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    audits.append(audit(c,True))  # Strict protocol audit also applies to formal OS runs.
   (RUN/(b+'_audit.json')).write_text(json.dumps(audits,indent=2))
   if b=='smoke':(RUN/'smoke_gate.json').write_text(json.dumps({'passed':True,'source_sha256':plan['sources'],'audits':audits},indent=2))
  check_sources();status('selected_blocks_complete',next_required='Analyze versioned OS schema-v2 comparison; retain all protocol failures.')
 except BaseException:
  status('needs_attention',error=traceback.format_exc());raise
 finally:
  if a.stop_owned_14b:
   pid=int((RUN/'server/14b.pid').read_text())
   try:
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
    if b'vllm.entrypoints.openai.api_server' in cmd and b'8006' in cmd:os.kill(pid,15)
   except FileNotFoundError:pass
if __name__=='__main__':main()

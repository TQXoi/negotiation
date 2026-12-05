"""Durable local-only execution; records status, validates completeness, writes report, releases owned servers."""
import argparse,os,json,subprocess,time,hashlib,signal,sys,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'runs/os_confirmatory_20261029';PY=sys.executable
VLLM='/work5/qixint/venvs/vllm-cu124/bin/python'
def state(stage,**kw):
 data={'stage':stage,'updated_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw}
 tmp=OUT/'status.tmp';tmp.write_text(json.dumps(data,indent=2));tmp.replace(OUT/'status.json')
 print(json.dumps(data),flush=True)
def ready(port):
 try:
  with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=3) as f:return f.status==200
 except Exception:return False
def invoke(args,log):
 # On supervisor restart, wait for a surviving identical child before resume validation.
 import psutil
 for proc in psutil.process_iter(['pid','cmdline']):
  if proc.info['cmdline']==[PY,*args] and proc.pid!=os.getpid():
   while proc.is_running() and proc.status()!=psutil.STATUS_ZOMBIE:time.sleep(10)
 with (OUT/log).open('a') as stream:
  p=subprocess.Popen([PY,*args],cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
  while p.poll() is None:time.sleep(10)
 if p.returncode:raise RuntimeError(f'{args[0]} exit {p.returncode}; see {log}')
def stop_owned(pid):
 import psutil
 try:p=psutil.Process(pid)
 except psutil.NoSuchProcess:return
 cmd=p.cmdline()
 if 'vllm.entrypoints.openai.api_server' not in cmd or not any(x in cmd for x in ['8017','8018']):raise RuntimeError(f'Refuse to stop unexpected PID {pid}')
 children=p.children(recursive=True)
 p.terminate()
 try:p.wait(90)
 except psutil.TimeoutExpired:p.kill()
 for child in children:
  try:
   if child.is_running():child.terminate()
  except psutil.NoSuchProcess:pass

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--owned-server-pid',type=int,required=True);a=ap.parse_args();extra=None
 OUT.mkdir(exist_ok=True)
 sources=[ROOT/'tools/os_confirmatory_20261029.py',ROOT/'tools/arena_repeated_compare.py',ROOT/'tools/os_confirmatory_analyze_20261029.py',ROOT/'NegotiationArena/arena_integration/paper_aligned_opponent_simulation.py',ROOT/'NegotiationArena/arena_integration/bpg_arena.py',ROOT/'NegotiationArena/arena_integration/repeated_agents.py',OUT/'design.json']
 sources += list((ROOT/'framework/bpg').glob('*.py'))
 sources += [ROOT/'Simple_Env/buyer/bpg_buyer.py',ROOT/'Simple_Env/buyer/factory.py',ROOT/'NegotiationArena/arena_integration/run_opponent_simulation_setting.py',OUT/'qwen4_no_thinking.jinja']
 manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
 (OUT/'source_manifest.json').write_text(json.dumps(manifest,indent=2))
 for source in sources:
  snap=OUT/'source_snapshot'/source.relative_to(ROOT);snap.parent.mkdir(parents=True,exist_ok=True);snap.write_bytes(source.read_bytes())
 def check():
  for p in sources:
   if hashlib.sha256(p.read_bytes()).hexdigest()!=manifest[str(p.relative_to(ROOT))]:raise RuntimeError(f'Source changed during experiment: {p}')
 try:
  state('waiting_for_30b',pid=os.getpid())
  for _ in range(180):
   if ready(8017):break
   time.sleep(10)
  else:raise RuntimeError('30B server not ready')
  # Check the separate smoke run, without inspecting or selecting on rewards.
  smoke=OUT/'smoke_q30'
  for _ in range(360):
   files=list(smoke.glob('*.jsonl'));files=[f for f in files if f.name!='bpg_cache.jsonl' and '.partial.' not in f.name]
   if len(files)==6:break
   time.sleep(10)
  else:raise RuntimeError('30B smoke did not complete six chains')
  for f in files:
   rows=[json.loads(l) for l in f.read_text().splitlines()]
   if len(rows)!=2 or any(z.get('error') for z in rows):raise RuntimeError('Smoke contains infrastructure failure')
  for phase,profile in [('replication','q30_brainstorm'),('seller_shift','q30_brainstorm'),('seller_shift','q30_fairness'),('seller_shift','q30_cunning')]:
   check();name=f'{phase}_{profile}';state(name,pid=os.getpid())
   invoke(['tools/os_confirmatory_20261029.py','--phase',phase,'--profile',profile,'--out',f'runs/os_confirmatory_20261029/{name}'],f'{name}.log')
   invoke(['tools/os_confirmatory_analyze_20261029.py'],'analysis.log')
  # Second model shares only our GPU 0, with its capacity reserved when the first server was launched.
  check();state('starting_4b',pid=os.getpid())
  log=(OUT/'vllm4.log').open('a')
  extra=subprocess.Popen([VLLM,'-m','vllm.entrypoints.openai.api_server','--model','/work5/qixint/models/Qwen3-4B','--served-model-name','Qwen3-4B-no-thinking','--host','127.0.0.1','--port','8018','--tensor-parallel-size','1','--max-model-len','16384','--gpu-memory-utilization','0.96','--max-num-seqs','24','--enforce-eager','--chat-template',str(OUT/'qwen4_no_thinking.jinja')],env={**os.environ,'CUDA_VISIBLE_DEVICES':'0'},stdout=log,stderr=subprocess.STDOUT)
  for _ in range(240):
   if ready(8018):break
   if extra.poll() is not None:raise RuntimeError('4B server failed; inspect vllm4.log')
   time.sleep(10)
  else:raise RuntimeError('4B server startup timeout')
  args=['tools/os_confirmatory_20261029.py','--phase','seller_shift','--profile','q4_brainstorm','--seller-url','http://127.0.0.1:8018/v1','--seller-model','Qwen3-4B-no-thinking']
  state('smoke_4b',pid=os.getpid());invoke(args+['--smoke','--seed','202610280','--workers','6','--out','runs/os_confirmatory_20261029/smoke_q4'],'smoke_q4.log')
  state('seller_shift_q4_brainstorm',pid=os.getpid());invoke(args+['--out','runs/os_confirmatory_20261029/seller_shift_q4_brainstorm'],'seller_shift_q4_brainstorm.log')
  invoke(['tools/os_confirmatory_analyze_20261029.py'],'analysis.log')
  result=json.loads((OUT/'analysis.json').read_text())
  if not result['complete']:raise RuntimeError('Completeness validation failed')
  state('complete',completed_episodes=result['completed_episodes'],report='docs/shared/2026-10-29_OS复现与跨卖家对比_实验报告_CN.md')
 except BaseException as e:
  state('failed',error=f'{type(e).__name__}: {e}')
  try:invoke(['tools/os_confirmatory_analyze_20261029.py'],'analysis.log')
  except Exception:pass
  raise
 finally:
  if extra is not None and extra.poll() is None:stop_owned(extra.pid)
  stop_owned(a.owned_server_pid)
if __name__=='__main__':main()

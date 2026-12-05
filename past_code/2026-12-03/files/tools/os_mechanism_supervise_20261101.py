"""Durable smoke gate -> frozen formal run -> audit report. No automatic sample expansion."""
import fcntl,json,os,shutil,subprocess,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'runs/os_mechanism_20261101'
PY='/work5/qixint/miniconda3/envs/research/bin/python'
os.chdir(ROOT);os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
lock=(OUT/'supervisor.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def state(stage,**kw):
 p=OUT/'supervisor_status.tmp';p.write_text(json.dumps({'stage':stage,'updated_utc':datetime.now(timezone.utc).isoformat(),'supervisor_pid':os.getpid(),**kw},indent=2));p.replace(OUT/'supervisor_status.json');print(stage,kw,flush=True)
def run(args,log):
 with (OUT/log).open('a') as f:subprocess.run([PY,*args],stdout=f,stderr=subprocess.STDOUT,check=True)
try:
 state('waiting_for_smoke',smoke_pid=int(sys.argv[1]))
 while Path(f'/proc/{int(sys.argv[1])}').exists():time.sleep(15)
 smoke=json.loads((OUT/'smoke/status.json').read_text())
 if not smoke['complete']:raise RuntimeError('smoke failed; inspect smoke.log')
 run(['tools/os_mechanism_analyze_20261101.py','--root',str(OUT/'smoke')],'smoke_analysis.log')
 a=json.loads((OUT/'smoke/analysis.json').read_text())
 if not a['complete'] or a['invalid'] or a['source_mismatches']:raise RuntimeError('smoke audit failed')
 # A broken parser must not silently turn this into a walk-only evaluator study.
 if a['os_parse_errors']:raise RuntimeError('OS smoke trajectory parser failures: inspect before formal run')
 state('formal_running',planned_contexts=60)
 run(['tools/os_mechanism_20261101.py','--out','runs/os_mechanism_20261101/formal','--workers','8'],'formal.log')
 state('formal_analyzing')
 run(['tools/os_mechanism_analyze_20261101.py'],'formal_analysis.log')
 a=json.loads((OUT/'formal/analysis.json').read_text())
 if not a['complete']:raise RuntimeError('formal audit incomplete')
 report=ROOT/'docs/shared/2026-11-01_OS与BPG评估器和候选机制_实验结果_CN.md'
 shutil.copyfile(OUT/'formal/report_CN.md',report)
 state('complete',completed_contexts=a['completed_contexts'],report=str(report),actual_offer_branches=a['actual_offer_branches'])
except Exception:
 state('needs_attention',error=traceback.format_exc())
 raise
finally:
 # Stop only this experiment's own model service, including after a failed smoke.
 pid=int((OUT/'server.pid').read_text())
 try:
  cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
  if b'vllm.entrypoints.openai.api_server' in cmd and b'8019' in cmd:os.kill(pid,15)
 except FileNotFoundError:pass

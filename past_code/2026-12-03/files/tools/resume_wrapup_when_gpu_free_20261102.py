"""Wait for an entirely idle GPU, restart the context-corrected service, resume frozen smoke.
Does not stop other jobs. Exits after handing off to the existing supervisor.
"""
import fcntl,json,os,subprocess,time,urllib.request
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];RUN=ROOT/'runs/wrapup_focus_20261102';PYTHON='/work5/qixint/miniconda3/envs/research/bin/python'
def state(stage,**kw):
 payload={'stage':stage,'updated_utc':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),'blocks':['smoke','primary','cap'],**kw}
 tmp=RUN/'resume_status.tmp';tmp.write_text(json.dumps(payload,indent=2));tmp.replace(RUN/'status.json')
def free():
 raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 rows=[list(map(str.strip,l.split(','))) for l in raw.splitlines()]
 return {r[1]:r for r in rows if int(r[2])>=40000 and int(r[3])<1000 and int(r[4])<5}
def main():
 lock=(RUN/'resume.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 state('waiting_for_free_gpu',reason='Resume frozen smoke/primary/cap using 40K context; require two idle checks. Prior protocol failures remain archived; no formal results yet.')
 prev={};deadline=time.monotonic()+7*86400
 while time.monotonic()<deadline:
  available=free();stable=set(prev)&set(available)
  if stable:
   uuid=sorted(stable,key=lambda k:(-int(available[k][2]),int(available[k][0])))[0];row=available[uuid]
   state('starting_model_service',gpu_index=row[0],gpu_uuid=uuid,max_model_len=40960)
   env=os.environ.copy();env.update(WRAPUP_GPU=row[0],CUDA_DEVICE_ORDER='PCI_BUS_ID')
   with (RUN/'server/14b.log').open('a') as f:srv=subprocess.Popen(['bash',str(RUN/'server/start14b.sh')],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   (RUN/'server/14b.pid').write_text(str(srv.pid))
   ready=False
   for _ in range(120):
    if srv.poll() is not None:break
    try:
     if urllib.request.urlopen('http://127.0.0.1:8006/health',timeout=3).status==200:ready=True;break
    except Exception:pass
    time.sleep(5)
   if not ready:
    if srv.poll() is None:srv.terminate()
    state('needs_attention',error='Context-corrected model service failed to start; inspect server/14b.log');return
   with (RUN/'supervisor.log').open('a') as f:p=subprocess.Popen([PYTHON,'tools/run_wrapup_focus_20261102.py','--stop-owned-14b'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
   (RUN/'supervisor.pid').write_text(str(p.pid));print('Resumed supervisor',p.pid,flush=True);return
  prev=available;time.sleep(30)
 state('needs_attention',error='No entirely idle GPU became available within 7 days; no other jobs touched.')
if __name__=='__main__':main()

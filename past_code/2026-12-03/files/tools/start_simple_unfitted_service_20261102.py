"""Own a separate 30B service on two entirely idle GPUs; leave AgenticPay alone."""
import fcntl,json,os,subprocess,time,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/simple_unfitted_search_20261102'


def main():
 OUT.mkdir(parents=True,exist_ok=True)
 lock=(OUT/'service.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 def state(stage,**kw):
  p=OUT/'service_status.tmp';p.write_text(json.dumps({'stage':stage,'pid':os.getpid(),**kw},indent=2));p.replace(OUT/'service_status.json')
 def idle():
  rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True)
  return {int(p[0]) for line in rows.splitlines() if (p:=[x.strip() for x in line.split(',')]) and int(p[1])>=40000 and int(p[2])<1000 and int(p[3])<5}
 try:
  urllib.request.urlopen('http://127.0.0.1:8004/health',timeout=2)
 except Exception:pass
 else:raise RuntimeError('Port 8004 already occupied; do not reuse another service silently')
 state('waiting_for_two_idle_gpus');previous=set();deadline=time.monotonic()+3600
 while time.monotonic()<deadline:
  current=idle();stable=sorted(current&previous)
  if len(stable)>=2:break
  previous=current;time.sleep(30)
 else:state('needs_attention',error='No two idle GPUs within one hour');return
 selected=stable[:2];env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=','.join(map(str,selected)),CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1')
 cmd=['/work5/qixint/venvs/vllm-cu124/bin/python','-m','vllm.entrypoints.openai.api_server',
  '--model','/work5/qixint/models/Qwen3-30B-A3B-Instruct-2507','--served-model-name','Qwen3-30B-A3B-Instruct-2507-base',
  '--host','127.0.0.1','--port','8004','--tensor-parallel-size','2','--dtype','bfloat16',
  '--max-model-len','16384','--gpu-memory-utilization','0.90','--max-num-seqs','16','--enforce-eager','--disable-log-requests']
 with (OUT/'server.log').open('a') as log:p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 (OUT/'server.pid').write_text(str(p.pid));state('starting',server_pid=p.pid,gpus=selected,argv=cmd)
 for _ in range(120):
  if p.poll() is not None:state('needs_attention',error='Model process exited; see server.log');return
  try:
   if urllib.request.urlopen('http://127.0.0.1:8004/health',timeout=2).status==200:
    state('ready',server_pid=p.pid,gpus=selected,argv=cmd);return
  except Exception:pass
  time.sleep(5)
 p.terminate();state('needs_attention',error='Model startup timeout')


if __name__=='__main__':main()

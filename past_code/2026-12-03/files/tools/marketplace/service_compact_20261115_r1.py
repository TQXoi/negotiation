"""Versioned service: same settings, bound JSON formatting whitespace globally."""
import json
import os
import socket
import subprocess
import time
import urllib.request

def service(engine,model,port):
    if any(m['port']==port and p.poll() is None for p,m in engine.SERVICES):return
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    idle={int(i) for i,m,total,u in (l.split(',') for l in raw.splitlines()) if int(i)!=4 and int(m)<1000 and int(total)>=40000 and int(u)<5}
    available=[i for i in [1,2,3,0,5,6,7] if i in idle]
    if not available:raise RuntimeError('No idle GPU: resume when available; do not stop unrelated services')
    gpu=available[0]
    with socket.socket() as s:s.bind(('127.0.0.1',port))
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1')
    argv=['/work5/qixint/venvs/vllm-cu124/bin/python',str(engine.ROOT/'tools/marketplace/serve_compact_20261115_r1.py'),
      '--model','/work5/qixint/models/'+model,'--served-model-name',model,'--host','127.0.0.1','--port',str(port),
      '--tensor-parallel-size','1','--dtype','bfloat16','--max-model-len','40960','--gpu-memory-utilization','.90',
      '--max-num-seqs','8','--enforce-eager','--disable-log-requests',
      '--guided-decoding-backend','guidance']
    with (engine.OUT/f'server_{port}.log').open('a') as log:p=subprocess.Popen(argv,cwd=engine.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    meta=dict(pid=p.pid,model=model,port=port,gpu=gpu,argv=argv);engine.SERVICES.append((p,meta));engine.save(engine.OUT/'services.json',[m for _,m in engine.SERVICES])
    for _ in range(240):
        if p.poll() is not None:raise RuntimeError('Owned model startup failed')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=3) as f:
                assert any(d['id']==model for d in json.load(f)['data'])
            return
        except Exception:engine.publish('starting_model',service=meta);time.sleep(5)
    raise TimeoutError('Model startup timeout')

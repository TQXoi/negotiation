"""Resume unchanged experiments after vLLM V1 shared-GPU profiling failure.

vLLM 0.8.5 counts the already-owned Qwen allocation as non-torch memory in the
second worker. Its second fraction must therefore be the TOTAL device budget,
not Llama's incremental share. No vLLM or frozen research source is modified.
"""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.request
import run_ap_action_repair_20261120 as run

GPU=None


def check_owned_gpu(gpu,services):
    uuid=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    owned={proc.pid for proc,_ in services if proc.poll() is None}
    for line in raw.splitlines():
        device,pid=[x.strip() for x in line.split(',')]
        if device!=uuid:continue
        try:pgid=os.getpgid(int(pid))
        except ProcessLookupError:continue
        if pgid not in owned:raise RuntimeError(f'GPU {gpu} has a process outside this campaign; do not profile over another user/job')


def service(model,port):
    global GPU
    engine=run.engine;out=run.OUT
    if any(m['port']==port and proc.poll() is None for proc,m in engine.SERVICES):return
    if GPU is None:
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        ids=[int(i) for i,m,total,u in (line.split(',') for line in raw.splitlines()) if int(i)!=4 and int(m)<1000 and int(total)>=80000 and int(u)<5]
        if not ids:raise RuntimeError('No idle 80GB device; resume later without stopping others')
        GPU=ids[0]
    check_owned_gpu(GPU,engine.SERVICES)
    with socket.socket() as sock:sock.bind(('127.0.0.1',port))
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(GPU),CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',TMPDIR=str(run.ROOT.parent/'tmp_bpg20'))
    fraction='.49' if model=='Qwen3-14B' else '.82'
    argv=['/work5/qixint/venvs/vllm-cu124/bin/python','-m','vllm.entrypoints.openai.api_server',
      '--model',str(run.ROOT.parent/'models'/model),'--served-model-name',model,'--host','127.0.0.1','--port',str(port),
      '--tensor-parallel-size','1','--dtype','bfloat16','--max-model-len','40960','--gpu-memory-utilization',fraction,
      '--max-num-seqs','4','--enforce-eager','--disable-log-requests']
    with (out/f'server_{port}.log').open('a') as log:proc=subprocess.Popen(argv,cwd=run.ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    meta=dict(pid=proc.pid,model=model,port=port,gpu=GPU,vllm_fraction=fraction,
        fraction_semantics='first service standalone .49; second V1 profiler includes first service and targets aggregate .82',
        runtime_amendment='runtime_service_amendment_r1.json',argv=argv)
    engine.SERVICES.append((proc,meta));engine.save(out/'services.json',[m for _,m in engine.SERVICES])
    for _ in range(240):
        if proc.poll() is not None:raise RuntimeError('Owned service failed; inspect preserved logs')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=3) as f:
                assert any(x['id']==model for x in json.load(f)['data'])
            return
        except Exception:run.publish('starting_model',service=meta,runtime_amendment='runtime_service_amendment_r1.json');time.sleep(5)
    raise TimeoutError('Owned model startup timeout')


def main():
    out=run.OUT
    version=Path('/work5/qixint/venvs/vllm-cu124/lib/python3.11/site-packages/vllm/v1/worker/gpu_worker.py')
    sources={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),version]}
    amendment=dict(id='runtime_service_amendment_r1',sources=sources,
        cause='Second V1 profiler adds total_allocated_bytes - torch_allocated_bytes to peak; existing Qwen service counts against Llama fraction.',
        change='Qwen .49 unchanged; Llama .30 failed before any episode, replaced by aggregate .82 target. Same weights/BF16/context/seqs/seed/cache/tasks/policies.',
        preserved='14 completed Qwen smoke episodes reused without rerun; no Llama episode began before the runtime failure.',
        policy_selection_unchanged=True,other_gpu_processes_forbidden=True)
    run.engine.immutable(out/'runtime_service_amendment_r1.json',amendment)
    run.prev.freeze('action_repair_20261120_runtime_r1',sources,amendment)
    old=json.loads((out/'status.json').read_text())
    if old.get('stage')=='needs_attention' and not (out/'runtime_failure_00.json').exists():
        run.engine.immutable(out/'runtime_failure_00.json',old)
    run.service=service
    run.main()

if __name__=='__main__':main()

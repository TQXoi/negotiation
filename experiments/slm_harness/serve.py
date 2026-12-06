"""Foreground owner of independent local vLLM services; never attaches to others."""
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import time
import urllib.request
from urllib.parse import urlparse
from .data import atomic_json
from .transport import digest


def model_runtime_env(**overrides):
    """Do not let report/tool dependencies override the pinned vLLM environment."""
    env=dict(os.environ)
    for key in ('PYTHONPATH','PYTHONHOME'):env.pop(key,None)
    env.update(PYTHONNOUSERSITE='1',**overrides)
    return env


def gpu_inventory():
    cmd=['nvidia-smi','--query-gpu=index,uuid,name,memory.total,memory.used,utilization.gpu','--format=csv,noheader,nounits']
    result=subprocess.run(cmd,check=True,capture_output=True,text=True,timeout=15)
    rows=[]
    for line in result.stdout.splitlines():
        i,uid,name,total,used,util=[x.strip() for x in line.split(',')]
        rows.append(dict(index=int(i),uuid=uid,name=name,total_mib=int(total),used_mib=int(used),utilization=int(util)))
    return rows


def preflight(config):
    report=dict(local_time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),disk_free_gib=round(shutil.disk_usage(Path.cwd()).free/2**30,2),models={})
    try:report['gpus']=gpu_inventory()
    except Exception as exc:report['gpu_query_error']=str(exc)
    for role,p in config['models'].items():
        path=Path(p['path']);cfg=path/'config.json'
        report['models'][role]=dict(path=str(path),exists=path.is_dir(),config_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest() if cfg.exists() else None,
                                  weight_files=len(list(path.glob('*.safetensors'))))
    return report


def serve(config,out,python,gpus=(2,0)):
    from .campaign import protect_archive
    protect_archive(out)
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    roles=list(config.get('service_order', ('buyer','seller')))
    if len(gpus)!=len(roles) or len(set(gpus))!=len(gpus):raise ValueError('Each service needs one distinct GPU')
    if set(roles)!=set(config['models']):raise ValueError('Service roles must match configured models')
    if not Path(python).is_file():raise ValueError('vLLM Python not found')
    if shutil.disk_usage(out).free<2*2**30:raise RuntimeError('Less than 2 GiB disk headroom; free disk first')
    # Cooperative leases and a fresh occupancy check; no kill/pkill or service reuse.
    processes=[];entries=[];manifest=dict(purpose='slm-harness-phase1',status='starting',servers=entries)
    with ExitStack() as stack:
        lock=stack.enter_context((out/'.service.lock').open('a'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        atomic_json(out.parent/'service_owner_identity.json',dict(pid=os.getpid(),start_ticks=Path(f'/proc/{os.getpid()}/stat').read_text().split()[21]))
        for gpu in sorted(gpus):
            lease=stack.enter_context(open(f'/tmp/slm_harness_gpu_{gpu}.lease','a'));fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        inventory={r['index']:r for r in gpu_inventory()}
        for role,gpu in zip(roles,gpus):
            r=inventory[gpu]
            if r['used_mib']>1024 or r['utilization']>5:raise RuntimeError(f'GPU {gpu} is occupied; refusing to use it')
            minimum=config['models'][role].get('min_vram_mib',75000)
            if r['total_mib']<minimum:raise RuntimeError(f'{role} requires at least {minimum} MiB VRAM')
        versions={}
        for role,gpu in zip(roles,gpus):
            p=config['models'][role];u=urlparse(p['endpoint']);path=Path(p['path']).resolve()
            if u.hostname!='127.0.0.1' or not u.port or u.path!='/v1':raise ValueError('Use 127.0.0.1:port/v1')
            with socket.socket() as sock:sock.bind(('127.0.0.1',u.port))
            if not (path/'config.json').is_file() or not list(path.glob('*.safetensors')):raise ValueError('Local model incomplete')
            runtime=p.get('runtime_python',python)
            if runtime not in versions:
                versions[runtime]=subprocess.run([runtime,'-c','from importlib.metadata import version; print(version("vllm"))'],env=model_runtime_env(),check=True,capture_output=True,text=True,timeout=30).stdout.strip()
            # These vLLM versions require numeric CUDA_VISIBLE_DEVICES. Verify that
            # PCI ordering maps that number to the intended physical UUID first.
            selected=subprocess.run([runtime,'-c','import torch; print(torch.cuda.get_device_properties(0).uuid)'],
                env=model_runtime_env(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(gpu)),
                check=True,capture_output=True,text=True,timeout=30).stdout.strip()
            if selected.removeprefix('GPU-')!=inventory[gpu]['uuid'].removeprefix('GPU-'):
                raise RuntimeError(f'CUDA/NVML GPU mapping mismatch for GPU {gpu}')
            if p.get('require_verified_download'):
                proof=json.loads((path/'model_provenance.json').read_text())
                if proof.get('status')!='verified' or proof.get('revision')!=p['revision']:raise ValueError('Model download is not verified at the pinned revision')
        previous_handlers={}
        def stop(signum,frame):raise KeyboardInterrupt
        for sig in (signal.SIGINT,signal.SIGTERM):previous_handlers[sig]=signal.signal(sig,stop)
        try:
            for role,gpu in zip(roles,gpus):
                p=config['models'][role];path=Path(p['path']).resolve();port=urlparse(p['endpoint']).port
                runtime=p.get('runtime_python',python);version=versions[runtime]
                fingerprint=digest(dict(config=hashlib.sha256((path/'config.json').read_bytes()).hexdigest(),
                    weights=[(x.name,x.stat().st_size,x.stat().st_mtime_ns) for x in sorted(path.glob('*.safetensors'))],vllm=version))
                log=stack.enter_context((out/f'{role}.log').open('ab'))
                command=[runtime,'-m','vllm.entrypoints.openai.api_server','--model',str(path),'--served-model-name',p['model'],
                    '--host','127.0.0.1','--port',str(port),'--tensor-parallel-size','1','--dtype','bfloat16',
                    '--max-model-len',str(p.get('max_model_len',10240)),'--max-num-seqs',str(p.get('max_num_seqs',8)),
                    '--gpu-memory-utilization',str(p.get('gpu_memory_utilization',0.90))]
                version_pair=tuple(int(x) for x in version.split('.')[:2])
                command.append('--no-enable-log-requests' if version_pair>=(0,18) else '--disable-log-requests')
                if p.get('language_model_only'):command.append('--language-model-only')
                if p.get('enforce_eager'):command.append('--enforce-eager')
                cache=out/'cache'/role;cache.mkdir(parents=True,exist_ok=True)
                env=model_runtime_env(CUDA_DEVICE_ORDER='PCI_BUS_ID',CUDA_VISIBLE_DEVICES=str(gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                         OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',
                         HF_HOME=str(cache/'hf'),VLLM_CACHE_ROOT=str(cache/'vllm'),TRITON_CACHE_DIR=str(cache/'triton'),
                         TORCHINDUCTOR_CACHE_DIR=str(cache/'inductor'))
                proc=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True);processes.append(proc)
                entries.append(dict(role=role,endpoint=p['endpoint'],served_model=p['model'],model_path=str(path),model_fingerprint=fingerprint,
                                    fingerprint_kind='config content + weight file sizes/mtimes + vLLM version; not full weight-content hash',
                                    pid=proc.pid,start_ticks=(Path('/proc')/str(proc.pid)/'stat').read_text().split()[21],gpu=inventory[gpu],command=command))
            atomic_json(out/'servers.json',manifest);deadline=time.monotonic()+900
            ready=set()
            while len(ready)<len(roles):
                for entry,proc in zip(entries,processes):
                    if proc.poll() is not None:raise RuntimeError('Owned service exited; inspect '+entry['role']+'.log')
                    try:
                        with urllib.request.urlopen(entry['endpoint']+'/models',timeout=2) as response:models=json.load(response)
                        if entry['served_model'] in {x['id'] for x in models['data']}:ready.add(entry['role'])
                    except (OSError,ValueError):pass
                if time.monotonic()>deadline:raise TimeoutError('Owned services did not become ready in 15 minutes')
                if len(ready)<len(roles):time.sleep(2)
            manifest['status']='ready';atomic_json(out/'servers.json',manifest)
            print('READY '+str(out/'servers.json'),flush=True)
            while all(proc.poll() is None for proc in processes):time.sleep(2)
            raise RuntimeError('Owned service stopped unexpectedly')
        finally:
            manifest['status']='stopped';atomic_json(out/'servers.json',manifest)
            for proc in processes:
                if proc.poll() is None:os.killpg(proc.pid,signal.SIGTERM)
            for proc in processes:
                try:proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    if proc.poll() is None:os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait(timeout=10)
            for sig,handler in previous_handlers.items():signal.signal(sig,handler)


def main():
    import argparse
    from .campaign import apply_review
    p=argparse.ArgumentParser();p.add_argument('--config',default='experiments/slm_harness/configs/ab_fusion.json')
    p.add_argument('--out',default='runs/slm_harness/ab_fusion_v2_20261206');p.add_argument('--stage',required=True)
    p.add_argument('--gpus',help='Three explicitly selected idle GPUs, in buyer,seller,buyer30 order')
    p.add_argument('--review');p.add_argument('--execute',action='store_true');a=p.parse_args()
    config=json.loads(Path(a.config).read_text())
    if not a.execute:print(json.dumps(preflight(config),indent=2));return
    if not a.review or not a.gpus:p.error('--review and --gpus are required for service startup')
    config=apply_review(config,a.review,a.stage);out=Path(a.out)
    serve(config,out/'services',config['models']['buyer']['runtime_python'],tuple(map(int,a.gpus.split(','))))

if __name__=='__main__':main()

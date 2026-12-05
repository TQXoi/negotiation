"""Own a fresh 30B server for a bounded 4-item, 2-persona component pilot."""
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'tools'))
from framework.bpg.component_ablation_20261128 import ARMS
from launch_threshold_online_20261123 import gpu_idle

OUT=ROOT/'runs/component_ablation_20261128/online_pilot'
GPU=3
PORT=8068
NAME='bpg-component-pilot-30b-20261128'
MODEL='/work5/qixint/models/Qwen3-30B-A3B-Instruct-2507'
VLLM='/work5/qixint/venvs/vllm-cu124/bin/python'
PY='/work5/qixint/miniconda3/envs/research/bin/python'


def stop(proc):
    if proc is not None and proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'manifest.json').exists():
        raise RuntimeError('Pilot already started; inspect artifacts before any rerun')
    if not gpu_idle(GPU):raise RuntimeError(f'GPU {GPU} is not idle')
    with socket.socket() as check:check.bind(('127.0.0.1',PORT))
    lock=ROOT/f'runs/gpu_lock_{GPU}'
    lock.mkdir()  # exclusive claim, never remove someone else's lock
    server=worker=None
    def interrupted(signum,frame):raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    try:
        (lock/'owner.json').write_text(json.dumps(dict(pid=os.getpid(),purpose='component pilot',out=str(OUT))))
        if not gpu_idle(GPU):raise RuntimeError('GPU became busy after lock')
        manifest=dict(gpu=GPU,port=PORT,model=MODEL,served_model=NAME,arms=list(ARMS)+['og_narrator_v2'],
                      items=4,rollouts=1,personas=['neutral','unyielding'],episodes=120,max_rounds=6,
                      concurrency=8,max_tokens=1024,seed=20260929,
                      note='pilot only; first four test items, max_tokens lower than historical 4000; no frontier calls')
        (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
        env={**os.environ,'CUDA_VISIBLE_DEVICES':str(GPU),'CUDA_DEVICE_ORDER':'PCI_BUS_ID',
             'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
        command=[VLLM,'-m','vllm.entrypoints.openai.api_server','--model',MODEL,'--served-model-name',NAME,
                 '--host','127.0.0.1','--port',str(PORT),'--tensor-parallel-size','1','--max-model-len','10240',
                 '--gpu-memory-utilization','0.90','--max-num-seqs','32','--disable-log-requests']
        with (OUT/'vllm.log').open('w') as log:
            server=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        (OUT/'server.json').write_text(json.dumps(dict(pid=server.pid,command=command),indent=2))
        deadline=time.monotonic()+600
        while True:
            if server.poll() is not None:raise RuntimeError('Own server exited; inspect vllm.log')
            if time.monotonic()>deadline:raise TimeoutError('Server startup >600s')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{PORT}/v1/models',timeout=2) as response:
                    assert NAME in [x['id'] for x in json.load(response)['data']]
                break
            except (OSError,ValueError):time.sleep(5)
        print('Own 30B server ready on GPU 3 / port 8068',flush=True)
        spec=f'openai@http://127.0.0.1:{PORT}/v1:{NAME}'
        for persona in manifest['personas']:
            out=OUT/persona
            out.mkdir()
            env.update(OPENAI_API_KEY='dummy',NEGOTIATION_BPG_MODEL=spec,
                       NEGOTIATION_BPG_CACHE=str(out/'llm_cache.jsonl'))
            cmd=[PY,'tools/simple_component_eval_20261128.py','--buyer-model',spec,'--seller-model',spec,
                 '--buyer-variants',','.join(manifest['arms']),'--variant-schedule','round_robin',
                 '--num-test-instances','4','--rollouts-per-instance','1','--max-turns','6',
                 '--buyer-temperature','1.0','--seller-temperature','0.7','--max-tokens','1024',
                 '--scenarios-jsonl','Simple_Env/research_splits/amazonhistoryprice_test128_first_budget0.8.jsonl',
                 '--require-scenarios-jsonl','--redact-private-thought','--concurrency','8','--seed','20260929',
                 '--episode-retries','0','--openai-request-timeout','120','--output-dir',str(out/'online'),
                 '--seller-persona',persona]
            with (out/'eval.log').open('w') as log:
                worker=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            worker.wait(timeout=1200)
            if worker.returncode:raise RuntimeError(f'{persona} evaluation failed')
            print(f'{persona} completed',flush=True)
        (OUT/'DONE.json').write_text(json.dumps(dict(completed_at=time.time())))
    except BaseException as exc:
        (OUT/'STOPPED.json').write_text(json.dumps(dict(error=str(exc))))
        raise
    finally:
        stop(worker)
        stop(server)
        (lock/'owner.json').unlink(missing_ok=True)
        lock.rmdir()
        (OUT/'cleanup.json').write_text(json.dumps(dict(server_stopped=True,lock_released=True,time=time.time())))


if __name__=='__main__':main()

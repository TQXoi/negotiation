"""Load owned services, perform two tiny calls, then release their GPUs."""
import json
import argparse
from pathlib import Path
import signal
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.slm_harness.core import json_object
from experiments.slm_harness.data import atomic_json
from experiments.slm_harness.runner import verify_servers,run_lock
from experiments.slm_harness.transport import Client,Ledger,Limits


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out',default=str(ROOT/'runs/model_setup_20261204/local_verification'));args=parser.parse_args()
    config_path=ROOT/'experiments/slm_harness/configs/phase1_qwen35_9b.json'
    config=json.loads(config_path.read_text());out=Path(args.out).resolve()
    with run_lock(out):
        proof=out/'verification.json'
        if proof.exists():raise RuntimeError('Verification record exists; inspect it rather than automatically repeating calls')
        command=[sys.executable,'-m','experiments.slm_harness','serve','--config',str(config_path),'--gpus','2,0','--out',str(out/'services')]
        result=dict(status='starting',model_calls=0,experiment_episodes=0,config=str(config_path))
        proc=None;ledger=None
        try:
            with (out/'supervisor.log').open('w') as log:
                proc=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                deadline=time.monotonic()+1000
                while True:
                    if proc.poll() is not None:raise RuntimeError('Service startup failed; inspect service logs')
                    manifest=out/'services/servers.json'
                    if manifest.exists():
                        ownership=json.loads(manifest.read_text())
                        if ownership.get('status')=='ready':break
                    if time.monotonic()>deadline:raise TimeoutError('Service readiness timed out')
                    time.sleep(2)
                verify_servers(config,ownership);result['servers']=ownership
                ledger=Ledger(out/'requests.sqlite',Limits(calls=2,reserved_tokens=5000,output_tokens=256,input_tokens_per_call=2000,timeout=120))
                checks={}
                for role,profile in config['models'].items():
                    client=Client(ledger,profile,dict(campaign_seed=20261204,item='connectivity-only',persona='none',rollout=0),'live',ownership)
                    answer=client.complete('Return only a JSON object.','Connectivity check: return exactly {"status":"ready"}.',0.,128,'connectivity')
                    if json_object(answer)!={'status':'ready'}:raise RuntimeError(role+' did not return expected connectivity JSON')
                    checks[role]=dict(model=profile['model'],answer=answer,requests=client.stats)
                result.update(status='verified',checks=checks,ledger=ledger.summary(),model_calls=2)
        except BaseException as exc:
            result.update(status='failed',error_type=type(exc).__name__,error=str(exc));raise
        finally:
            if proc is not None and proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.send_signal(signal.SIGTERM);proc.wait(timeout=30)
            result['services_stopped']=proc is None or proc.poll() is not None
            if ledger is not None:
                result['ledger']=ledger.summary();result['model_calls']=result['ledger']['physical_requests']
            atomic_json(proof,result)
        print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()

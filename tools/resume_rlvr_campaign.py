"""Wait for free dedicated GPUs, then resume an audited RLVR campaign.

No occupied GPU or foreign service is adopted. The campaign skips completed
episodes and keeps its persistent request ledger. STOP also cancels waiting.
"""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.slm_harness.campaign import now, plan
from experiments.slm_harness.data import atomic_json, immutable_json
from experiments.slm_harness.serve import gpu_inventory


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();out=a.out.resolve();config=a.config.resolve()
    cfg=json.loads(config.read_text());manifest,_=plan(cfg)
    immutable_json(out/'manifest.json',manifest)
    lock=(out/'resume_supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prior=json.loads((out/'campaign_status.json').read_text())
    owner=None

    def status(state,reason):
        atomic_json(out/'campaign_status.json',dict(prior,state=state,updated=now(),
            active_jobs=[],pid=os.getpid(),reason=reason))

    def launch(command,logname,pidname):
        with (out/logname).open('a') as log:
            proc=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=log,stderr=log,start_new_session=True)
        (out/pidname).write_text(str(proc.pid)+'\n')
        return proc

    try:
        status('waiting_resources','修复已验证；等待 GPU 0、2、3 空闲后自动恢复，保留已完成 219 局。')
        monitor=launch([sys.executable,'-u','-m','experiments.slm_harness.monitor',
            '--out',str(out),'--watch'],'monitor.log','monitor.pid')
        while True:
            if (out/'STOP').exists():
                status('stopped','user_stop_file during resource wait');return
            inventory={g['index']:g for g in gpu_inventory()}
            busy=[g for i,g in inventory.items() if i in (0,2,3) and (g['used_mib']>1024 or g['utilization']>5)]
            if all(i in inventory for i in (0,2,3)) and not busy:break
            status('waiting_resources','等待独立 GPU 空闲：'+', '.join(
                f"GPU {g['index']} 显存 {g['used_mib']} MiB、利用率 {g['utilization']}%" for g in busy))
            print(now(), 'waiting for free GPUs', flush=True)
            time.sleep(60)
        status('starting_services','GPU 已空闲，正在启动本项目专属模型服务。')
        atomic_json(out/'services/servers.json',dict(purpose='slm-harness-phase1',status='starting',servers=[]))
        code=('import json,sys; from experiments.slm_harness.serve import serve; '
              'serve(json.load(open(sys.argv[1])),sys.argv[2],sys.executable,gpus=(2,0,3))')
        owner=launch([sys.executable,'-u','-c',code,str(config),str(out/'services')],
            'service_owner.log','service_owner.pid')
        atomic_json(out/'service_owner_identity.json',dict(pid=owner.pid,
            start_ticks=(Path('/proc')/str(owner.pid)/'stat').read_text().split()[21]))
        deadline=time.monotonic()+1200
        while time.monotonic()<deadline:
            if (out/'STOP').exists():
                status('stopped','user_stop_file during service startup');return
            if owner.poll() is not None:raise RuntimeError('Owned service startup failed; inspect service_owner.log')
            services=json.loads((out/'services/servers.json').read_text())
            if services.get('status')=='ready':break
            status('starting_services','正在加载专属模型，等待三个服务就绪。')
            time.sleep(10)
        else:raise TimeoutError('Dedicated service startup exceeded 20 minutes')
        process=launch([sys.executable,'-u','-m','experiments.slm_harness.campaign',
            '--config',str(config),'--out',str(out)],'campaign.log','campaign.pid')
        rc=process.wait()
        if rc:raise RuntimeError(f'Campaign exited with code {rc}; inspect campaign.log')
    except Exception as exc:
        status('failed',f'resume_supervisor: {type(exc).__name__}: {exc}')
        raise
    finally:
        if owner is not None and owner.poll() is None:
            owner.terminate()
            owner.wait(timeout=90)


if __name__=='__main__':main()

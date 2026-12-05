"""Finite, archived Marketplace pilot; only owns its own model service."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tools'))
import run_ap_public_portfolio_20261110 as engine

OUT=ROOT/'runs/magentic_migration_20261113/pilot_r1'
PY='/work5/qixint/venvs/magentic-bpg/bin/python'


def publish(stage, **extra):
    engine.save(OUT/'status.json',dict(stage=stage,pid=os.getpid(),**extra))


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    paths=[Path(__file__),ROOT/'tools/marketplace/run_pilot.py',ROOT/'framework/marketplace/bpg_v0.py',
           ROOT/'framework/marketplace/compat.py',ROOT/'tests/marketplace/test_bpg_v0.py',
           ROOT/'tests/marketplace/test_action_flow.py',ROOT/'tests/marketplace/test_compat.py']
    sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    for path in paths:
        dest=OUT/'source_snapshot'/path.relative_to(ROOT)
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    dependencies=subprocess.check_output([PY,'-m','pip','freeze'],text=True)
    (OUT/'dependencies.txt').write_text(dependencies)
    engine.save(OUT/'manifest.json',dict(sources=sources,seeds=[2026111301,2026111302,2026111303],
        arms=['official','fixed_batch','bpg'],dataset='mexican_3_9',max_market_runs=9,
        customer_episodes=27,stage='development pilot; not held-out confirmation',
        no_reward_reruns=True,information='No hidden seller tables; no offline training artifacts'))
    engine.OUT=OUT;engine.publish=publish
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        engine.service('Qwen3-14B',8043)
        for seed in [2026111301,2026111302,2026111303]:
            for arm in ['official','fixed_batch','bpg']:
                for path,digest in sources.items():
                    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path
                dest=OUT/f'{arm}_{seed}'
                with (OUT/f'{arm}_{seed}.log').open('w') as log:
                    engine.ACTIVE=subprocess.Popen([PY,'-u',str(ROOT/'tools/marketplace/run_pilot.py'),
                        '--arm',arm,'--seed',str(seed),'--out',str(dest)],cwd=ROOT,
                        stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    while engine.ACTIVE.poll() is None:
                        publish('running',arm=arm,seed=seed);time.sleep(10)
                    assert engine.ACTIVE.returncode==0, str(dest)
                    engine.ACTIVE=None
        publish('complete')
    except BaseException:
        publish('needs_attention',error=traceback.format_exc());raise
    finally:
        engine.cleanup()


if __name__=='__main__':main()

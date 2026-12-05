"""Add frozen OG to the ongoing held-out Llama comparison without editing its manifest.
Uses the already owned 8006/8018 services, does not stop them or tune any policy.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/ap_unseen_og_20261102'
CFG = ROOT / 'configs/wrapup_focus_20261102'


def main():
    OUT.mkdir(exist_ok=True)
    lock = (OUT / 'runner.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = json.loads((CFG / 'plan.json').read_text())
    commands = json.loads((CFG / 'commands.json').read_text())
    jobs = []
    for source in commands:
        if source['block'] != 'unseen_seller' or source['arm'] != 'direct':
            continue
        c = dict(source); c['argv'] = source['argv'].copy(); c['arm'] = 'og'
        c['out'] = str(OUT / str(c['seed']))
        c['argv'][c['argv'].index('--out') + 1] = c['out']
        c['argv'][c['argv'].index('--buyer-impl') + 1] = 'og_adapted'
        jobs.append(c)
    assert len(jobs) == 3
    manifest = dict(jobs=jobs, source_sha256=plan['sources'],
                    reason='Add OG for comparison against BPG; no selection or tuning on unseen-seller outcomes')
    mp = OUT / 'manifest.json'
    if mp.exists():
        assert json.loads(mp.read_text()) == manifest
    mp.write_text(json.dumps(manifest, indent=2))
    def status(stage, **kwargs):
        latest = {}
        for c in jobs:
            p = Path(c['out']) / 'tasks.jsonl'
            if p.exists():
                for line in p.read_text().splitlines():
                    try:
                        row = json.loads(line)
                        latest[(c['seed'], row['family'], row['task'])] = row
                    except json.JSONDecodeError:
                        continue
        rows = list(latest.values())
        valid = [r for r in rows if r.get('returncode') == 0 and 'buyer_score' in (r.get('summary') or {})]
        data = dict(stage=stage, pid=os.getpid(), updated_utc=datetime.now(timezone.utc).isoformat(),
                    expected=42, valid=len(valid), invalid=len(rows)-len(valid),
                    scores=[r['summary']['buyer_score'] for r in valid],
                    success=sum(bool(r['summary'].get('success')) for r in valid), **kwargs)
        tmp = OUT / 'status.tmp'; tmp.write_text(json.dumps(data, indent=2)); tmp.replace(OUT / 'status.json')
    try:
        for c in jobs:
            for f, h in plan['sources'].items():
                assert hashlib.sha256(Path(f).read_bytes()).hexdigest() == h, f
            dest = Path(c['out']); dest.mkdir(exist_ok=True)
            env = {k: v for k, v in os.environ.items() if not k.startswith('BPG_AP_')}
            env.update(c['env']); env['OPENAI_API_KEY'] = 'dummy'
            with (dest / 'driver.log').open('a') as log:
                p = subprocess.Popen(c['argv'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                while p.poll() is None:
                    status('running', seed=c['seed']); time.sleep(30)
                if p.returncode:
                    raise RuntimeError('OG addon failed: ' + str(dest))
        status('complete')
    except BaseException:
        status('needs_attention', error=traceback.format_exc())
        raise


if __name__ == '__main__':
    main()

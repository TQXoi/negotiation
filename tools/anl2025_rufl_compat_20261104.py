"""Explicit RUFL compatibility revision; preserve failed unmodified audit.

Supply public deadlines after a thread's NMI has been detached, and attach
the center's own outcome spaces to its own side utilities. No opponent utility
is accessed. Bidding, learning, lookahead and acceptance code are inherited.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import anl2025_revalidate_20261104 as base
from bpg_version_archive_20261104 import freeze

OUT=base.ROOT/'runs/anl2025_rufl_compat_20261104'


def setup():
    runner=base.setup()
    original=runner.BASELINES['rufl2025']
    class RUFLCompat(original):
        def init(self):
            if hasattr(self.ufun,'side_ufuns') and hasattr(self.ufun,'outcome_spaces'):
                for u,space in zip(self.ufun.side_ufuns(),self.ufun.outcome_spaces):
                    if u is not None and u.outcome_space is None:u.outcome_space=space
            super().init()
        def get_nsteps_for_negotation_index(self,index):
            module=sys.modules[original.__module__]
            nmi=module.get_nmi_from_index(self,index)
            # Every thread in this audit has the same publicly declared 30 steps.
            return nmi.n_steps if nmi is not None else 30
    runner.BASELINES['rufl2025']=RUFLCompat
    return runner


def main():
    if len(sys.argv)>1:
        j=json.loads(sys.argv[1]);runner=setup()
        scenario=runner.load_scenario(base.EXTERNAL/'official/anl-2025-platform/scenarios',j['scenario'],j['seed'])
        r=runner.run_episode(scenario=scenario,variant='rufl2025',repetition=j['rep'],nsteps=30,episode_seed=j['seed'])
        r['implementation']='RUFLCompat_public_metadata_v1'
        Path(sys.argv[2]).write_text(json.dumps(r,ensure_ascii=False));return
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    original=json.loads((base.OUT/'manifest.json').read_text())
    sources=dict(original['sources']);sources[str(Path(__file__).resolve())]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    jobs=[j for j in original['jobs'] if j['arm']=='rufl2025']
    manifest=dict(sources=sources,jobs=jobs,parent=str(base.OUT),reuse_controls='Original 45 non-RUFL tasks; same scenarios, seeds and opponents.',
                  changes=['public n_steps fallback for detached NMI','center-owned outcome spaces on own side ufuns'],nsteps=30)
    p=OUT/'manifest.json'
    if p.exists():assert json.loads(p.read_text())==manifest
    else:p.write_text(json.dumps(manifest,indent=2))
    freeze('anl2025_rufl_public_metadata_v1',sources,manifest)
    rows=[]
    for i,j in enumerate(jobs):
        for f,h in sources.items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
        dest=OUT/f'episode_{i:03d}.json'
        if not dest.exists():
            with (OUT/f'episode_{i:03d}.log').open('w') as log:
                try:
                    subprocess.run([sys.executable,str(Path(__file__)),json.dumps(j),str(dest)],cwd=base.ROOT,
                                   stdout=log,stderr=subprocess.STDOUT,timeout=180,check=True)
                except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
                    dest.write_text(json.dumps(dict(variant='rufl2025',has_error=True,run_error=str(exc),job=j)))
        rows.append(json.loads(dest.read_text()))
        (OUT/'status.json').write_text(json.dumps(dict(stage='running',completed=len(rows),expected=15,errors=sum(bool(r.get('has_error')) for r in rows)),indent=2))
    (OUT/'status.json').write_text(json.dumps(dict(stage='complete' if not any(r.get('has_error') for r in rows) else 'complete_with_errors',
                                               completed=len(rows),expected=15,errors=sum(bool(r.get('has_error')) for r in rows)),indent=2))


if __name__=='__main__':main()

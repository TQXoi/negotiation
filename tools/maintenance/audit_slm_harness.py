"""Offline integrity/source-control audit; never opens old experiment stores writable."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
TAG='archive/dev16-rlvr-20261204'
EXPECTED='c11c05728d37e13ca03d259abae07a99931faa803bb864b4e66d084501fb89a0'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def audit():
    archive=ROOT/'runs/slm_harness/rlvr_20261204';manifest=json.loads((archive/'manifest.json').read_text())
    assert sha(archive/'manifest.json')==EXPECTED
    for path,expected in manifest['source_hashes'].items():
        blob=subprocess.check_output(['git','show',TAG+':'+path],cwd=ROOT)
        assert hashlib.sha256(blob).hexdigest()==expected,path
    old=json.loads((ROOT/'docs/reports/2026-12-05_slm_harness_dev16/analysis.json').read_text())
    changed=[name for name,h in old['episode_hashes'].items() if sha(archive/'episodes'/name)!=h]
    assert not changed,changed
    paths=[Path(p) for p in subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0') if p]
    forbidden=[str(p) for p in paths if any(v in p.parts for v in ('runs','checkpoints','__pycache__')) or p.suffix in ('.sqlite','.pkl','.npz','.pyc') or p.name=='.env']
    large=[str(p) for p in paths if (ROOT/p).is_file() and (ROOT/p).stat().st_size>1000000]
    assert not forbidden and not large,(forbidden,large)
    replay=json.loads((ROOT/'docs/slm_harness/narrator_replay.json').read_text());assert replay['pass']
    from experiments.slm_harness.campaign import plan
    config=json.loads((ROOT/'experiments/slm_harness/configs/dev78.json').read_text());m,_=plan(config)
    stage_counts={stage:sum(j['stage']==stage for j in m['jobs']) for stage in m['stages']}
    assert stage_counts==dict(narrator=192,planner=192,dev16=1280,dev62=4960)
    return dict(archive_manifest_sha256=EXPECTED,archive_source_files_verified=len(manifest['source_hashes']),
        archived_episodes_verified=len(old['episode_hashes']),changed_archived_episodes=changed,
        forbidden_tracked_files=forbidden,tracked_files_over_1MB=large,stage_job_counts=stage_counts,
        new_campaign_directory_exists=(ROOT/'runs/slm_harness/dev78_20261205').exists(),
        implementation_hashes={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'experiments/slm_harness').rglob('*.py'))},
        narrator_replay_pass=replay['pass'],models_called_by_audit=0)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--out');args=parser.parse_args();result=audit()
    if args.out:
        path=Path(args.out);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='implementation_hashes'},indent=2))

if __name__=='__main__':main()

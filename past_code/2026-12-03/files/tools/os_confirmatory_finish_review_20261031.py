"""Read-only experiment monitor; updates separate reviewed analysis on completion/failure."""
import fcntl, hashlib, json, os, subprocess, time
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/os_confirmatory_20261029'
lock=(OUT/'finish_review_20261031.lock').open('w')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
os.chdir(ROOT)
os.environ.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MPLCONFIGDIR='/tmp/bpg-matplotlib')
while True:
    state=json.loads((OUT/'resume_status_20261031.json').read_text())
    alive=Path('/proc'/Path(str(state['supervisor_pid']))).exists()
    complete=partial=0
    for folder in OUT.iterdir():
        if not folder.is_dir() or folder.name.startswith('smoke') or not (folder/'config.json').exists():continue
        for p in folder.glob('*.jsonl'):
            if p.name=='bpg_cache.jsonl':continue
            try:n=len(p.read_text().splitlines())
            except FileNotFoundError:continue  # atomic completion rename
            if '.partial.' in p.name:partial+=n
            else:complete+=n
    terminal=state['stage'] in ('complete','failed') or not alive
    status={'updated_utc':datetime.now(timezone.utc).isoformat(), 'monitor_pid':os.getpid(), 'supervisor_alive':alive, 'stage':state['stage'], 'completed_file_rows':complete, 'partial_rows_excluded':partial, 'planned':3800}
    if terminal:
        m=json.loads((OUT/'source_manifest.json').read_text())
        status['source_mismatches']=[k for k,v in m.items() if hashlib.sha256(Path(k).read_bytes()).hexdigest()!=v]
        p=subprocess.run(['/work5/qixint/miniconda3/envs/research/bin/python','tools/os_confirmatory_analyze_reviewed_20261031.py'])
        status['analysis_exit_code']=p.returncode
        if p.returncode==0:
            a=json.loads((OUT/'analysis_reviewed_20261031.json').read_text())
            status['validated_complete']=a['complete'] and not status['source_mismatches']
        status['state']='complete' if status.get('validated_complete') else 'needs_attention'
    else:status['state']='running'
    tmp=OUT/'finish_review_status_20261031.tmp'
    tmp.write_text(json.dumps(status,indent=2));tmp.replace(OUT/'finish_review_status_20261031.json')
    if terminal:break
    time.sleep(30)

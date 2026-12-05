"""Merge audit metadata across the timeout continuation; never edit raw runs."""
import json
from pathlib import Path
import time
import analyze_wrapup_gaps_20261105 as analysis

ROOT=Path(__file__).resolve().parents[1]
OLD=ROOT/'runs/wrapup_gaps_20261105'
NEW=ROOT/'runs/buyer30b_os_timeout_20261105'
OUT=ROOT/'runs/wrapup_completion_20261105'


def read(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    analysis.OUT=OUT
    analysis.REPORT=ROOT/'docs/shared/2026-11-05_Wrapup补测_最终合并配对分析_CN.md'
    while True:
        m=read(OLD/'manifest.json',None);new=read(NEW/'manifest.json',None)
        if new is None:time.sleep(15);continue
        m['formal']=[c for c in m['formal'] if not(c['block']=='buyer30b' and c['arm']=='os')]+new['formal']
        m['continuation_provenance']=dict(original=str(OLD),timeout_continuation=str(NEW),
            change='Only external task timeout 7200 -> 21600 seconds; old failed attempt retained.')
        (OUT/'manifest.json').write_text(json.dumps(m,indent=2))
        audits=read(OLD/'audits.json',[])+read(NEW/'audits.json',[])
        (OUT/'audits.json').write_text(json.dumps(audits,indent=2))
        status=read(NEW/'status.json',dict(stage='starting'))
        (OUT/'status.json').write_text(json.dumps(status,indent=2))
        stage=analysis.analyze()
        if stage in ['complete','needs_attention']:break
        time.sleep(30)


if __name__=='__main__':main()

"""Re-run the discrepant same-parameter case without modifying frozen results."""
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'runs/anl_repeatability_20261105'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for hashseed in ['0','1','2']:
        for rep in range(2):
            for arm in ['static_default','static_tuned']:
                job = dict(stage='test', scenario='generated', scenario_seed=2026123104,
                           seed=2026123104, rep=4, profile='boulware2025', arm=arm)
                dest = OUT/f'hash{hashseed}_repeat{rep}_{arm}.json'
                env = os.environ.copy(); env.update(PYTHONHASHSEED=hashseed, OPENBLAS_NUM_THREADS='1',
                                                   OMP_NUM_THREADS='1', MPLCONFIGDIR='/tmp/anl2025-mpl')
                if not dest.exists():
                    with dest.with_suffix('.log').open('w') as log:
                        subprocess.run([sys.executable, str(ROOT/'tools/run_anl_fitted_20261104.py'),
                                        '--worker', json.dumps(job), '--output', str(dest)], cwd=ROOT,
                                       env=env, stdout=log, stderr=subprocess.STDOUT, timeout=240, check=True)
                row = json.loads(dest.read_text()); assert not row.get('has_error')
                rows.append(dict(hashseed=hashseed, repeat=rep, arm=arm,
                                 utility=row['center_utility'], agreements=row.get('agreements'), file=str(dest)))
                (OUT/'status.json').write_text(json.dumps(dict(stage='running', completed=len(rows), expected=12,
                    pid=os.getpid(), updated_utc=datetime.now(timezone.utc).isoformat()), indent=2))
    pairs = [dict(hashseed=h, repeat=r,
                  delta=next(x['utility'] for x in rows if (x['hashseed'],x['repeat'],x['arm'])==(h,r,'static_tuned'))
                       -next(x['utility'] for x in rows if (x['hashseed'],x['repeat'],x['arm'])==(h,r,'static_default')))
             for h in ['0','1','2'] for r in range(2)]
    result = dict(stage='complete', completed=12, expected=12, rows=rows, paired_deltas=pairs,
                  all_identical=len({r['utility'] for r in rows})==1,
                  caveat='One targeted case only. No changes to original test results or planner parameters.')
    (OUT/'summary.json').write_text(json.dumps(result, indent=2))
    (OUT/'status.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__': main()

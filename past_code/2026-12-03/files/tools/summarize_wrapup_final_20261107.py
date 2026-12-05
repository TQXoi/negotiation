"""Final descriptive table and post-hoc scenario-cluster sensitivity analysis.

The prespecified task-cluster tests remain in paired_analysis.json. This check
groups Task1-4 together because they share the basic product scenario.
"""
from collections import defaultdict
import csv
import json
from pathlib import Path
import re
import statistics
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/wrapup_final_20261107'


def main():
    manifest=json.loads((OUT/'manifest.json').read_text());groups=defaultdict(dict)
    for c in manifest['formal']+manifest['reused']:
        rows=[json.loads(x) for x in (Path(c['out'])/'tasks.jsonl').read_text().splitlines()]
        assert len(rows)==14
        for r in rows:
            assert r['returncode']==0 and not r['summary'].get('error')
            key=(r['task'],c['seed']);assert key not in groups[(c['block'],c['arm'])]
            groups[(c['block'],c['arm'])][key]=r
    table=[]
    for (block,arm),indexed in sorted(groups.items()):
        rows=list(indexed.values());assert len(rows)==42
        table.append(dict(setting=block,method=arm,episodes=42,
            mean_score=statistics.mean(r['summary']['buyer_score'] for r in rows),
            agreed=sum(r['summary'].get('status')=='agreed' for r in rows),
            positive_agreements=sum(r['summary'].get('status')=='agreed' and r['summary']['buyer_score']>0 for r in rows),
            mean_rounds=statistics.mean(r['summary']['total_rounds'] for r in rows),
            buyer_calls=sum(r['inference']['buyer']['calls'] for r in rows),
            buyer_tokens=sum(r['inference']['buyer']['tokens'] for r in rows),
            seller_tokens=sum(r['inference']['seller']['tokens'] for r in rows),
            mean_observed_task_seconds=statistics.mean(r['elapsed'] for r in rows)))
    (OUT/'descriptive_summary.json').write_text(json.dumps(table,indent=2))
    with (OUT/'paper_table.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    results={}
    for block in ['q14_final','buyer30b','seller30b']:
        a=groups[(block,'v1_probe')]
        for baseline in ['os','og_handshake','direct']:
            b=groups[(block,baseline)];assert set(a)==set(b)
            tasks=defaultdict(list)
            for key,r in a.items():tasks[key[0]].append(r['summary']['buyer_score']-b[key]['summary']['buyer_score'])
            scenarios=defaultdict(list)
            for task,values in tasks.items():
                m=re.search(r'_s(\d+)_',task)
                scenarios['s'+m.group(1) if m else 'basic'].append(statistics.mean(values))
            assert len(scenarios)==11
            ordered=sorted(scenarios);sums=np.array([sum(scenarios[k]) for k in ordered]);counts=np.array([len(scenarios[k]) for k in ordered])
            observed=float(sums.sum()/counts.sum())
            signs=2*((np.arange(1<<11)[:,None]>>np.arange(11))&1)-1
            null=(signs*sums).sum(axis=1)/counts.sum()
            p=float(np.mean(np.abs(null)>=abs(observed)-1e-12))
            rng=np.random.default_rng(20261107);indices=rng.integers(0,11,size=(20000,11))
            draws=sums[indices].sum(axis=1)/counts[indices].sum(axis=1)
            results[block+'/v1_probe_minus_'+baseline]=dict(mean_delta=observed,scenario_clusters=11,
                task_weighted=True,exploratory_cluster_ci95=np.quantile(draws,[.025,.975]).tolist(),
                exact_cluster_sign_flip_p=p)
    previous=0.
    for i,k in enumerate(sorted(results,key=lambda k:results[k]['exact_cluster_sign_flip_p'])):
        previous=max(previous,min(1.,(9-i)*results[k]['exact_cluster_sign_flip_p']))
        results[k]['holm_p_family9']=previous
    result=dict(posthoc_sensitivity=True,reason='Task1-4 share the basic scenario; cluster them together.',
                primary_analysis_unchanged=True,comparisons=results)
    (OUT/'scenario_cluster_sensitivity.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

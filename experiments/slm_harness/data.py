"""Deterministic item grouping, nested dev subsets, immutable split fingerprints."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from .transport import digest

ROOT=Path(__file__).resolve().parents[2]


def rows(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def stratified_order(data,seed):
    groups=defaultdict(list)
    for row in data:groups[str(row.get('category','unknown'))].append(row)
    for group in groups.values():group.sort(key=lambda r:digest((seed,str(r['item_id']))))
    names=sorted(groups,key=lambda s:digest((seed,s)))
    result=[]
    # Round-robin coverage before filling large categories; selection ignores costs/outcomes.
    while any(groups.values()):
        for name in names:
            if groups[name]:result.append(groups[name].pop(0))
    return result


def split_plan(config,stage):
    train=rows(ROOT/config['train_pool']);legacy=rows(ROOT/config['legacy_pool'])
    tr={str(r['item_id']) for r in train};te={str(r['item_id']) for r in legacy}
    if len(tr)!=len(train) or len(te)!=len(legacy) or tr&te:raise ValueError('Duplicate/overlapping item ids')
    dev=[r for r in train if int(hashlib.md5(str(r['item_id']).encode()).hexdigest(),16)%config['dev_fold_mod']==config['dev_fold']]
    spec=config['stages'][stage];is_legacy=spec.get('pool')=='legacy'
    if config.get('protocol') in ('slm_dev78_v1','slm_ab_fusion_v1','slm_ab_unified_v1') and is_legacy:raise ValueError('First-128 execution is prohibited in this campaign')
    pool=legacy if is_legacy else stratified_order(dev,config['campaign_seed'])
    if spec['items']>len(pool):raise ValueError(f"Requested {spec['items']}, available {len(pool)}")
    offset=spec.get('offset',0)
    if offset+spec['items']>len(pool):raise ValueError('Split slice exceeds pool')
    chosen=pool[offset:offset+spec['items']]
    return chosen,dict(train_count=len(train),legacy_count=len(legacy),dev_count=len(dev),
                       overlap=0,selected_ids=[str(r['item_id']) for r in chosen],
                       selected_categories={str(r['item_id']):r.get('category','unknown') for r in chosen},
                       source_hashes={str(p):hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in (config['train_pool'],config['legacy_pool'])},
                       label='held_out_training_repeated_test_benchmark' if is_legacy else 'development_previously_exposed_pool',
                       warning='Per user confirmation, First-128 was never used for training and remains a valid repeated-evaluation test benchmark; it is not claimed never evaluated or the exact original-paper split.')


def source_hashes():
    paths=list((ROOT/'experiments/slm_harness').glob('*.py'))
    paths += [ROOT/'experiments/external_comparisons/run_rlvr_negotiation_paper_eval.py',ROOT/'framework/private_reasoning.py']
    paths += [ROOT/'Simple_Env/buyer/rlvr_paper_baseline.py',ROOT/'Simple_Env/buyer/classical_baselines.py']
    paths += list((ROOT/'framework/bpg').glob('*.py'))
    paths += list((ROOT/'CaSiNo_Env/environment').glob('*.py'))+[ROOT/'CaSiNo_Env/buyer/belief_usable_planner/belief_model.py']
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def immutable_json(path,value):
    path=Path(path);text=json.dumps(value,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if path.exists():
        if path.read_text()!=text:raise ValueError('Immutable manifest changed: '+str(path))
    else:path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');temp.replace(path)

"""Predeclared ANL train/dev/test study, isolated from earlier campaigns."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import anl2025_revalidate_20261104 as base
from bpg_version_archive_20261104 import freeze

ROOT = base.ROOT
OUT = ROOT/'runs/anl_fitted_20261104'
REPORT = ROOT/'docs/shared/2026-11-04_ANL训练集拟合_持续更新_CN.md'
ARMS = ['static_default', 'shrink_default', 'calibrated_default',
        'static_tuned', 'calibrated_tuned', 'boulware2025', 'rufl2025']
GRID = [dict(future_time=t, exponent=e) for t,e in [(.8,2.),(.6,2.),(.8,1.),(.6,1.)]]


def jobs(stage):
    if stage in ['train', 'calibration_dev']:
        start, count = (2026120100,4) if stage=='train' else (2026121100,2)
        arms=['collect_static','collect_shrink']; profiles=['boulware2025','linear2025']
    elif stage=='tune':
        start,count=2026122100,3
        arms=[f'{kind}_grid{i}' for kind in ['static','calibrated'] for i in range(4)]
        profiles=['boulware2025','linear2025']
    elif stage=='policy_dev':
        start,count=2026121100,2;arms=ARMS;profiles=['boulware2025','linear2025']
    else:
        assert stage=='test'
        start,count=2026123100,6;arms=ARMS
        profiles=['boulware2025','linear2025','conceder2025']
    return [dict(stage=stage,scenario=f,scenario_seed=start+i*100+r,
                 seed=start+i*100+r+pi*1000000,rep=r,profile=p,arm=a)
            for i,f in enumerate(['generated','generated_max']) for r in range(count)
            for pi,p in enumerate(profiles) for a in arms]


def worker(job):
    from anl2025_rufl_compat_20261104 import setup
    runner=setup();sys.path.insert(0,str(ROOT))
    from framework.anl_fitted_20261104 import fitted_center
    arm=job['arm']; collector=arm.startswith('collect_')
    if arm not in ['boulware2025','rufl2025']:
        kind='calibrated' if arm.startswith('calibrated') else ('shrink' if 'shrink' in arm else 'static')
        model=json.loads((OUT/'acceptance_model.json').read_text()) if kind=='calibrated' else None
        params=GRID[int(arm.rsplit('grid',1)[1])] if '_grid' in arm else GRID[0]
        if arm.endswith('_tuned'):
            params=json.loads((OUT/'planner_selection.json').read_text())[kind]['params']
        runner.BASELINES[arm]=fitted_center(belief_kind=kind,model=model,collector=collector,**params)
    edge_type=runner.BASELINES[job['profile']]
    runner._edge_assignment=lambda seed:[edge_type]
    original=runner._belief_diagnostics
    def diagnostic(center,truth):
        result=original(center,truth)
        # Hidden utilities are used only in inherited evaluator diagnostics.
        result['training_records']=getattr(center,'training_records',[])
        return result
    runner._belief_diagnostics=diagnostic
    scenario=runner.load_scenario(base.EXTERNAL/'official/anl-2025-platform/scenarios',job['scenario'],job['scenario_seed'])
    row=runner.run_episode(scenario=scenario,variant=arm,repetition=job['rep'],nsteps=30,episode_seed=job['seed'])
    row['job']=job
    row['baseline_implementation']='RUFLCompat_public_metadata_v1' if arm=='rufl2025' else arm
    return row


def fit_acceptance(rows):
    import numpy as np
    from scipy.optimize import minimize
    sys.path.insert(0,str(ROOT))
    # Feature names are duplicated here to avoid importing an ANL runtime
    # merely to fit a small regression. Schema equality is checked on loading.
    names=['bias','time','time_squared','preference','preference_time',
           'log_offer_count','last_offer_match','has_seen_offer']
    train=[r for r in rows if r['job']['stage']=='train']
    records=[x for r in train for x in r['training_records']]
    X=np.array([r['features'] for r in records],dtype=float)
    y=np.array([r['accepted'] for r in records],dtype=float)
    if X.ndim!=2 or X.shape[1]!=8 or len(set(y))<2:
        raise RuntimeError('Insufficient public response labels; keep records and revise collection separately')
    def objective(w):
        z=X@w;p=1/(1+np.exp(-np.clip(z,-40,40)))
        penalty=w.copy();penalty[0]=0
        return float(np.logaddexp(0,z).sum()-y@z+.5*(penalty@penalty)), X.T@(p-y)+penalty
    result=minimize(objective,np.zeros(8),jac=True,method='L-BFGS-B',options={'maxiter':500})
    if not result.success:raise RuntimeError(str(result.message))
    payload=dict(features=names,weights=result.x.tolist(),L2=1.,bias_penalized=False,
                 training_episodes=len(train),training_labels=len(y),positive_labels=int(y.sum()),
                 training_profiles=['boulware2025','linear2025'],hidden_utility_labels=False,
                 trained_on_stages=['train'],trained_scenario_seeds=sorted({r['job']['scenario_seed'] for r in train}))
    payload['training_record_hash']=hashlib.sha256(json.dumps(
        [dict(job=r['job'], records=r['training_records']) for r in train],sort_keys=True).encode()).hexdigest()
    payload['model_id']=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    path=OUT/'acceptance_model.json'
    if path.exists():assert json.loads(path.read_text())==payload,'Never overwrite fitted weights'
    else:path.write_text(json.dumps(payload,indent=2))
    return payload


def calibration_audit(rows,model):
    import math
    output={}
    for stage in ['train','calibration_dev']:
        records=[x for r in rows if r['job']['stage']==stage for x in r['training_records']]
        losses=[]
        for r in records:
            z=sum(w*x for w,x in zip(model['weights'],r['features'],strict=True))
            p=1/(1+math.exp(-max(-40,min(40,z))))
            losses.append((p-float(r['accepted']))**2)
        output[stage]=dict(labels=len(records),positive_labels=sum(r['accepted'] for r in records),
                           brier=statistics.mean(losses))
    (OUT/'calibration_audit.json').write_text(json.dumps(output,indent=2))


def publish(stage,rows,**extra):
    grouped=defaultdict(list)
    for r in rows:grouped[r['job']['stage']+'/'+r['variant']].append(r)
    groups={}
    for k,rr in grouped.items():
        valid=[r for r in rr if not r.get('has_error')]
        groups[k]=dict(completed=len(rr),valid=len(valid),
                       mean=statistics.mean(r['center_utility'] for r in valid) if valid else None)
    status=dict(stage=stage,completed=len(rows),expected=452,pid=os.getpid(),
                updated_utc=datetime.now(timezone.utc).isoformat(),groups=groups,**extra)
    tmp=OUT/'status.tmp';tmp.write_text(json.dumps(status,indent=2,ensure_ascii=False));tmp.replace(OUT/'status.json')
    lines=['# ANL 训练集拟合与冻结迁移', '',
      '独立新版本：先拟合公开响应模型，再在训练场景选择 planner 参数。无 LLM 微调；有离线训练成本。'
      '不向策略或拟合器提供对手隐藏效用。对手效用仅保留在 evaluator 的事后诊断中。', '',
      '训练采集 32 局；独立校准开发 16 局；planner 训练搜索 96 局；策略开发 56 局；最终测试 252 局。'
      '训练使用 Boulware/Linear；Conceder 从本轮拟合、调参、开发中排除，仅在最终测试出现。'
      'Conceder 在本项目前序实验已被观察，不称为从未见过的对手。', '',
      '所有受控 BPG 方法共用 v2 的停止交易、候选空间、有限状态规划；均关闭不一致的信息增益项。'
      '对照包括静态未训练、收缩未训练、只拟合预测、只调 planner、二者结合、Boulware、RUFL 兼容版。', '',
      '模型固定 L2=1；planner 只搜索 4 个预声明组合。参数只按训练收益选择；开发集仅检查冻结版本，'
      '不依据最终测试选择方案。七个方法全部报告，负结果不删。', '',
      f'状态 `{stage}`，完成 {len(rows)}/452；UTC {status["updated_utc"]}。', '',
      '| 阶段/方法 | 有效/结束 | Center utility |','|---|---:|---:|']
    for k,v in groups.items():
        mean='—' if v['mean'] is None else f'{v["mean"]:.4f}'
        lines.append(f'| {k} | {v["valid"]}/{v["completed"]} | {mean} |')
    lines+=['','最终测试共 12 个新生成场景，每场景三个对手组合；只能支持有限的场景/对手迁移结论。'
             'Boulware/RUFL 是默认公开 baseline，未获得同等调参预算；不能宣称训练资源完全公平。']
    if extra:lines+=['',json.dumps(extra,ensure_ascii=False)]
    REPORT.write_text('\n'.join(lines)+'\n')


def final_comparison(rows):
    import numpy as np
    test=[r for r in rows if r['job']['stage']=='test']
    assert len(test)==252 and not any(r.get('has_error') for r in test)
    key=lambda r:(r['job']['scenario'],r['job']['scenario_seed'],r['job']['profile'])
    indexed={(key(r),r['variant']):r for r in test}
    contrasts=[('calibrated_default','shrink_default'),('static_tuned','static_default'),
               ('calibrated_tuned','static_tuned'),('calibrated_tuned','calibrated_default'),
               ('calibrated_tuned','boulware2025'),('calibrated_tuned','rufl2025')]
    rng=np.random.default_rng(20261204);output={}
    for a,b in contrasts:
        cluster=defaultdict(list);profiles=defaultdict(list)
        for (case,arm),r in indexed.items():
            if arm!=a:continue
            ref=indexed[(case,b)];assert r['edge_types']==ref['edge_types']
            delta=r['center_utility']-ref['center_utility']
            cluster[case[:2]].append(delta);profiles[case[2]].append(delta)
        strata=[np.array([statistics.mean(v) for (f,_),v in cluster.items() if f==family])
                for family in ['generated','generated_max']]
        draws=sum(rng.choice(v,size=(10000,len(v))).mean(axis=1) for v in strata)/2
        output[a+'__minus__'+b]=dict(mean_delta=statistics.mean(statistics.mean(v) for v in cluster.values()),
            exploratory_ci95=np.quantile(draws,[.025,.975]).tolist(),clusters=len(cluster),
            by_profile={k:statistics.mean(v) for k,v in profiles.items()})
    (OUT/'test_comparison.json').write_text(json.dumps(output,indent=2))
    with REPORT.open('a') as f:
        f.write('\n## 完整测试集的配对比较\n\n| 比较 | 平均差 | 探索性 95% 区间 |\n|---|---:|---|\n')
        for name,r in output.items():
            lo,hi=r['exploratory_ci95'];f.write(f'| {name} | {r["mean_delta"]:+.4f} | [{lo:.4f}, {hi:.4f}] |\n')
        f.write('\n区间按场景聚类、效用家族分层；未做多重比较校正。对手分组差值见 test_comparison.json。\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker');parser.add_argument('--output');args=parser.parse_args()
    if args.worker:
        Path(args.output).write_text(json.dumps(worker(json.loads(args.worker)),ensure_ascii=False));return
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sources=dict(json.loads((ROOT/'runs/anl_continuation_20261104/manifest.json').read_text())['sources'])
    for p in [Path(__file__),ROOT/'framework/anl_fitted_20261104.py',ROOT/'tests/test_anl_fitted_20261104.py']:
        sources[str(p.resolve())]=hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=dict(sources=sources,jobs={s:jobs(s) for s in ['train','calibration_dev','tune','policy_dev','test']},
        planner_grid=GRID,fit_L2=1.,training_only_exploration_probability=.5,
        no_hidden_utility_training=True,select_on='tune only',
        new_vs_prior='v2 core, IG=0 for all controlled BPG arms; public response logistic model; optional planner tuning')
    p=OUT/'manifest.json'
    if p.exists():assert json.loads(p.read_text())==manifest
    else:p.write_text(json.dumps(manifest,indent=2))
    freeze('anl_fitted_v3_source',sources,manifest)
    rows=[]
    def run(stage):
        for i,j in enumerate(jobs(stage)):
            for f,h in sources.items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
            dest=OUT/f'{stage}_{i:03d}.json';publish(stage,rows,active=j)
            if not dest.exists():
                with dest.with_suffix('.log').open('w') as log:
                    try:
                        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR='/tmp/anl2025-mpl')
                        subprocess.run([sys.executable,str(Path(__file__)),'--worker',json.dumps(j),'--output',str(dest)],
                            cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=240,check=True)
                    except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
                        dest.write_text(json.dumps(dict(job=j,variant=j['arm'],has_error=True,run_error=str(exc))))
            r=json.loads(dest.read_text());assert r['job']==j;rows.append(r)
            if r.get('has_error'):raise RuntimeError(f'Execution failure retained: {dest}')
    try:
        run('train');model=fit_acceptance(rows)
        artifact=OUT/'acceptance_model.json';model_sources=dict(sources)
        model_sources[str(artifact.resolve())]=hashlib.sha256(artifact.read_bytes()).hexdigest()
        freeze('anl_fitted_v3_acceptance',model_sources,dict(parent='anl_fitted_v3_source',model_id=model['model_id']))
        sources.update(model_sources)
        run('calibration_dev');calibration_audit(rows,model)
        run('tune')
        selection={}
        for kind in ['static','calibrated']:
            means=[statistics.mean(r['center_utility'] for r in rows if r['job']['stage']=='tune'
                                   and r['variant']==f'{kind}_grid{i}') for i in range(4)]
            best=max(range(4),key=lambda i:means[i])
            selection[kind]=dict(params=GRID[best],means=means,selected_on='training_tune_only')
        p=OUT/'planner_selection.json'
        if p.exists():assert json.loads(p.read_text())==selection
        else:p.write_text(json.dumps(selection,indent=2))
        sources[str(p.resolve())]=hashlib.sha256(p.read_bytes()).hexdigest()
        freeze('anl_fitted_v3_final',sources,dict(parent='anl_fitted_v3_acceptance',selection=selection,test_not_started=True))
        run('policy_dev');run('test');publish('complete',rows);final_comparison(rows)
    except BaseException as exc:
        publish('needs_attention',rows,error=str(exc));raise


if __name__=='__main__':main()

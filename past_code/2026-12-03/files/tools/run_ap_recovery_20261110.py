"""Second bounded follow-up: response probabilities x recoverable actions.

12 smoke + 168 development + 252 confirmation = 432 episodes maximum.
This does not alter or rerun the completed November 9/10 studies.
"""
import argparse
from collections import defaultdict
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import traceback
import run_ap_iterative_20261109 as run
from bpg_version_archive_20261104 import freeze

ROOT=run.ROOT
OUT=ROOT/'runs/ap_recovery_20261110'
REPORT=ROOT/'docs/shared/2026-11-10_BPG响应概率与恢复候选_流水线_CN.md'
ARMS=['og','r1_dynamics','combined_repair','smooth_response','recovery_bank','smooth_recovery']
CANDIDATES=ARMS[3:]
BLOCKS=['unseen_seller','primary']
original_make_job=run.make_job


def make_job(*args,**kwargs):
    j=original_make_job(*args,**kwargs)
    j['argv'][1]=str(ROOT/'tools/agenticpay_recovery_repro_20261110.py')
    return j


def publish(stage,**extra):
    groups=run.legacy.groups([run.actual(j) for j in run.JOBS])
    status=dict(stage=stage,pid=os.getpid(),updated_beijing=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                groups=groups,maximum_episodes=432,**extra)
    run.save(OUT/'status.json',status)
    lines=['# BPG 后续流水线：响应概率与恢复候选','',
           f'状态：`{stage}`；北京时间 {status["updated_beijing"]}。','',
           '## 已完成实验的结论','',
           '前一轮516局已结束。Llama组合修正版41.99、动态父版41.15、OG 50.34；组合版−父版+0.84的区间跨零。'
           'Qwen组合版76.16、动态父版77.05、OG 74.97。没有证明修复成功，不自动替换主版本。','',
           '## 下一轮的两个可检验假设','',
           '1. 响应估计存在边界失配：精确接受失败后的报价漂移只用于完全相同的报价；略低报价会回到原让步模型。'
           '同时只更新精确接受概率，附近报价仍用旧离线表。检验用公开反馈局部收缩成交概率，并平滑近价报价漂移。','',
           '2. 候选集合在低报价循环中缺乏恢复选项：大部分日程低于或跟随当前ask。增加合法的高于当前ask的报价，'
           '来源仅为本局此前失败报价和当前belief分位数，持有两轮或到期，再由同一个评估器选择。'
           '增加候选不保证选择它，更不保证收益提高。','',
           '三个研究版本共用上一轮组合版的anchored belief、生成器、环境及交易协议。'
           'smooth_response只改评估器；recovery_bank只加候选；smooth_recovery同时修改。'
           '对照为上一轮组合版、动态版和公平OG。没有卖方模型名称分支，没有新增离线拟合。','',
           '## 固定协议','',
           'smoke：六方法各2个Llama任务，共12局。开发：六方法×14任务×Llama/Qwen，共168局，seed 202611121。'
           '研究候选按两个设置等权均值选一个并冻结；确认：选定版、上一轮组合版、OG，'
           '两设置各14任务×3seeds（202611122/123/124），共252局。总上限432局。','',
           '研究参数：最近6条公开响应；2个先验伪观测；成交概率核带宽为公开标价的10%；'
           '失败后报价漂移平滑带宽为标价的2%；恢复价格使用首次/最近失败报价与belief的50%/75%分位。'
           '不按结果改这些参数，不以确认结果重选版本。新种子不等于新任务或未见Llama盲测。','',
           '| 阶段/设置/版本 | 完成/计划 | BuyerScore | 正收益成交 | 无效记录 |','|---|---:|---:|---:|---:|']
    for name,g in groups.items():
        mean='—' if g['mean'] is None else f'{g["mean"]:.3f}'
        lines.append(f'| {name} | {g["completed"]}/{g["expected"]} | {mean} | {g["positive"]} | {g["invalid"]} |')
    f=OUT/'development_selection.json'
    if f.exists():
        d=json.loads(f.read_text());lines+=['','开发选择：`'+d['selected']+'`。','```json',json.dumps(d['development_means'],indent=2),'```']
    f=OUT/'final_analysis.json'
    if f.exists():
        d=json.loads(f.read_text());lines+=['','## 冻结后的三种子结果','',
            '| 对比 | 差值 | 场景簇探索性95%区间 | Holm p（4项） |','|---|---:|---|---:|']
        for name,v in d['comparisons'].items():
            lo,hi=v['exploratory_ci95'];lines.append(f'| {name} | {v["mean_delta"]:+.3f} | [{lo:.3f},{hi:.3f}] | {v["holm_p_family4"]:.4f} |')
    lines+=['',f'原始输出、版本参数、选择理由、审计及恢复指针：`{OUT}`。',
            '所有版本源码/模型副本：`checkpoints/bpg_version_archive_20261104/recovery_20261110_*`。'
            '失败尝试独立保留；低收益不重跑；只终止自有服务，避开GPU4。', '',json.dumps(extra,ensure_ascii=False)]
    tmp=REPORT.with_suffix('.md.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(REPORT)


def prepare():
    run.OUT=OUT;run.REPORT=REPORT;run.make_job=make_job;run.publish=publish
    OUT.mkdir(parents=True,exist_ok=True)
    sources=dict(json.loads((ROOT/'runs/ap_llama_repair_20261110/manifest.json').read_text())['sources'])
    for p in [Path(__file__),ROOT/'framework/ap_recovery_20261110.py',ROOT/'tools/agenticpay_recovery_repro_20261110.py',ROOT/'tests/test_ap_recovery_20261110.py']:
        sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    run.MANIFEST=dict(sources=sources,maximum_episodes=432,smoke_seed=202611120,development_seed=202611121,
        confirmation_seeds=[202611122,202611123,202611124],blocks=BLOCKS,development_arms=ARMS,candidates=CANDIDATES,
        confirmation_arms='combined_repair,og,selected',selection='Complete equal-weight Qwen/Llama development mean among three research arms.',
        primary_analysis='selected minus combined_repair/OG x two blocks; 11 scenario clusters; Holm family4',
        caveat='Post-hoc mechanism development on observed tasks/model; fresh stochastic repetitions, not blind test.',
        no_new_fitting=True,no_reward_based_retries=True)
    run.immutable(OUT/'manifest.json',run.MANIFEST);run.check_sources()
    configs=[dict(id=a,baseline=a,parent=a,reason='Unchanged reference') for a in ARMS[:3]]
    for name,smooth,bank in [('smooth_response',True,False),('recovery_bank',False,True),('smooth_recovery',True,True)]:
        configs.append(dict(id=name,parent='combined_repair',smooth_response=smooth,recovery_bank=bank,
            reason='Isolate response scoring and recoverable candidate coverage; same anchored belief',
            constants=dict(evidence_band=.10,near_band=.02,pseudo_count=2,history_window=6,quantiles=[.5,.75])))
    for c in configs:
        p=OUT/'versions'/c['id']/'config.json';run.immutable(p,c)
        freeze('recovery_20261110_'+c['id'],{**sources,str(p):hashlib.sha256(p.read_bytes()).hexdigest()},
               dict(config=c,output_root=str(OUT),frozen_before_execution=True))


def select(jobs):
    import statistics
    pools=defaultdict(list)
    for j in jobs:
        run.audit(run.actual(j));pools[j['arm']].extend(r['summary']['buyer_score'] for r in run.rows(j))
    means={a:statistics.mean(v) for a,v in pools.items()}
    selected=max(CANDIDATES,key=lambda a:means[a])
    record=dict(selected=selected,development_means=means,selection_data='Complete development only; equal task counts in each block.',
                beats_parent=means[selected]>means['combined_repair'],beats_og=means[selected]>means['og'])
    run.immutable(OUT/'development_selection.json',record);run.event('selection',**record);return selected


def analyze(selected,jobs):
    contrasts={}
    for block in BLOCKS:
        indexed=defaultdict(dict)
        for j in jobs:
            if j['block']!=block:continue
            run.audit(run.actual(j))
            for r in run.rows(j):indexed[j['arm']][r['task'],j['seed']]=r
        for ref in ['combined_repair','og']:
            contrasts[block+'/'+selected+'_minus_'+ref]=run.scenario_comparison(indexed[selected],indexed[ref])
    pmax=0.
    for i,name in enumerate(sorted(contrasts,key=lambda k:contrasts[k]['exact_sign_flip_p'])):
        pmax=max(pmax,min(1.,(4-i)*contrasts[name]['exact_sign_flip_p']));contrasts[name]['holm_p_family4']=pmax
    run.save(OUT/'final_analysis.json',dict(selected=selected,comparisons=contrasts,no_confirmation_selection=True))


def main(prepare_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare()
    if prepare_only:publish('prepared');return
    def stop(*_):raise KeyboardInterrupt('Supervisor received termination signal')
    signal.signal(signal.SIGTERM,stop)
    try:
        run.stage('smoke',ARMS,[202611120],['unseen_seller'],smoke=True)
        jobs=run.stage('development',ARMS,[202611121],BLOCKS)
        selected=select(jobs)
        run.immutable(OUT/'final_freeze.json',dict(selected=selected,confirmation_not_read=True,
            config=json.loads((OUT/'versions'/selected/'config.json').read_text())))
        final=run.stage('confirmation',['combined_repair','og',selected],run.MANIFEST['confirmation_seeds'],BLOCKS)
        run.check_sources();analyze(selected,final);publish('complete',selected=selected)
    except BaseException:
        publish('needs_attention',error=traceback.format_exc());raise
    finally:run.cleanup()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');main(p.parse_args().prepare_only)

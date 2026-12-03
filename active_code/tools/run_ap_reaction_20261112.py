"""Bounded counterfactual test of concession caps and public repricing prediction.

All arms share the same responder and narrator. A seeded request cache enforces
identical responses to identical requests; duplicate-OG smoke must reproduce.
Prior-only and online-update controls separate information and planning effects.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback
from zoneinfo import ZoneInfo

import run_ap_public_portfolio_20261110 as engine
from run_ap_og_anchor_20261111_r1 import decision_rows
from bpg_version_archive_20261104 import freeze
from run_llama_os_control_20261107 import scenario_comparison

ROOT=engine.ROOT
OUT=ROOT/'runs/ap_reaction_20261112'
REPORT=ROOT/'docs/shared/2026-11-12_BPG_受限让步与改价预测_实时报告_CN.md'
PRIOR=ROOT/'configs/wrapup_focus_20261102/artifacts'
SPECS=[dict(id='og',kind='og'),dict(id='og_repeat',kind='og'),
       dict(id='og_intercept',kind='adaptive',update=True,repair='intercept'),
       dict(id='prior_full',kind='adaptive',update=True,repair='none',prior='historical',prior_dir=str(PRIOR)),
       dict(id='prior_bounded',kind='adaptive',update=True,repair='bounded',prior='historical',prior_dir=str(PRIOR)),
       dict(id='prior_bounded_intercept',kind='adaptive',update=True,repair='bounded_intercept',prior='historical',prior_dir=str(PRIOR))]
MAIN_ARMS=[c['id'] for c in SPECS if c['id']!='og_repeat']
ORIGINAL_JOB=engine.job


def job(phase,arm,seed,block='primary',smoke=False):
    j=ORIGINAL_JOB(phase,arm,seed,block,smoke)
    j['argv'][1]=str(ROOT/'tools/agenticpay_reaction_repro_20261112.py')
    j['argv'][j['argv'].index('--buyer-impl')+1]='bpg'
    j['env'].pop('AP_PUBLIC_CONFIG',None)
    j['env'].update(AP_ADAPTIVE_CONFIG=str(OUT/'versions'/arm/'config.json'),
                    AP_RESPONSE_CACHE=str(OUT/'response_cache'),
                    AP_CACHE_AUDIT=str(Path(j['out'])/'cache_audit.jsonl'),
                    BPG_AP_DECISIONS=str(Path(j['out'])/'decisions.jsonl'))
    return j


def prepare():
    old=json.loads((ROOT/'runs/ap_public_portfolio_20261110/manifest.json').read_text())
    sources=dict(old['sources'])
    for p,h in sources.items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    extras=[Path(__file__),ROOT/'tools/agenticpay_reaction_repro_20261112.py',
            ROOT/'framework/ap_belief_adaptive_20261111.py',ROOT/'framework/ap_request_cache_20261111.py',
            ROOT/'framework/ap_og_residual_20261111_r1.py',ROOT/'tests/test_ap_belief_adaptive_20261111.py',
            ROOT/'tools/run_ap_og_anchor_20261111_r1.py',
            ROOT/'framework/ap_reaction_repair_20261112.py',ROOT/'tests/test_ap_reaction_repair_20261112.py']
    sources.update({str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in extras})
    engine.MANIFEST=dict(sources=sources,versions=SPECS,max_episodes=640,
        development_seeds=[2026111221,2026111222],confirmation_seeds=[2026111223,2026111224,2026111225],
        gate='prior_bounded_intercept minus OG >= -1 in each seller setting, average gain >= 2; primary arm fixed in advance.',
        primary='prior_bounded_intercept versus OG on Qwen and Llama; Holm across two scenario-cluster tests.',
        confirmation_arms=['og','prior_bounded','prior_bounded_intercept','og_intercept'],
        cache='Campaign-local cache indexed by full request, model and seed; same responses for identical prefixes. No cross-seed pooling.',
        prior='Existing Qwen native-trace reservation/list-price histogram, excluding evaluated scenario; only histogram used, no response fit loaded into planner.',
        caveats=['Known tasks and seller models; not unseen-task/model evaluation.',
                 'Historical-prior arms use extra offline data; do not claim training-free or equal information to OG.',
                 'Cache means token totals are logical usage, not actual inference cost.',
                 'Matching a seller quote can be invalid; hidden current floors used only by official scoring, never buyer planning.',
                 'Previous negative campaigns remain preserved. Numerical likelihood and strategy choices are manual assumptions.'])
    engine.immutable(OUT/'manifest.json',engine.MANIFEST)
    for c in SPECS:engine.immutable(OUT/'versions'/c['id']/'config.json',c)
    freeze('reaction_repair_20261112_r0',sources,engine.MANIFEST);engine.check_sources()


def execute(j):
    engine.check_sources();dest=Path(j['out'])
    if (dest/'passed.json').exists():engine.audit(j);return
    if (dest/'tasks.jsonl').exists():raise RuntimeError('Incomplete attempt retained: '+str(dest))
    engine.service('Qwen3-14B',8041)
    if j['block']=='unseen_seller':engine.service('Meta-Llama-3.1-8B-Instruct',8042)
    dest.mkdir(parents=True,exist_ok=True)
    env={k:v for k,v in os.environ.items() if not k.startswith(('BPG_AP_','AP_RESEARCH_','AP_REFINEMENT_','AP_PUBLIC_','AP_ADAPTIVE_','AP_CACHE_','AP_RESPONSE_'))}
    env.update(j['env']);env.update(OPENAI_API_KEY='dummy',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (dest/'driver.log').open('w') as log:
        engine.ACTIVE=subprocess.Popen(j['argv'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        while engine.ACTIVE.poll() is None:
            publish('running',phase=j['phase'],arm=j['arm'],block=j['block'],seed=j['seed']);time.sleep(10)
        rc=engine.ACTIVE.returncode;engine.ACTIVE=None
    assert rc==0,'Runner failed: '+str(dest)
    result=engine.audit(j)
    records=decision_rows(dest/'decisions.jsonl');assert records
    for r in records:
        assert not r['oracle_used'] and 0<=r['decision']['price']<=r['pmax']+.011
        artifacts=r['decision']['offline_artifacts']
        if j['arm'].startswith('prior_'):
            from framework.bpg.agenticpay_paper import scenario_group
            expected=str(PRIOR/f'seller_model_heldout_{scenario_group(r["task"])}.json')
            assert artifacts==[expected]
        else:assert artifacts==[]
    engine.check_sources();engine.save(dest/'passed.json',result)


def publish(stage,**extra):
    groups=engine.legacy.groups(engine.JOBS);diag={}
    for j in engine.JOBS:
        key='/'.join([j['phase'],j['block'],j['arm']])
        d=diag.setdefault(key,dict(decisions=0,deviations=0,above_ask_offers=0,cache_hits=0,requests=0,agreed_nonpositive=0))
        for r in decision_rows(Path(j['out'])/'decisions.jsonl'):
            d['decisions']+=1;d['deviations']+=bool(r['decision'].get('deviated'))
            if r['decision']['action']=='OFFER':
                from framework.bpg.agenticpay_baselines import price
                asks=[price(h.get('content')) for h in r['public_history'] if h['role']=='seller']
                asks=[x for x in asks if x is not None]
                d['above_ask_offers']+=bool(asks and r['decision']['price']>asks[-1]+.011)
        for r in decision_rows(Path(j['out'])/'cache_audit.jsonl'):
            d['requests']+=1;d['cache_hits']+=bool(r['hit'])
        for r in engine.legacy.records(Path(j['out'])/'tasks.jsonl'):
            s=r.get('summary') or {};d['agreed_nonpositive']+=bool(s.get('success') and s.get('buyer_score',1)<=0)
    now=datetime.now(timezone.utc)
    s=dict(stage=stage,pid=os.getpid(),updated_utc=now.isoformat(),updated_cst=now.astimezone(ZoneInfo('Asia/Shanghai')).isoformat(),groups=groups,diagnostics=diag,**extra)
    engine.save(OUT/'status.json',s)
    lines=['# BPG：受限让步与卖方改价预测','',f'状态：{stage}；北京时间：{s["updated_cst"]}。','',
      '上一轮304局全部完成：历史prior在线版在Qwen上75.87 vs OG69.56，在Llama上26.12 vs OG55.86。静态prior分别75.32和28.11，未证明在线更新优势。',
      'Llama上prior在线版仅12/28成交，OG为21/28；两者均只有1局成交但非正分。主要待解决问题转为成交失败，而非单纯压低价格。',
      '轨迹显示部分卖方在买方接受后持续改价，旧模型仍将重复接受视为有希望成交。本轮保留旧完整版本作对照。','',
      '改动一：先观察两次可用反应；随后策略搜索的整条让步日程最多比OG提前5%预算，限制过早大幅让步。历史prior仍参与候选排序和有效成交判断。',
      '改动二：连续两次匹配报价却遭遇同方向、近似固定改价时，建立下一次报价对买方报价的局部反应假设，提出可能直接匹配下一口价的候选；与OG在共同后续策略下比较。预测不是成交保证。',
      '五组：OG、OG+改价预测、上一轮完整prior在线版、受限prior规划、受限prior规划+改价预测（预指定主版本）。相同语言生成器；没有针对模型名或任务名设置策略规则。',
      '历史prior来自旧训练数据，排除当前场景；有额外离线信息，不能声称training-free。OG+改价预测不读取训练文件。主版本和受限版的对照隔离改价预测贡献。','',
      '继续使用完整请求+seed缓存；重复OG必须轨迹一致。token记录为逻辑调用量，不是实际推理成本。',
      '先24局smoke，再14任务×2seeds×5方法×2卖方=280局开发。主版本在两设置各不低于OG超过1分、平均增益≥2才进入4方法×2卖方×14任务×3新seed确认。最高640局，未过门槛保留负结果并结束。',
      '这些任务和卖方已经见过，不声称未见泛化；训练数据和策略假设均披露，不按低分重跑。','',
      '| 阶段/设置/方法 | 完成/计划 | BuyerScore | 偏离OG/决策数 | 成交但非正分 |','|---|---:|---:|---:|---:|']
    for k,g in groups.items():
        score='—' if g['mean'] is None else f'{g["mean"]:.3f}';d=diag[k]
        lines.append(f'| {k} | {g["completed"]}/{g["expected"]} | {score} | {d["deviations"]}/{d["decisions"]} | {d["agreed_nonpositive"]} |')
    for name in ['gate','analysis','duplicate_og_checks']:
        p=OUT/(name+'.json')
        if p.exists():lines+=['','## '+name,'','```json',p.read_text(),'```']
    lines+=['',f'原始记录：{OUT}','',json.dumps(extra,ensure_ascii=False)]
    p=REPORT.with_suffix('.md.tmp');p.write_text('\n'.join(lines)+'\n');p.replace(REPORT)


def duplicate_check(block):
    phase='smoke_'+block
    first=OUT/phase/block/'og'/'2026111220'/'attempt_00'
    repeat=OUT/phase/block/'og_repeat'/'2026111220'/'attempt_00'
    keys=['role','agent','thread','round','n_history','price','make_deal','hist','output']
    for p in (first/'traces').glob('*.jsonl'):
        if p.name.endswith(('.usage.jsonl','.baseline.jsonl')):continue
        a=decision_rows(p);b=decision_rows(repeat/'traces'/p.name)
        assert [{k:r.get(k) for k in keys} for r in a]==[{k:r.get(k) for k in keys} for r in b], 'Repeated OG trajectories differ: '+str(p)
    hits=decision_rows(repeat/'cache_audit.jsonl');assert hits and all(r['hit'] for r in hits)
    path=OUT/'duplicate_og_checks.json';checks=json.loads(path.read_text()) if path.exists() else {}
    checks[block]=dict(identical=True,requests=len(hits),cache_hit_rate=1.)
    engine.save(path,checks)


def analyze(jobs):
    index=defaultdict(dict)
    for j in jobs:
        for r in engine.legacy.records(Path(j['out'])/'tasks.jsonl'):index[j['block'],j['arm']][r['task'],j['seed']]=r
    result={}
    for block in ['primary','unseen_seller']:
        for ref in ['og','prior_bounded','og_intercept']:
            result[block+'/'+ref]=scenario_comparison(index[block,'prior_bounded_intercept'],index[block,ref])
    pmax=0
    for i,k in enumerate(sorted([k for k in result if k.endswith('/og')],key=lambda k:result[k]['exact_sign_flip_p'])):
        pmax=max(pmax,min(1.,(2-i)*result[k]['exact_sign_flip_p']));result[k]['holm_p_two_og_tests']=pmax
    engine.save(OUT/'analysis.json',dict(comparisons=result,prior_information_advantage_disclosed=True,
       interception_contribution_requires_prior_bounded_comparison=True))


def main(prepare_only=False):
    engine.OUT=OUT;engine.REPORT=REPORT;engine.job=job;engine.execute=execute;engine.publish=publish
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare()
    if prepare_only:publish('prepared');return
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        for block in ['primary','unseen_seller']:
            engine.stage('smoke_'+block,['og','og_repeat',*MAIN_ARMS[1:]],[2026111220],block,smoke=True)
            duplicate_check(block)
        dev=[]
        for block in ['primary','unseen_seller']:
            dev+=engine.stage('development_'+block,MAIN_ARMS,engine.MANIFEST['development_seeds'],block)
        groups=engine.legacy.groups(dev);deltas={}
        for block in ['primary','unseen_seller']:
            prefix='development_'+block+'/'+block+'/'
            deltas[block]=groups[prefix+'prior_bounded_intercept']['mean']-groups[prefix+'og']['mean']
        passed=min(deltas.values())>=-1 and sum(deltas.values())/2>=2
        engine.immutable(OUT/'gate.json',dict(passes_gate=passed,development_deltas=deltas,primary_version='prior_bounded_intercept'))
        if not passed:publish('complete_negative_development');return
        confirm=[]
        for block in ['primary','unseen_seller']:
            confirm+=engine.stage('confirmation_'+block,engine.MANIFEST['confirmation_arms'],engine.MANIFEST['confirmation_seeds'],block)
        analyze(confirm);publish('complete')
    except BaseException:publish('needs_attention',error=traceback.format_exc());raise
    finally:engine.cleanup()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');main(p.parse_args().prepare_only)

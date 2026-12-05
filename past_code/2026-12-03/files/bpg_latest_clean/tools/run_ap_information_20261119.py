"""Frozen 2x2 information ablation, legacy bridge and actual-state diagnostics."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import traceback
from zoneinfo import ZoneInfo
import run_ap_reaction_20261112 as previous

engine=previous.engine
ROOT=previous.ROOT
OUT=ROOT/'runs/ap_information_ablation_20261119'
REPORT=ROOT/'docs/shared/2026-11-19_BPG信息来源消融与动作排名诊断_CN.md'
PRIOR=previous.PRIOR
SEEDS=[2026111901,2026111902,2026111903]
SMOKE_SEED=2026111900
SPECS=[dict(id='og',kind='og'),dict(id='og_repeat',kind='og')]
for source in ['uniform','prior']:
    for update in [False,True]:
        s=dict(id=source+('_online' if update else '_static'),kind='adaptive',update=update,bank='shared')
        if source=='prior':s.update(prior='historical',prior_dir=str(PRIOR))
        SPECS.append(s)
SPECS.append(dict(id='prior_native_online',kind='adaptive',update=True,bank='native',prior='historical',prior_dir=str(PRIOR)))
ARMS=[s['id'] for s in SPECS if s['id']!='og_repeat']


def job(phase,arm,seed,block='primary',smoke=False):
    j=previous.job(phase,arm,seed,block,smoke)
    j['argv'][1]=str(ROOT/'tools/agenticpay_information_repro_20261119.py')
    j['env']['AP_ADAPTIVE_CONFIG']=str(OUT/'versions'/arm/'config.json')
    return j


def prepare():
    old=json.loads((ROOT/'runs/ap_bounded_confirmation_20261112/manifest.json').read_text())
    sources=dict(old['sources'])
    for p,h in sources.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    extras=[Path(__file__),ROOT/'framework/ap_information_ablation_20261119.py',
       ROOT/'tools/agenticpay_information_repro_20261119.py',ROOT/'tests/test_ap_information_ablation_20261119.py',
       ROOT/'tools/diagnose_ap_actions_20261119.py',ROOT/'framework/ap_counterfactual_20261119.py']
    sources.update({str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in extras})
    engine.MANIFEST=dict(sources=sources,versions=SPECS,seeds=SEEDS,smoke_seed=SMOKE_SEED,
        formal_episodes=504,smoke_episodes=28,created_cst=datetime(2026,11,19,tzinfo=ZoneInfo('Asia/Shanghai')).isoformat(),
        design='OG + 2x2 uniform/historical x static/online, shared public-only candidate construction; native historical-online bridge to unchanged previous bounded planner.',
        fixed='Two-response public observation gate; 5% budget acceleration cap; gain .25; narrator, exact agreement handshake, official tasks, scoring and services.',
        static='Disable BOTH cost/behavior posterior and empirical agreement-rate updates; observation gate still counts public responses.',
        proposal_control='Shared bank uses uniform-static quantiles. History-dependent last-offer inputs remain public. Thus equal state => identical proposals across four source arms.',
        bridge='Historical online native bank is required to separate candidate-bank control from the former bounded planner. Preserve all six arms.',
        primary='Uniform-online minus OG for each seller; Holm across 2 tests, 11 scenario clusters, 3 seeds per task.',
        secondary='Four factorial contrasts per seller (prior and online effects) plus native-vs-shared bridge; Holm across these 10 diagnostics. All remain development-exposed evidence.',
        decision_rule='No score gate or reward-based stopping. Run all 504 formal episodes after protocol and replay checks. Practical superiority requires >=3 BuyerScore, cluster CI lower>0 and primary Holm p<.05; otherwise report conditional/negative outcomes.',
        no_new_training=True,historical_prior_is_extra_offline_supervision=True,
        nofit_arms=['uniform_static','uniform_online'],
        known_tasks_and_sellers=True,
        diagnostic='6 development states selected from old OG traces by fixed rules, 3 categories x 2 sellers; up to 4 first actions x 3 rollout seeds, unchanged real seller and official environment, all future buyers use OG. Replay prefix exactly; private limits scoring/diagnostic labels only.',
        budget='532 main episodes including duplicate smoke; <=72 diagnostic branches plus <=6 exact prefix replay checks; no hidden test tuning.',
        hardware='Idle GPUs only, never GPU4; two owned local services, at most four task processes; TMPDIR on work5; all services stopped at completion.')
    engine.immutable(OUT/'manifest.json',engine.MANIFEST)
    for s in SPECS:engine.immutable(OUT/'versions'/s['id']/'config.json',s)
    previous.freeze('information_ablation_20261119_r1',sources,engine.MANIFEST)
    engine.check_sources()


def publish(stage,**extra):
    groups=engine.legacy.groups(engine.JOBS)
    now=datetime.now(timezone.utc)
    status=dict(stage=stage,pid=os.getpid(),updated_cst=now.astimezone(ZoneInfo('Asia/Shanghai')).isoformat(),
        completed=sum(g['completed'] for g in groups.values()),planned=532,groups=groups,**extra)
    engine.save(OUT/'status.json',status)
    lines=['# BPG：信息来源消融与固定状态动作排名诊断', '',
      f'北京时间：{status["updated_cst"]}；状态：{stage}；主实验完成 {status["completed"]}/532（含 28 局协议检查）。','',
      '目标：BPG 是研究主体；检验它能否凭借对卖方的理解，在强 OG 上取得可重复的优势。保留全部负结果，不通过换口径宣称获胜。','',
      '## 已有免提前训练结果','',
      '11/10 public_mean 三 seed：Qwen 80.578 vs OG 72.154，+8.424，CI [-1.355,20.287]、Holm p=.111；Llama 22.916 vs 59.588，-36.672，CI [-52.996,-14.129]、p=.031。不能宣称免训练版已有跨卖方优势。',
      '11/12 旧受限版使用历史底价 prior：Qwen +0.989、Llama +1.546，均不显著，不能把它叫作免训练。','',
      '## 这次如何隔离信息来源','',
      '主消融：OG；均匀静态、均匀在线、历史静态、历史在线四个 BPG。前两种 BPG 不读取离线拟合文件。历史组读取旧 Qwen 轨迹的留场景底价分布，不新训练，但仍有额外监督。',
      '同一公开状态下四组候选完全相同：候选构造的底价分位数固定取均匀静态参考分布；只有评分使用待消融的 belief。先观察两次反馈、5% 加速上限、0.25 预测收益门槛不变。静态组同时关闭 posterior 和确认率更新，不能因为 observations=0 而永远退回 OG。',
      '额外 native historical-online 桥接组使用旧候选构造，已做函数级逐状态等价测试；它用于判断“固定候选”本身是否改变效果，不能与主消融混称同一版本。',
      '两卖方×14任务×3seed×6方法=504正式局；另28局协议检查。任务与卖方已被开发过程观察，不声称盲测。所有 seed 预先固定，不按低分重跑。','',
      '## 固定状态诊断','',
      '从历史开发 OG 轨迹按预先规则各选正常拒绝、接受后涨价、低价风险三个状态，每种卖方各一个。固定候选首动作，所有后续买方动作采用同一 OG；四种 belief 评估同一候选。用独立官方环境进程重放完全相同的历史前缀，再采样真实卖方续局，比较预测与实际排名。',
      '隐藏底价只在选取诊断分层和官方最终评分中使用，不给决策器。该诊断是机制案例集；不等同于总体胜率，也不把数值模拟当真实反事实。','',
      '## 进度（未齐的格子不可比较）','',
      '| 阶段/卖方/方法 | 完成/计划 | BuyerScore | 成交 | 正分 | 错误 |','|---|---:|---:|---:|---:|---:|']
    for k,g in groups.items():
        score='—' if g['mean'] is None else f'{g["mean"]:.3f}'
        lines.append(f'| {k} | {g["completed"]}/{g["expected"]} | {score} | {g["agreed"]} | {g["positive"]} | {g["invalid"]} |')
    for label,path in [('正式统计',OUT/'analysis.json'),('固定状态诊断',OUT/'diagnostics'/'analysis.json')]:
        if path.exists():lines+=['','## '+label,'','```json',path.read_text(),'```']
    lines+=['','## 实现与原始证据','',
      f'- Planner：{ROOT}/framework/ap_information_ablation_20261119.py',
      f'- 控制器：{Path(__file__).resolve()}',f'- 全部结果与 hash：{OUT}',
      f'- 反事实诊断：{ROOT}/tools/diagnose_ap_actions_20261119.py','',json.dumps(extra,ensure_ascii=False)]
    tmp=REPORT.with_suffix('.md.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(REPORT)


def duplicate_check(block):
    phase='smoke_'+block
    first=OUT/phase/block/'og'/str(SMOKE_SEED)/'attempt_00'
    repeat=OUT/phase/block/'og_repeat'/str(SMOKE_SEED)/'attempt_00'
    keys=['role','agent','thread','round','n_history','price','make_deal','hist','output']
    for p in (first/'traces').glob('*.jsonl'):
        if p.name.endswith(('.usage.jsonl','.baseline.jsonl')):continue
        a=previous.decision_rows(p);b=previous.decision_rows(repeat/'traces'/p.name)
        assert [{k:r.get(k) for k in keys} for r in a]==[{k:r.get(k) for k in keys} for r in b]
    hits=previous.decision_rows(repeat/'cache_audit.jsonl');assert hits and all(r['hit'] for r in hits)
    path=OUT/'duplicate_checks.json';result=json.loads(path.read_text()) if path.exists() else {}
    result[block]=dict(identical=True,requests=len(hits));engine.save(path,result)


def holm(comparisons,keys):
    running=0.
    for i,k in enumerate(sorted(keys,key=lambda k:comparisons[k]['exact_sign_flip_p'])):
        running=max(running,min(1.,(len(keys)-i)*comparisons[k]['exact_sign_flip_p']))
        comparisons[k]['holm_p']=running


def analyze():
    idx=defaultdict(dict)
    for j in engine.JOBS:
        if j['phase']!='formal':continue
        for r in engine.legacy.records(Path(j['out'])/'tasks.jsonl'):
            key=(r['task'],j['seed']);assert key not in idx[j['block'],j['arm']]
            idx[j['block'],j['arm']][key]=r
    comparisons={};primary=[];secondary=[]
    contrasts=[('uniform_online','og'),('uniform_online','uniform_static'),
      ('prior_online','prior_static'),('prior_static','uniform_static'),
      ('prior_online','uniform_online'),('prior_native_online','prior_online')]
    for block in ['primary','unseen_seller']:
        for a,b in contrasts:
            key=f'{block}/{a}-vs-{b}'
            comparisons[key]=previous.scenario_comparison(idx[block,a],idx[block,b])
            (primary if b=='og' else secondary).append(key)
    holm(comparisons,primary);holm(comparisons,secondary)
    engine.save(OUT/'analysis.json',dict(comparisons=comparisons,
        substantial_nofit_advantage={k:comparisons[k]['mean_delta']>=3 and comparisons[k]['exploratory_ci95'][0]>0 and comparisons[k]['holm_p']<.05 for k in primary},
        primary_holm_family=primary,secondary_holm_family=secondary,development_exposed=True))


def main(prepare_only=False):
    previous.OUT=engine.OUT=OUT;previous.REPORT=engine.REPORT=REPORT
    previous.publish=engine.publish=publish;engine.job=job;engine.execute=previous.execute
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare()
    if prepare_only:publish('prepared');return
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        for block in ['primary','unseen_seller']:
            engine.stage('smoke_'+block,[s['id'] for s in SPECS],[SMOKE_SEED],block,smoke=True)
            duplicate_check(block)
        # Diagnostics run sequentially between batches and use the same owned services.
        publish('fixed_state_diagnostics')
        with (OUT/'diagnostics_driver.log').open('a') as log:
            engine.ACTIVE=subprocess.Popen([engine.PY,str(ROOT/'tools/diagnose_ap_actions_20261119.py'),'--execute'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            import time
            while engine.ACTIVE.poll() is None:
                publish('fixed_state_diagnostics');time.sleep(10)
            assert engine.ACTIVE.returncode==0,'Diagnostic stopped; inspect preserved outputs'
            engine.ACTIVE=None
        for seed in SEEDS:
            for block in ['primary','unseen_seller']:
                # stage filenames must remain unique on each seed.
                jobs=[job('formal',a,seed,block) for a in ARMS]
                engine.immutable(OUT/f'formal_{block}_{seed}_jobs.json',jobs);engine.JOBS.extend(jobs)
                for j in jobs:engine.execute(j)
        analyze();publish('complete')
    except BaseException:publish('needs_attention',error=traceback.format_exc());raise
    finally:engine.cleanup()

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true')
    main(parser.parse_args().prepare_only)

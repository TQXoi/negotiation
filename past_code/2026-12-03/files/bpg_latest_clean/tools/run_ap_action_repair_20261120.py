"""Finite repair/experiment/report pipeline, with immutable versions and a holdout gate."""
import argparse
from collections import defaultdict
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import traceback
import urllib.request
from zoneinfo import ZoneInfo
import run_ap_reaction_20261112 as prev
import run_ap_information_20261119 as information
import diagnose_ap_actions_20261119 as diagnostic

engine=prev.engine
ROOT=engine.ROOT
OUT=ROOT/'runs/ap_action_repair_20261120'
REPORT=ROOT/'docs/shared/2026-11-20_BPG动作修复与响应预测_流水线实时报告_CN.md'
SPECS=[dict(id='og',kind='og'),dict(id='og_repeat',kind='og'),dict(id='legacy_online',kind='legacy'),
       dict(id='r1_semantic_online',kind='semantic',update=True,min_gain=.25),
       dict(id='r1_semantic_static',kind='semantic',update=False,min_gain=.25),
       dict(id='r2_response_online',kind='response',update=True,min_gain=1.,probability_gate=.75),
       dict(id='r2_response_static',kind='response',update=False,min_gain=1.,probability_gate=.75)]
ARMS=[c['id'] for c in SPECS if c['id']!='og_repeat']
SMOKE=2026112000
DEV=[2026112021,2026112022]
CONFIRM=[2026112023,2026112024,2026112025]
GPU=None
CURRENT={}
START=time.monotonic()


def job(phase,arm,seed,block='primary',smoke=False):
    j=prev.job(phase,arm,seed,block,smoke)
    j['argv'][1]=str(ROOT/'tools/agenticpay_action_repair_repro_20261120.py')
    j['argv'][j['argv'].index('--workers')+1]='2'
    j['env']['AP_ADAPTIVE_CONFIG']=str(OUT/'versions'/arm/'config.json')
    return j


def prepare():
    old=json.loads((ROOT/'runs/ap_information_ablation_20261119/manifest.json').read_text())
    sources=dict(old['sources'])
    for p,h in sources.items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
    extras=[Path(__file__),ROOT/'framework/ap_action_repair_20261120.py',
       ROOT/'tools/agenticpay_action_repair_repro_20261120.py',ROOT/'tests/test_ap_action_repair_20261120.py',
       ROOT/'tests/test_ap_action_repair_runner_20261120.py']
    sources.update({str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in extras})
    engine.MANIFEST=dict(sources=sources,versions=SPECS,smoke_seed=SMOKE,development_seeds=DEV,confirmation_seeds=CONFIRM,
        max_main_episodes=700,smoke_episodes=28,development_episodes=336,max_confirmation_episodes=336,
        max_diagnostic_branches=108,diagnostic_seeds=[2026112011,2026112012,2026112013],
        goal='Stable cross-seller advantage for BPG, assessed rather than assumed.',
        r1='Expose exact OFFER/ACCEPT candidates; same OG numerical continuation; current-episode cost/response belief unchanged.',
        r2='Current-episode posterior over affine response slope/drift with point-mass agreement vs heavy-tailed counteroffers. Add explicit fixed-point OFFER candidates; common OG continuation; posterior response-model gate.',
        r2_caveat='Cost beliefs and response likelihood are manual approximations. The probability gate averages cost before response hypotheses; it is NOT a calibrated full posterior confidence or a performance guarantee.',
        factorial='Each repair has a static-information control; legacy_online is the previous uniform online bounded planner. No historical artifacts in any arm.',
        selection='After all 336 development episodes, choose only among r1_semantic_online and r2_response_online. Require nonnegative paired mean in BOTH seller settings and average gain >=2. Rank by minimum seller delta, then average. If neither passes, preserve negative result and stop; no confirmatory peeking.',
        primary='Selected BPG minus OG separately for Qwen and Llama, Holm across two scenario-cluster sign-flip tests. Stable advantage requires each delta>=3, each cluster CI lower>0, each Holm p<.05, and each seed delta>0.',
        confirmation='Selected, matching static ablation, legacy_online and OG on three fresh seeds. No replacement after confirmation.',
        diagnostics='Same six public development prefixes, include all old actions plus any new r2 chosen actions, three fresh suffix seeds. Private floors used only by frozen state labels and official scoring. No private inputs to planner.',
        known_tasks_models=True,no_offline_training=True,no_reward_reruns=True,
        hardware='Only idle GPUs; never GPU4. If one 80GB GPU available, two owned BF16 services reserve .49/.30 of its capacity. At most 2 task workers; no root processes; stop own services on completion.',
        created_cst=(json.loads((OUT/'manifest.json').read_text())['created_cst'] if (OUT/'manifest.json').exists() else datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()))
    engine.immutable(OUT/'manifest.json',engine.MANIFEST)
    for c in SPECS:engine.immutable(OUT/'versions'/c['id']/'config.json',c)
    prev.freeze('action_repair_20261120_r0',sources,engine.MANIFEST)
    engine.check_sources()


def publish(stage,**extra):
    CURRENT.update(extra)
    groups=engine.legacy.groups(engine.JOBS)
    status=dict(stage=stage,pid=os.getpid(),updated_cst=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
      elapsed_seconds=round(time.monotonic()-START),completed=sum(g['completed'] for g in groups.values()),
      scheduled=sum(g['expected'] for g in groups.values()),max_main=700,groups=groups,current=dict(CURRENT))
    engine.save(OUT/'status.json',status)
    lines=['# BPG：动作修复—实验—总结流水线','',
      f'北京时间 {status["updated_cst"]}；状态 `{stage}`；本次进程运行 {status["elapsed_seconds"]/3600:.2f} 小时。',
      f'主实验已完成 {status["completed"]}/{status["scheduled"]} 个已排任务；主实验上限 700 局，诊断续局另计。','',
      '**目标是验证 BPG 能否稳定超过 OG，不预设获胜。免提前训练；不使用卖方模型名、task 名或隐藏底价调整策略。**','',
      '## 为什么修','',
      '11/19 主比较：免训练在线 BPG 相对 OG，Qwen −0.041，Llama −27.495；不能继续沿用此前小幅均值优势的结论。固定状态发现好动作存在，但候选到实际动作有转换缺口，长程评分也会误排序。','',
      '## 本轮版本','',
      '- OG：完全相同的 fair OG 动作、语言生成与确认协议。',
      '- legacy_online：11/19 的均匀 prior 在线受限 planner。',
      '- r1_semantic：直接比较最终 OFFER / ACCEPT，显式高于 ask 的报价不会在执行前被改成接受；所有数值续局统一用 OG。它同时改变动作粒度与续局，不能只归因于单个转换修复。',
      '- r2_response：基于当前对话的下一口价/确认事件更新斜率与改价幅度的离散 posterior，并从响应方程提出候选；比较共同 OG 续局后的价值，增加保守门槛。',
      '- r1 / r2 各有 static 对照，关闭 belief 更新以检验信息的作用。r2 更新也影响响应候选，不能将该对照解释为仅替换评估器。两版均没有读取离线拟合文件，但响应方程、网格、噪声及门槛是人工假设。',
      '- r2 的响应 posterior 与成本分布目前分开近似，不是已经校准的成交模型；模型门槛也不保证真实收益提升。','',
      '## 固定流程与判定','',
      '先 28 局协议检查（含重复 OG 缓存复现），然后六个公开开发状态的真实续局。开发阶段：6 方法 × 2 卖方 × 14 任务 × 2 seed = 336 局。',
      '两种在线修复中，只有同时在两卖方均值不退步、平均至少增加 2 分的版本才能进入确认；按较差卖方增益优先选一个。未达标就保留负结果并停止本轮，不反复试 seed。',
      '确认阶段：选定版、匹配 static、legacy、OG，14 任务 × 两卖方 × 三个新 seed，共 336 局。两设置都需增益≥3、聚类 CI 下界>0、两项 Holm p<.05，并且各 seed 同向，才称这套已见设置下的稳定优势。',
      '任务与卖方此前已开发可见；新 seed 不等于未见任务或未见模型。本轮上限 700 主实验局，另至多 108 条诊断续局。','',
      '## 完整进度','',
      '| 阶段/卖方/版本 | 完成/计划 | BuyerScore | 成交 | 正分 | 错误 |',
      '|---|---:|---:|---:|---:|---:|']
    for k,g in groups.items():
        score='—' if g['mean'] is None else f'{g["mean"]:.3f}'
        lines.append(f'| {k} | {g["completed"]}/{g["expected"]} | {score} | {g["agreed"]} | {g["positive"]} | {g["invalid"]} |')
    for name,label in [('diagnostics/status.json','诊断进度'),('diagnostics/ranking_audit.json','开发状态动作审计'),('selection.json','开发选择'),('analysis.json','独立确认结果')]:
        path=OUT/name
        if path.exists():lines += ['',f'## {label}','','```json',path.read_text(),'```']
    lines += ['','## 保存与复现','',f'- 代码：{ROOT}/framework/ap_action_repair_20261120.py',
      f'- 控制器：{Path(__file__).resolve()}',f'- 源码快照：{ROOT}/checkpoints/bpg_version_archive_20261104/action_repair_20261120_r0',
      f'- 原始结果：{OUT}','- 所有旧版本和负结果保留；未完成格子只表示进度，不用于宣称优势。',
      '- 本地实时报告随批次更新；在线站点仍为上次已发布的完成快照，不冒充实时监控。','',json.dumps(extra,ensure_ascii=False)]
    path=REPORT.with_suffix('.md.tmp');path.write_text('\n'.join(lines)+'\n');path.replace(REPORT)


def service(model,port):
    global GPU
    if any(m['port']==port and proc.poll() is None for proc,m in engine.SERVICES):return
    if GPU is None:
        raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
        available=[int(i) for i,m,total,u in (line.split(',') for line in raw.splitlines()) if int(i)!=4 and int(m)<1000 and int(total)>=80000 and int(u)<5]
        if not available:raise RuntimeError('No idle 80GB GPU; preserve results and resume later without stopping other users')
        GPU=available[0]
    with socket.socket() as sock:sock.bind(('127.0.0.1',port))
    # Both owned services fit within 79% of this initially idle 80GB device.
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(GPU),CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1',TMPDIR=str(ROOT.parent/'tmp_bpg20'))
    fraction='.49' if model=='Qwen3-14B' else '.30'
    argv=['/work5/qixint/venvs/vllm-cu124/bin/python','-m','vllm.entrypoints.openai.api_server',
      '--model',str(ROOT.parent/'models'/model),'--served-model-name',model,'--host','127.0.0.1','--port',str(port),
      '--tensor-parallel-size','1','--dtype','bfloat16','--max-model-len','40960','--gpu-memory-utilization',fraction,
      '--max-num-seqs','4','--enforce-eager','--disable-log-requests']
    with (OUT/f'server_{port}.log').open('a') as log:proc=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    meta=dict(pid=proc.pid,model=model,port=port,gpu=GPU,memory_fraction=fraction,argv=argv)
    engine.SERVICES.append((proc,meta));engine.save(OUT/'services.json',[m for _,m in engine.SERVICES])
    for _ in range(240):
        if proc.poll() is not None:raise RuntimeError('Owned model startup failed; see server log')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=3) as f:
                assert any(d['id']==model for d in json.load(f)['data'])
            return
        except Exception:publish('starting_model',service=meta);time.sleep(5)
    raise TimeoutError('Owned model startup timeout')


def diagnostic_manifest():
    from framework import ap_action_repair_20261120 as policy
    source=json.loads((ROOT/'runs/ap_information_ablation_20261119/diagnostics/manifest.json').read_text())
    states=[];audit=[]
    for oldstate in source['states']:
        s=dict(oldstate);s['candidates']=[dict(c) for c in oldstate['candidates']]
        s['predictions']={};choices={}
        for spec in SPECS:
            if spec['kind']=='og' or spec['kind']=='legacy':continue
            d=policy.choose(spec,s['public_history'],s['budget'],s['round'],s['horizon'],s['scale'])
            choices[spec['id']]=dict(action=d['action'],price=d['price'],policy=d['policy'],gain=d.get('predicted_gain',0.))
            if not any((c['action'],c['price'])==(d['action'],d['price']) for c in s['candidates']):
                s['candidates'].append(dict(name=spec['id']+'_selected',action=d['action'],price=d['price']))
        assert len(s['candidates'])<=6
        for spec in SPECS:
            if spec['kind'] not in ['semantic','response']:continue
            args=(s['candidates'],s['public_history'],s['budget'],s['round'],s['horizon'],s['scale'])
            if spec['kind']=='semantic':vals=policy.old.evaluate_actions(*args,None,spec['update'])
            else:vals,_=policy.response_values(*args,spec['update']);vals=vals.tolist()
            s['predictions'][spec['id']]=dict(values=vals,preferred_index=max(range(len(vals)),key=lambda i:vals[i]),offline_artifacts=[])
        s['actual_planner_choices']=choices;states.append(s)
        audit.append(dict(id=s['id'],choices=choices,candidates=s['candidates']))
    result=dict(states=states,missing_strata=source['missing_strata'],rollout_seeds=[2026112011,2026112012,2026112013],
      original_selection=source['selection'],purpose='Development diagnostic, not confirmation. Already observed prefixes with fresh suffix seeds.',
      max_branches=sum(len(s['candidates'])*3 for s in states))
    engine.immutable(OUT/'diagnostics/manifest.json',result)
    engine.save(OUT/'diagnostics/ranking_audit.json',dict(cases=audit,note='Actual full planner choices, not raw argmax; scores below are sampled full-environment OG continuations.'))
    return result


def run_diagnostics():
    manifest=diagnostic_manifest();diagnostic.OUT=OUT/'diagnostics'
    for state in manifest['states']:
        assert hashlib.sha256(Path(state['source_trace']).read_bytes()).hexdigest()==state['source_trace_sha256']
        diagnostic.run_branch(state,0,manifest['rollout_seeds'][0],True)
        for seed in manifest['rollout_seeds']:
            for i in range(len(state['candidates'])):
                engine.save(diagnostic.OUT/'status.json',dict(stage='running',state=state['id'],seed=seed,candidate=i))
                publish('diagnostics',state=state['id'],seed=seed,candidate=i)
                diagnostic.run_branch(state,i,seed)
        diagnostic.analyze(manifest)
    diagnostic.analyze(manifest)
    engine.save(diagnostic.OUT/'status.json',dict(stage='complete',states=len(manifest['states']),branches=manifest['max_branches']))


def select_version(means):
    candidates=['r1_semantic_online','r2_response_online'];entries={}
    for arm in candidates:
        deltas={b:means[b][arm]-means[b]['og'] for b in ['primary','unseen_seller']}
        mean=sum(deltas.values())/2
        entries[arm]=dict(deltas=deltas,average_delta=mean,passes=min(deltas.values())>=0 and mean>=2)
    allowed=[a for a in candidates if entries[a]['passes']]
    chosen=max(allowed,key=lambda a:(min(entries[a]['deltas'].values()),entries[a]['average_delta'])) if allowed else None
    return dict(selected=chosen,candidates=entries,confirmation_unread=True)


def stage(phase,arms,seeds,smoke=False):
    jj=[job(phase,a,s,b,smoke) for s in seeds for b in ['primary','unseen_seller'] for a in arms]
    engine.immutable(OUT/(phase+'_jobs.json'),jj);engine.JOBS.extend(jj)
    for j in jj:engine.execute(j)
    return jj


def analyze(selected,jobs):
    idx=defaultdict(dict)
    for j in jobs:
        for r in engine.legacy.records(Path(j['out'])/'tasks.jsonl'):
            key=(r['task'],j['seed']);assert key not in idx[j['block'],j['arm']]
            idx[j['block'],j['arm']][key]=r
    contrasts={}
    static=selected.replace('_online','_static')
    for block in ['primary','unseen_seller']:
        for ref in ['og','legacy_online',static]:
            contrasts[block+'/'+ref]=prev.scenario_comparison(idx[block,selected],idx[block,ref])
    keys=[b+'/og' for b in ['primary','unseen_seller']];information.holm(contrasts,keys)
    stable=all(contrasts[k]['mean_delta']>=3 and contrasts[k]['exploratory_ci95'][0]>0 and contrasts[k]['holm_p']<.05 for k in keys)
    seed_deltas={}
    for b in ['primary','unseen_seller']:
        seed_deltas[b]={str(s):sum(idx[b,selected][t,s]['summary']['buyer_score']-idx[b,'og'][t,s]['summary']['buyer_score'] for t,ss in idx[b,'og'] if ss==s)/14 for s in CONFIRM}
        stable &= all(x>0 for x in seed_deltas[b].values())
    engine.save(OUT/'analysis.json',dict(selected=selected,comparisons=contrasts,seed_deltas=seed_deltas,
       stable_advantage_on_known_settings=bool(stable),new_task_or_model_generalization=False,
       caveat='Selected on development. Secondary controls exploratory; private scores never enter deployed choice.'))


def main(prepare_only=False):
    prev.OUT=engine.OUT=information.OUT=OUT
    prev.REPORT=engine.REPORT=REPORT
    prev.publish=engine.publish=publish;engine.job=job;engine.execute=prev.execute;engine.service=service
    OUT.mkdir(parents=True,exist_ok=True);(ROOT.parent/'tmp_bpg20').mkdir(exist_ok=True)
    os.environ['TMPDIR']=str(ROOT.parent/'tmp_bpg20')
    lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare();diagnostic_manifest()
    if prepare_only:publish('prepared');return
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        # Smoke uses per-seller phase names for the old exact-cache checker.
        for block in ['primary','unseen_seller']:
            jobs=[job('smoke_'+block,s['id'],SMOKE,block,True) for s in SPECS]
            engine.immutable(OUT/f'smoke_{block}_jobs.json',jobs);engine.JOBS.extend(jobs)
            for j in jobs:engine.execute(j)
            old_seed=information.SMOKE_SEED;information.SMOKE_SEED=SMOKE
            try:information.duplicate_check(block)
            finally:information.SMOKE_SEED=old_seed
        run_diagnostics()
        dev=stage('development',ARMS,DEV)
        groups=engine.legacy.groups(dev)
        assert all(g['completed']==g['expected'] and not g['invalid'] for g in groups.values())
        means={b:{a:groups['development/'+b+'/'+a]['mean'] for a in ARMS} for b in ['primary','unseen_seller']}
        decision=select_version(means);decision['means']=means
        engine.immutable(OUT/'selection.json',decision)
        if decision['selected'] is None:
            publish('complete_negative_development',conclusion='Neither repaired online version passes the two-seller gate; retain all negative results and revise only in a new frozen campaign.')
            return
        selected=decision['selected'];static=selected.replace('_online','_static')
        confirm=stage('confirmation',['og','legacy_online',selected,static],CONFIRM)
        analyze(selected,confirm);publish('complete')
    except BaseException:publish('needs_attention',error=traceback.format_exc());raise
    finally:engine.cleanup()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--prepare-only',action='store_true');main(ap.parse_args().prepare_only)

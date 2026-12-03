"""Bounded AgenticPay development, then gated three-seed confirmation.

Never rerun low scores. Existing task templates are development-exposed; new
seeds are independent replications, not unseen tasks. All intermediate versions
are retained. New public-only planners never load fitted response artifacts.
"""
import argparse
from collections import defaultdict
import copy
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import time
import traceback
import urllib.request

import run_ap_research_20261103 as legacy
from run_wrapup_gaps_20261105 import audit
from run_llama_os_control_20261107 import scenario_comparison
from bpg_version_archive_20261104 import freeze

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/ap_public_portfolio_20261110'
REPORT=ROOT/'docs/shared/2026-11-10_AgenticPay_公开反应规划与OG对比_实时报告_CN.md'
PY=legacy.PY
JOBS=[];SERVICES=[];ACTIVE=None;MANIFEST=None
SPECS=[dict(id='og',kind='og'),dict(id='v1',kind='v1'),dict(id='fixed_low',kind='fixed_low'),
       dict(id='public_mean',kind='public',risk_weight=0.,low_opening=True),
       dict(id='public_cautious',kind='public',risk_weight=.35,low_opening=True)]

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));temp.replace(path)

def immutable(path,obj):
    if path.exists():assert json.loads(path.read_text())==obj,str(path)
    else:save(path,obj)

def check_sources():
    for p,h in MANIFEST['sources'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p

def publish(stage,**extra):
    groups=legacy.groups(JOBS)
    s=dict(stage=stage,pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),groups=groups,**extra)
    save(OUT/'status.json',s)
    lines=['# AgenticPay：公开反应规划与公平 OG 的有限实验','',f'状态：{stage}；更新时间：{s["updated_utc"]}。','',
      '目标是检验能否超过强固定策略，不能预设结果。使用官方未改动的一买多卖14任务、Qwen14B买方，保留全部版本与负结果。',
      '新版本不加载离线prior、卖方响应或reader。公开报价更新底价/让步率假设，比较少量完整计划；噪声与响应方程为声明的人工假设，不声称无先验。',
      '原OG、冻结v1及低开价固定日程均作对照。fixed_low用于分离开价变化与规划贡献，不冒充新BPG。所有版本共享公开上下文、原语言生成提示和精确成交确认。','',
      '开发：两个新seed，每版14任务；仅在两个开发seed合计比OG高至少3分时冻结一个新规划版本进入确认。',
      '确认：被选版本、OG、v1、fixed_low，在Qwen和Llama卖方上各14任务×3seeds；不按确认结果重选。最高486局（含10局smoke）。',
      '新seed不是新任务，Llama此前也已用于开发。独立重复和场景聚类置信区间不能替代真正未见任务测试。','',
      '| 阶段/设置/版本 | 有效/计划 | BuyerScore | 错误 | 买方tokens |','|---|---:|---:|---:|---:|']
    for k,g in groups.items():
        score='—' if g['mean'] is None else f'{g["mean"]:.3f}'
        lines.append(f'| {k} | {g["completed"]}/{g["expected"]} | {score} | {g["invalid"]} | {g["buyer_tokens"]} |')
    lines+=['','部分结果仅是运行进度，不用于宣称优势。','',f'原始记录与冻结计划：{OUT}','']
    for name in ['selection','analysis']:
        p=OUT/(name+'.json')
        if p.exists():lines+=['## '+name,'','```json',p.read_text(),'```','']
    if extra:lines+=['```json',json.dumps(extra,ensure_ascii=False,indent=2),'```']
    temp=REPORT.with_suffix('.md.tmp');temp.write_text('\n'.join(lines)+'\n');temp.replace(REPORT)

def prepare():
    global MANIFEST
    OUT.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),ROOT/'tools/agenticpay_public_portfolio_repro_20261110.py',
      ROOT/'framework/ap_public_portfolio_20261110.py',ROOT/'tests/test_ap_public_portfolio_20261110.py',
      ROOT/'framework/ap_research_20261103.py',ROOT/'framework/ap_refinement_20261104.py',
      ROOT/'tools/agenticpay_baseline_repro.py',ROOT/'tools/agenticpay_paper_repro.py',
      ROOT/'tools/run_ap_research_20261103.py',ROOT/'tools/run_wrapup_gaps_20261105.py',
      ROOT/'tools/run_llama_os_control_20261107.py',ROOT/'configs/wrapup_focus_20261102/commands.json',
      *sorted((ROOT/'framework/bpg').glob('*.py')),
      *sorted((ROOT/'configs/wrapup_focus_20261102/artifacts').glob('*.json')),
      *sorted((ROOT/'runs/ap_research_20261103/opening_model').glob('*.json')),
      *sorted((ROOT.parent/'benchmarks/AgenticPay_paper_1a347cf/agenticpay').rglob('*.py'))]
    sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    MANIFEST=dict(sources=sources,versions=SPECS,development_seeds=[2026111011,2026111012],
      confirmation_seeds=[2026111013,2026111014,2026111015],transfer_seeds=[2026111016,2026111017,2026111018],
      max_episodes=486,gate='Best public planner mean over both development seeds >= OG + 3 points.',
      primary='Selected minus OG on Qwen; Llama transfer is secondary. Two scenario-cluster sign-flip tests with Holm.',
      substantial_gain='Qwen mean gain >=5 and adjusted p<.05 and cluster CI lower>0; disclose all other results.',
      caveat='Observed task templates; no unseen-task claim. Negative development terminates this finite campaign.',
      no_reward_reruns=True,baseline='Unchanged fair OG handshake and frozen v1_probe',
      hardware='Owned idle GPUs only, exclude GPU4; at most two local BF16 services; max 4 tasks concurrent.')
    immutable(OUT/'manifest.json',MANIFEST)
    for c in SPECS:immutable(OUT/'versions'/c['id']/'config.json',c)
    freeze('public_portfolio_20261110_r0',sources,dict(manifest=MANIFEST,version_configs=SPECS))
    check_sources()

def job(phase,arm,seed,block='primary',smoke=False):
    j=legacy.job(phase,'og' if arm=='og' else 'bpg',seed,block,smoke)
    dest=OUT/phase/block/arm/str(seed)/'attempt_00'
    j.update(arm=arm,out=str(dest))
    j['argv'][1]=str(ROOT/'tools/agenticpay_public_portfolio_repro_20261110.py')
    for flag,value in [('--out',str(dest)),('--endpoint','http://127.0.0.1:8041/v1/chat/completions'),
       ('--seller-endpoint',f'http://127.0.0.1:{8042 if block=="unseen_seller" else 8041}/v1/chat/completions'),('--workers','4')]:
        j['argv'][j['argv'].index(flag)+1]=value
    j['argv']+=['--task-timeout','3600']
    j['env'].update(AP_PUBLIC_CONFIG=str(OUT/'versions'/arm/'config.json'),
                   AP_RESEARCH_OPENING=str(ROOT/'runs/ap_research_20261103/opening_model'))
    if arm!='og':j['env']['BPG_AP_DECISIONS']=str(dest/'decisions.jsonl')
    return j

def service(model,port):
    if any(m['port']==port and p.poll() is None for p,m in SERVICES):return
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    idle={int(i) for i,m,total,u in (l.split(',') for l in raw.splitlines()) if int(i)!=4 and int(m)<1000 and int(total)>=40000 and int(u)<5}
    available=[i for i in [1,2,3,0,5,6,7] if i in idle]
    if not available:raise RuntimeError('No idle GPU: resume when available; do not stop unrelated services')
    gpu=available[0]
    with socket.socket() as s:s.bind(('127.0.0.1',port))
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1')
    argv=['/work5/qixint/venvs/vllm-cu124/bin/python','-m','vllm.entrypoints.openai.api_server',
      '--model','/work5/qixint/models/'+model,'--served-model-name',model,'--host','127.0.0.1','--port',str(port),
      '--tensor-parallel-size','1','--dtype','bfloat16','--max-model-len','40960','--gpu-memory-utilization','.90',
      '--max-num-seqs','8','--enforce-eager','--disable-log-requests']
    with (OUT/f'server_{port}.log').open('a') as log:p=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    meta=dict(pid=p.pid,model=model,port=port,gpu=gpu,argv=argv);SERVICES.append((p,meta));save(OUT/'services.json',[m for _,m in SERVICES])
    for _ in range(240):
        if p.poll() is not None:raise RuntimeError('Owned model startup failed')
        try:
            with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=3) as f:
                assert any(d['id']==model for d in json.load(f)['data'])
            return
        except Exception:publish('starting_model',service=meta);time.sleep(5)
    raise TimeoutError('Model startup timeout')

def execute(j):
    global ACTIVE
    check_sources();dest=Path(j['out'])
    if (dest/'passed.json').exists():audit(j);return
    if (dest/'tasks.jsonl').exists():raise RuntimeError('Incomplete attempt retained; inspect before explicit retry: '+str(dest))
    service('Qwen3-14B',8041)
    if j['block']=='unseen_seller':service('Meta-Llama-3.1-8B-Instruct',8042)
    dest.mkdir(parents=True,exist_ok=True)
    env={k:v for k,v in os.environ.items() if not k.startswith(('BPG_AP_','AP_RESEARCH_','AP_REFINEMENT_','AP_ITERATIVE_','AP_PUBLIC_'))}
    env.update(j['env']);env.update(OPENAI_API_KEY='dummy',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with (dest/'driver.log').open('w') as log:
        ACTIVE=subprocess.Popen(j['argv'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        while ACTIVE.poll() is None:
            publish('running',phase=j['phase'],arm=j['arm'],block=j['block'],seed=j['seed']);time.sleep(10)
        rc=ACTIVE.returncode;ACTIVE=None
    assert rc==0, 'Runner failed; retained attempt '+str(dest)
    result=audit(j)
    if j['arm']!='og':
        p=dest/'decisions.jsonl';assert p.exists()
        for line in p.read_text().splitlines():
            r=json.loads(line);assert not r.get('oracle_used');assert 0<=r['decision']['price']<=r['pmax']+.011
            if j['arm']!='v1':assert r['decision']['offline_artifacts']==[]
    check_sources();save(dest/'passed.json',result)

def stage(phase,arms,seeds,block='primary',smoke=False):
    jj=[job(phase,a,s,block,smoke) for s in seeds for a in arms]
    immutable(OUT/(phase+'_jobs.json'),jj);JOBS.extend(jj)
    for j in jj:execute(j)
    return jj

def analyze(selected,jobs):
    index=defaultdict(dict)
    for j in jobs:
        for r in legacy.records(Path(j['out'])/'tasks.jsonl'):index[j['block'],j['arm']][r['task'],j['seed']]=r
    result={}
    for block in ['primary','unseen_seller']:
        for ref in ['og','v1','fixed_low']:
            result[block+'/'+ref]=scenario_comparison(index[block,selected],index[block,ref])
    keys=[k for k in result if k.endswith('/og')];pmax=0
    for i,k in enumerate(sorted(keys,key=lambda k:result[k]['exact_sign_flip_p'])):
        pmax=max(pmax,min(1.,(2-i)*result[k]['exact_sign_flip_p']));result[k]['holm_p_two_og_contrasts']=pmax
    q=result['primary/og'];substantial=q['mean_delta']>=5 and q['exploratory_ci95'][0]>0 and q['holm_p_two_og_contrasts']<.05
    save(OUT/'analysis.json',dict(selected=selected,comparisons=result,substantial_qwen_advantage_established=substantial,
        v1_and_fixed_low_exploratory=True,task_templates_previously_observed=True))

def cleanup():
    for p in ([ACTIVE] if ACTIVE is not None else [])+[p for p,_ in SERVICES]:
        if p.poll() is None:
            os.killpg(p.pid,signal.SIGTERM)
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()

def main(prepare_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare()
    if prepare_only:publish('prepared');return
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        arms=[c['id'] for c in SPECS]
        stage('smoke',arms,[2026111010],smoke=True)
        dev=stage('development',arms,MANIFEST['development_seeds'])
        gg=legacy.groups(dev);means={a:gg['development/primary/'+a]['mean'] for a in arms}
        selected=max(['public_mean','public_cautious'],key=lambda a:means[a])
        gate=means[selected]>=means['og']+3
        immutable(OUT/'selection.json',dict(selected=selected,means=means,passes_gate=gate,confirmation_unread=True))
        if not gate:publish('complete_negative_development',reason='Neither selected public planner clears prespecified OG+3 gate');return
        confirmarms=[selected,'og','v1','fixed_low']
        q=stage('confirmation',confirmarms,MANIFEST['confirmation_seeds'])
        l=stage('transfer',confirmarms,MANIFEST['transfer_seeds'],'unseen_seller')
        analyze(selected,q+l);publish('complete')
    except BaseException:publish('needs_attention',error=traceback.format_exc());raise
    finally:cleanup()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');main(p.parse_args().prepare_only)

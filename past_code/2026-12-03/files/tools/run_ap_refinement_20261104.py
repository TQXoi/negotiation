"""Bounded archived refinement campaign; rewards never trigger reruns.

8 protocol episodes, 168 development, 336 fresh-seed confirmation,
168 Llama transfer: maximum 680. All intermediary versions retained.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import time
import traceback

import run_ap_research_20261103 as run
from bpg_version_archive_20261104 import freeze
from start_unseen_seller_20261102 import idle_gpus
from summarize_ap_research_20261103 import paired

ROOT=run.ROOT
OUT=ROOT/'runs/ap_refinement_20261104'
REPORT=ROOT/'docs/shared/2026-11-04_BPG逐版本优化_持续更新_CN.md'
run.OUT,run.REPORT=OUT,REPORT
run.idle_gpus=lambda:idle_gpus()-{4}
ARMS=['v0_handshake','og','og_handshake','v1_probe','v2_conditional','v3_probe_conditional']
CANDIDATES=ARMS[3:]


def priority():
    p=ROOT/'runs/buyer30b_protocol_v2_20261103/buyer30b_service/status.json'
    s=json.loads(p.read_text()) if p.exists() else {}
    return s.get('stage') not in ('complete','selected_blocks_complete','needs_attention')


run.buyer30b_has_priority=priority


def job(phase,arm,seed,block,smoke=False):
    j=run.job(phase,'og' if arm.startswith('og') else 'bpg',seed,block,smoke)
    dest=OUT/phase/block/arm/str(seed)
    j.update(arm=arm,out=str(dest))
    j['argv'][j['argv'].index('--out')+1]=str(dest)
    j['argv'][1]=str(ROOT/'tools/agenticpay_refinement_repro_20261104.py')
    if not arm.startswith('og'):j['env']['BPG_AP_DECISIONS']=str(dest/'decisions.jsonl')
    j['env'].update(AP_REFINEMENT_VARIANT=arm,
                    AP_RESEARCH_OPENING=str(ROOT/'runs/ap_research_20261103/opening_model'),
                    AP_REFINEMENT_MODEL=str(OUT/'conditional_model'))
    return j


def analyze(jobs):
    pools={};expected={};comparisons={}
    for j in jobs:
        key=(j['phase'],j['block'],j['arm']);expected[key]=expected.get(key,0)+j['expected']
        pool=pools.setdefault(key,{})
        for r in run.records(Path(j['out'])/'tasks.jsonl'):
            s=r.get('summary') or {}
            if r.get('returncode')==0 and 'buyer_score' in s and not s.get('error'):
                pool[j['seed'],r['family'],r['task']]=s['buyer_score']
    for (phase,block,arm),pool in pools.items():
        if phase=='smoke' or arm.startswith('og') or len(pool)!=expected[phase,block,arm]:continue
        for ref in ['v0_handshake','og','og_handshake']:
            key=(phase,block,ref)
            if arm!=ref and key in pools and len(pools[key])==expected[key] and pool.keys()==pools[key].keys():
                comparisons['/'.join([phase,block,arm+'_minus_'+ref])]=paired(pool,pools[key])
    run.atomic(OUT/'paired_analysis.json',dict(comparisons=comparisons))


def prepare():
    original=json.loads((ROOT/'runs/ap_research_20261103/manifest.json').read_text())
    sources=dict(original['sources'])
    for f,h in sources.items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
    files=[Path(__file__),ROOT/'framework/ap_refinement_20261104.py',ROOT/'tools/fit_ap_conditional_20261104.py',
           ROOT/'tools/agenticpay_refinement_repro_20261104.py',ROOT/'tools/bpg_version_archive_20261104.py',
           ROOT/'tools/start_unseen_seller_20261102.py',ROOT/'tools/summarize_ap_research_20261103.py',
           *sorted((OUT/'conditional_model').glob('*.json'))]
    assert len(list((OUT/'conditional_model').glob('heldout_*.json')))==11
    sources.update({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    smoke=[job('smoke',a,202611040,'single_buyer_multi_product',True) for a in ['v1_probe','v2_conditional','v3_probe_conditional','og_handshake']]
    dev=[job('development',a,202611041,b) for a in ARMS for b in run.BLOCKS]
    options={a:[job('confirmation',x,seed,b) for seed in [202611042,202611043,202611044]
                for x in ['v0_handshake','og','og_handshake',a] for b in run.BLOCKS] for a in CANDIDATES}
    transfer={a:[job('transfer',x,seed,'unseen_seller') for seed in [202611045,202611046,202611047]
                  for x in ['v0_handshake','og','og_handshake',a]] for a in CANDIDATES}
    manifest=dict(sources=sources,smoke=smoke,development=dev,confirmation_options=options,transfer_options=transfer,
                  maximum_episodes=680,selection='Highest equal-weight mean over all 28 development tasks among v1/v2/v3, ties by declared order. Always retain negative results.',
                  og_definition='OG with the same public adapter; og_handshake additionally receives identical exact-price confirmation.',
                  caveat='Previously observed task templates; fresh seeds are not unseen tasks. Llama previously observed, no Llama fitting.',
                  snapshots={a:str(ROOT/'checkpoints/bpg_version_archive_20261104'/a) for a in ARMS})
    p=OUT/'manifest.json'
    if p.exists():assert json.loads(p.read_text())==manifest
    else:run.atomic(p,manifest)
    for a in ARMS:
        freeze(a,sources,dict(variant=a,parent='ap_research_20261103/handshake' if a=='v0_handshake' else 'v0_handshake',
                             protocol=manifest,output_root=str(OUT),preserve_all_results=True))
    if not REPORT.exists():
        REPORT.write_text('# BPG 逐版本优化：实时结果\n\n所有版本已保存源码与模型副本。v0=原 handshake；v1=一次半预算探测；v2=条件接受概率评估；v3=二者组合。og 使用同 adapter，og_handshake 再加相同成交确认。开发选择一个候选，再与三个对照做 3 seeds 确认及 3 seeds Llama 迁移。最多 680 局；不以收益重跑，不覆盖负结果。策略本身仍依赖历史离线拟合，Llama 不是首次盲测。\n\n<!-- RESEARCH_LIVE_START -->\n<!-- RESEARCH_LIVE_END -->\n\n配对差与区间见运行目录 paired_analysis.json。开发结果不能当确认结果；均值接近不等于统计等价。\n')
    return manifest


def main(prepare_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=prepare();jobs=manifest['smoke']+manifest['development'];active=None
    def check():
        for f,h in manifest['sources'].items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
    if prepare_only:
        run.publish('prepared',jobs);return
    def execute(j):
        nonlocal active
        check()
        try:run.audit(j);return
        except (AssertionError,FileNotFoundError,KeyError):pass
        for startup in range(4):
            try:run.ensure_services(jobs,transfer=j['block']=='unseen_seller');break
            except (RuntimeError,TimeoutError) as exc:
                run.cleanup()
                if startup==3 or not any(x in str(exc) for x in ['Owned service exited','Model startup timeout']):raise
                run.publish('retrying_startup',jobs,error=str(exc));time.sleep(60)
        dest=Path(j['out']);dest.mkdir(parents=True,exist_ok=True)
        env={k:v for k,v in os.environ.items() if not k.startswith(('BPG_AP_','AP_RESEARCH_','AP_REFINEMENT_'))}
        env.update(j['env']);env.update(OPENAI_API_KEY='dummy',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
        for attempt in range(2):
            with (dest/'driver.log').open('a') as log:
                active=subprocess.Popen(j['argv'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                while active.poll() is None:
                    run.publish('running',jobs,phase=j['phase'],arm=j['arm'],seed=j['seed'],block=j['block'],attempt=attempt);time.sleep(15)
                rc=active.returncode;active=None
            if rc==0:run.audit(j);check();analyze(jobs);return
        raise RuntimeError('Failed after one resume: '+str(dest))
    try:
        for j in jobs:execute(j)
        means={a:statistics.mean(run.audit(j) for j in manifest['development'] if j['arm']==a) for a in ARMS}
        winner=max(CANDIDATES,key=lambda a:means[a])
        selection=dict(selected=winner,development_means=means,frozen_before_confirmation=True)
        p=OUT/'selection.json'
        if p.exists():assert json.loads(p.read_text())==selection
        else:run.atomic(p,selection)
        extra=manifest['confirmation_options'][winner]+manifest['transfer_options'][winner]
        run.atomic(OUT/'confirmation_manifest.json',dict(selected=winner,jobs=extra))
        jobs+=extra
        for j in extra:execute(j)
        check();analyze(jobs);run.publish('complete',jobs,selected=winner)
    except BaseException:
        run.publish('needs_attention',jobs,error=traceback.format_exc());raise
    finally:
        if active is not None and active.poll() is None:
            os.killpg(active.pid,signal.SIGTERM)
            try:active.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(active.pid,signal.SIGKILL);active.wait()
        run.cleanup()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true')
    main(parser.parse_args().prepare_only)

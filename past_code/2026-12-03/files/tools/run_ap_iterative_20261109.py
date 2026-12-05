"""Two adaptive development rounds, then ONE sealed three-seed evaluation.

At most 642 episodes including protocol smoke. Version selection reads Qwen
development only. Fresh seeds on previously observed tasks are not blind tasks.
All failed attempts and losing versions are retained. Never edits old studies.
"""
import argparse
from collections import defaultdict
import copy
from datetime import datetime
from zoneinfo import ZoneInfo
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
from bpg_version_archive_20261104 import freeze
from run_wrapup_gaps_20261105 import audit as base_audit
from run_llama_os_control_20261107 import scenario_comparison

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'runs/ap_iterative_20261109'
REPORT = ROOT/'docs/shared/2026-11-09_BPG迭代改进流水线_持续更新_CN.md'
PY = legacy.PY
BLOCKS = ['primary', 'single_buyer_multi_product']
SERVICES = []
ACTIVE = None
JOBS = []
MANIFEST = None


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2)); tmp.replace(path)


def immutable(path, data):
    if path.exists(): assert json.loads(path.read_text()) == data, f'Immutable record changed: {path}'
    else: save(path, data)


def check_sources():
    for name, h in MANIFEST['sources'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == h, name


def version(config):
    path = OUT/'versions'/config['id']/'config.json'
    immutable(path, config)
    sources = {**MANIFEST['sources'], str(path):hashlib.sha256(path.read_bytes()).hexdigest()}
    freeze('iter_20261109_'+config['id'], sources, dict(config=config, output_root=str(OUT),
           selection_data='Qwen development only', frozen_before_execution=True))
    return config['id']


def make_job(phase, arm, seed, block, smoke=False):
    spec = json.loads((OUT/'versions'/arm/'config.json').read_text())
    job = legacy.job(phase, 'og' if spec.get('baseline') == 'og' else 'bpg', seed, block, smoke)
    job['arm'] = arm
    job['base_out'] = str(OUT/phase/block/arm/str(seed))
    job['out'] = str(Path(job['base_out'])/'attempt_00')
    job['argv'][1] = str(ROOT/'tools/agenticpay_iterative_repro_20261109.py')
    for flag, value in [('--out', job['out']), ('--endpoint','http://127.0.0.1:8031/v1/chat/completions'),
                        ('--seller-endpoint', f'http://127.0.0.1:{8032 if block=="unseen_seller" else 8031}/v1/chat/completions')]:
        job['argv'][job['argv'].index(flag)+1] = value
    job['argv'] += ['--task-timeout','3600']
    job['env'].update(AP_ITERATIVE_CONFIG=str(OUT/'versions'/arm/'config.json'),
                      AP_RESEARCH_OPENING=str(ROOT/'runs/ap_research_20261103/opening_model'))
    if spec.get('baseline') != 'og':job['env']['BPG_AP_DECISIONS'] = str(Path(job['out'])/'decisions.jsonl')
    return job


def actual(job):
    root = Path(job['base_out'])
    pointer = root/'valid_attempt.json'
    if not pointer.exists(): pointer = root/'active_attempt.json'
    result = copy.deepcopy(job)
    if pointer.exists(): result['out'] = json.loads(pointer.read_text())['out']
    return result


def rows(job):
    p = Path(actual(job)['out'])/'tasks.jsonl'
    result = []
    if p.exists():
        lines = p.read_text().splitlines()
        for i, line in enumerate(lines):
            try: result.append(json.loads(line))
            except json.JSONDecodeError:
                if i != len(lines)-1: raise
    return result


def audit(job):
    result = base_audit(job)
    data = rows(job)
    assert len({(r['family'],r['task']) for r in data}) == job['expected']
    for p in (Path(job['out'])/'traces').glob('*.jsonl'):
        if p.name.count('.') != 1: continue
        for line in p.read_text().splitlines():
            r = json.loads(line)
            if r.get('role') == 'buyer':
                assert r.get('price') is not None and 0 <= r['price'] <= r['limit']+.011
    decisions = Path(job['out'])/'decisions.jsonl'
    spec = json.loads((OUT/'versions'/job['arm']/'config.json').read_text())
    if spec.get('baseline') != 'og':
        assert decisions.exists()
        for line in decisions.read_text().splitlines():
            d = json.loads(line); assert not d.get('oracle_used')
            assert d['decision']['action'] in ('ACCEPT','OFFER')
    return result


def publish(stage, **extra):
    groups = legacy.groups([actual(j) for j in JOBS])
    status = dict(stage=stage, pid=os.getpid(), updated_beijing=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  groups=groups, maximum_episodes=642, **extra)
    save(OUT/'status.json', status)
    lines = ['# BPG 迭代改进流水线：问题、版本与实时结果', '',
        f'状态：`{stage}`；北京时间：{status["updated_beijing"]}。', '',
        '## 为什么修改', '',
        '历史 Q14 多卖方中 v1 平均 3.52 轮，OG 为 7.05 轮，部分任务过早接受高价。'
        'Llama 上 v1 有 400 次 ACCEPT 动作，但只在 28/42 局达成协议；次数包含多个线程和重复尝试，不能当独立样本。'
        '实际轨迹还出现卖方在买方接受后涨价，原固定确认概率与单一让步预测可能失配。', '',
        '## 有限迭代方案', '',
        '1. 第一轮：保留 v1 和公平 OG；分别测试公开历史响应评估、前四轮缓慢让步约束。',
        '2. 依据第一轮完整开发均值选择研究父版本，保存原因；第二轮测试组合修正，以及接受失败后保持原报价重新提议。',
        '3. 第二轮同时运行父版本、v1、OG。只从研究候选中选一个并冻结，之后一次性做三种子确认和 Llama 迁移。',
        '4. 最终结果不再回流本轮开发。新版本可能失败，全部保留，不因低分重跑。', '',
        '开发：Q14 一买多卖 + 多商品，各14任务，每轮一个新seed。确认：相同两类任务，3seeds。'
        '迁移：Q14买方/Llama卖方，14任务×3seeds。每个正式比较都匹配 v1 和公平 OG。'
        '最多642局（含12局smoke）；不新增OS或30B大矩阵。任务模板和Llama输出此前已被观察，新seed不等于全新盲测。', '',
        '公开响应版仍依赖旧离线模型，加入局内收缩估计和两个响应情景；缓慢让步约束明确属于规则辅助，不能声称是纯belief提升。'
        '第三个修正属于策略/确认处理，不改卖方prompt、环境、打分和交易标签协议。', '',
        '## 实时汇总', '',
        '| 阶段/环境/版本 | 有效完成/计划 | BuyerScore | 正收益成交 | 错误 | 买方tokens |',
        '|---|---:|---:|---:|---:|---:|']
    for name,g in groups.items():
        mean='—' if g['mean'] is None else f'{g["mean"]:.3f}'
        lines.append(f'| {name} | {g["completed"]}/{g["expected"]} | {mean} | {g["positive"]} | {g["invalid"]} | {g["buyer_tokens"]} |')
    lines += ['', '部分结果仅表示运行进度，不作为胜负判断；完整协议审计另见 audits.json。']
    for name in ['round1_selection','round2_selection']:
        p=OUT/(name+'.json')
        if p.exists():
            s=json.loads(p.read_text());lines += ['',f'## {name}', '', '```json',json.dumps(s,ensure_ascii=False,indent=2),'```']
    p=OUT/'final_analysis.json'
    if p.exists():
        d=json.loads(p.read_text());lines += ['', '## 最终三种子配对结果', '',
            '| 设置/比较 | 差值 | 场景簇探索性95%区间 | Holm p（6项） |', '|---|---:|---|---:|']
        for k,v in d['comparisons'].items():
            lo,hi=v['exploratory_ci95'];lines.append(f'| {k} | {v["mean_delta"]:+.3f} | [{lo:.3f},{hi:.3f}] | {v["holm_p_family6"]:.4f} |')
        lines += ['', '不自动覆盖原主版本；是否提升需要同时看区间、成交质量和成本。原冻结结果保持不变。']
    lines += ['', '## 保存与恢复', '',
        f'全部原始记录：`{OUT}`。每个版本在 versions/ 下保存参数、父版本和理由，并归档源码及旧拟合产物。',
        '每个批次按 attempt_00/01 独立保留；仅运行/传输失败可重试一次，失败输出不覆盖。'
        '断点恢复入口：`tools/run_ap_iterative_20261109.py`；完整批次只做审计后跳过。'
        'journal.jsonl 保存阶段选择和审计，历史诊断在 historical_diagnosis.json。', '',
        '主分析按11场景簇（Task1–4合并）聚类，3seeds先在任务内平均；6项最终对比做Holm校正。'
        '开发统计只用于选择，不称确认性结论。', '', json.dumps(extra,ensure_ascii=False)]
    tmp=REPORT.with_suffix('.md.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(REPORT)


def event(kind, **details):
    with (OUT/'journal.jsonl').open('a') as f:
        f.write(json.dumps(dict(time=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),kind=kind,**details),ensure_ascii=False)+'\n')


def idle_gpus():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True)
    return {int(i) for i,m,total,u in (l.split(',') for l in raw.splitlines())
            if int(i)!=4 and int(m)<1000 and int(total)>=40000 and int(u)<5}


def services(transfer=False):
    required=[('Qwen3-14B',8031)] + ([('Meta-Llama-3.1-8B-Instruct',8032)] if transfer else [])
    for model,port in required:
        found=next((p for p,m in SERVICES if m['port']==port),None)
        if found is not None:
            if found.poll() is not None:raise RuntimeError('Owned model service exited')
            continue
        previous=set();deadline=time.monotonic()+8*3600
        while True:
            current=idle_gpus();stable=current&previous
            preferred=[i for i in [1,2,3,0,5,6,7] if i in stable]
            if preferred:break
            if time.monotonic()>deadline:raise TimeoutError('GPU queue deadline')
            publish('waiting_idle_gpu',model=model,idle_gpus=sorted(current));previous=current;time.sleep(15)
        gpu=preferred[0]
        with socket.socket() as s:s.bind(('127.0.0.1',port))
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1')
        argv=['/work5/qixint/venvs/vllm-cu124/bin/python','-m','vllm.entrypoints.openai.api_server',
              '--model','/work5/qixint/models/'+model,'--served-model-name',model,'--host','127.0.0.1','--port',str(port),
              '--tensor-parallel-size','1','--dtype','bfloat16','--max-model-len','40960',
              '--gpu-memory-utilization','.92','--max-num-seqs','4','--enforce-eager','--disable-log-requests']
        with (OUT/f'server_{port}.log').open('a') as log:
            proc=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        meta=dict(model=model,port=port,gpu=gpu,pid=proc.pid,argv=argv);SERVICES.append((proc,meta));save(OUT/'services.json',[m for _,m in SERVICES])
        for _ in range(240):
            if proc.poll() is not None:raise RuntimeError(f'Model startup failed: {model}')
            try:
                with urllib.request.urlopen(f'http://127.0.0.1:{port}/v1/models',timeout=3) as r:
                    assert any(d['id']==model for d in json.load(r)['data'])
                break
            except Exception:publish('starting_model',model=model,gpu=gpu);time.sleep(5)
        else:raise TimeoutError('Model startup timeout')


def execute(job):
    global ACTIVE
    check_sources();root=Path(job['base_out']);root.mkdir(parents=True,exist_ok=True)
    if (root/'valid_attempt.json').exists():audit(actual(job));return
    for attempt in range(2):
        dest=root/f'attempt_{attempt:02d}'
        current=copy.deepcopy(job);current['out']=str(dest)
        current['argv'][current['argv'].index('--out')+1]=str(dest)
        if 'BPG_AP_DECISIONS' in current['env']:current['env']['BPG_AP_DECISIONS']=str(dest/'decisions.jsonl')
        save(root/'active_attempt.json',dict(out=str(dest),attempt=attempt))
        if dest.exists():
            try:audit(current);save(root/'valid_attempt.json',dict(out=str(dest),attempt=attempt));return
            except (AssertionError,FileNotFoundError,KeyError):
                event('retained_incomplete_attempt',path=str(dest));continue
        services(job['block']=='unseen_seller');dest.mkdir()
        env={k:v for k,v in os.environ.items() if not k.startswith(('BPG_AP_','AP_RESEARCH_','AP_REFINEMENT_','AP_ITERATIVE_'))}
        env.update(current['env']);env.update(OPENAI_API_KEY='dummy',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        with (dest/'driver.log').open('w') as log:
            ACTIVE=subprocess.Popen(current['argv'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            while ACTIVE.poll() is None:
                publish('running',phase=job['phase'],arm=job['arm'],block=job['block'],seed=job['seed'],attempt=attempt)
                time.sleep(15)
            rc=ACTIVE.returncode;ACTIVE=None
        try:
            assert rc==0, f'Runner returned {rc}'
            result=audit(current);check_sources()
            save(root/'valid_attempt.json',dict(out=str(dest),attempt=attempt))
            audits=json.loads((OUT/'audits.json').read_text()) if (OUT/'audits.json').exists() else []
            audits.append(dict(phase=job['phase'],arm=job['arm'],block=job['block'],seed=job['seed'],out=str(dest),**result));save(OUT/'audits.json',audits)
            event('batch_passed',out=str(dest),**result);return
        except (AssertionError,KeyError,FileNotFoundError) as exc:
            event('invalid_attempt',out=str(dest),reason=str(exc),returncode=rc)
            # Protocol defects are not random failures; retain and stop.
            if rc==0:raise
    raise RuntimeError('Two attempts failed; retained without reward-based retry: '+str(root))


def stage(phase, arms, seeds, blocks, smoke=False):
    jobs=[make_job(phase,a,s,b,smoke) for s in seeds for a in arms for b in blocks]
    immutable(OUT/(phase+'_jobs.json'),jobs)
    JOBS.extend(jobs)
    for j in jobs:execute(j)
    return jobs


def select(label, jobs, candidates):
    pools=defaultdict(list);blockpools=defaultdict(list)
    for j in jobs:
        audit(actual(j))
        for r in rows(j):
            value=r['summary']['buyer_score'];pools[j['arm']].append(value);blockpools[j['arm'],j['block']].append(value)
    means={a:statistics.mean(v) for a,v in pools.items()}
    selected=max(candidates,key=lambda a:means[a])
    record=dict(selected=selected,development_means=means,
                block_means={a+'/'+b:statistics.mean(v) for (a,b),v in blockpools.items()},
                rule='Highest equal-weight mean over both complete 14-task development blocks; ties in declared order.',
                reason='Compare candidate mechanisms on development only; subsequent confirmation cannot change this selection.',
                beats_v1_on_development=means[selected]>means['v1'],beats_og_on_development=means[selected]>means['og'],
                candidate_order=candidates)
    immutable(OUT/(label+'_selection.json'),record);event('selection',phase=label,**record)
    return selected


def historical_diagnosis():
    result={};r=ROOT/'runs/ap_refinement_20261104'
    for phase,block in [('confirmation','primary'),('confirmation','single_buyer_multi_product'),('transfer','unseen_seller')]:
        group={};tasks=defaultdict(dict)
        for arm in ['v0_handshake','v1_probe','og_handshake']:
            rr=[];accept=[]
            for p in (r/phase/block/arm).glob('*/tasks.jsonl'):
                for line in p.read_text().splitlines():
                    d=json.loads(line);s=d['summary'];rr.append(s);tasks[s['task']].setdefault(arm,[]).append(s['buyer_score'])
            for p in (r/phase/block/arm).glob('*/decisions.jsonl'):
                for line in p.read_text().splitlines():
                    d=json.loads(line)
                    if d['decision']['action']=='ACCEPT':accept.append(d['round'])
            group[arm]=dict(episodes=len(rr),mean_score=statistics.mean(x['buyer_score'] for x in rr),
                           mean_rounds=statistics.mean(x['total_rounds'] for x in rr),agreed=sum(bool(x['success']) for x in rr),
                           nonpositive_agreements=sum(bool(x['success']) and x['buyer_score']<=0 for x in rr),
                           accept_actions=len(accept),early_accept_actions=sum(t<=2 for t in accept))
        result[block]=dict(groups=group,task_deltas={k:statistics.mean(v['v1_probe'])-statistics.mean(v['og_handshake']) for k,v in tasks.items()})
    immutable(OUT/'historical_diagnosis.json',result)


def analyze(selected, jobs):
    comparisons={}
    for block in BLOCKS+['unseen_seller']:
        indexed=defaultdict(dict)
        for j in jobs:
            if j['block']!=block:continue
            audit(actual(j))
            for r in rows(j):indexed[j['arm']][r['task'],j['seed']]=r
        for ref in ['v1','og']:
            comparisons[block+'/'+selected+'_minus_'+ref]=scenario_comparison(indexed[selected],indexed[ref])
    pmax=0.
    for i,k in enumerate(sorted(comparisons,key=lambda k:comparisons[k]['exact_sign_flip_p'])):
        pmax=max(pmax,min(1.,(6-i)*comparisons[k]['exact_sign_flip_p']));comparisons[k]['holm_p_family6']=pmax
    save(OUT/'final_analysis.json',dict(selected=selected,comparisons=comparisons,
         no_confirmation_based_selection=True,no_automatic_main_version_replacement=True))


def prepare():
    global MANIFEST
    OUT.mkdir(parents=True,exist_ok=True)
    original=json.loads((ROOT/'runs/ap_refinement_20261104/manifest.json').read_text())
    sources=dict(original['sources'])
    extra=[Path(__file__),ROOT/'framework/ap_iterative_20261109.py',ROOT/'tools/agenticpay_iterative_repro_20261109.py',
           ROOT/'tests/test_ap_iterative_20261109.py',ROOT/'tools/run_llama_os_control_20261107.py',
           ROOT/'tools/run_wrapup_gaps_20261105.py']
    for p in extra:sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    MANIFEST=dict(sources=sources,maximum_episodes=642,round1_seed=202611091,round2_seed=202611092,
        confirmation_seeds=[202611093,202611094,202611095],transfer_seeds=[202611096,202611097,202611098],
        round1=['v1','og','r1_dynamics','r1_guard'],round2='v1,og,round1 winner,winner with both dynamics+guard,winner with reconfirm',
        selection='Only complete Qwen development means; no confirmation or Llama selection.',
        primary_analysis='11 scenario clusters per block; six contrasts selected-v1/OG x three blocks; exact sign-flip with Holm.',
        caveat='Post-hoc development, observed task templates and previously inspected Llama. Fresh seeds are not blind tasks.',
        hardware='BF16 Q14; at most 2 owned idle GPUs; exclude GPU4; never stop unrelated processes.',
        failure_policy='Retain each attempt; at most one retry for nonzero runner failure, never for low reward; protocol audit failure stops.')
    immutable(OUT/'manifest.json',MANIFEST);check_sources();historical_diagnosis()
    for c in [dict(id='v1',baseline='v1',parent='frozen_v1_probe',reason='Unchanged reference'),
              dict(id='og',baseline='og',parent='fair_og_handshake',reason='Unchanged strong rule baseline'),
              dict(id='r1_dynamics',public_dynamics=True,guard_rounds=0,reconfirm=False,parent='v1',reason='Update response estimates from public transitions and evaluate two concession scenarios'),
              dict(id='r1_guard',public_dynamics=False,guard_rounds=4,reconfirm=False,parent='v1',reason='Restrict premature expensive offers/acceptance; explicit OG-derived early envelope')]:version(c)


def cleanup():
    processes=([ACTIVE] if ACTIVE is not None else [])+[p for p,_ in SERVICES]
    for p in processes:
        if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
    for p in processes:
        try:p.wait(timeout=30)
        except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()


def main(prepare_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    prepare()
    if prepare_only:publish('prepared');return
    def stop(*_):raise KeyboardInterrupt('Supervisor received termination signal')
    signal.signal(signal.SIGTERM,stop)
    try:
        stage('smoke1',MANIFEST['round1'],[202611090],['primary'],smoke=True)
        r1=stage('round1',MANIFEST['round1'],[202611091],BLOCKS)
        father=select('round1',r1,['r1_dynamics','r1_guard'])
        base=json.loads((OUT/'versions'/father/'config.json').read_text())
        combo={**base,'id':'r2_combined','parent':father,'public_dynamics':True,'guard_rounds':4,
               'reason':'Round1 selected parent; add the complementary evaluator/early-concession mechanism'}
        repair={**base,'id':'r2_reconfirm','parent':father,'reconfirm':True,
                'reason':'Round1 selected parent; after failed exact acceptance hold price once as a fresh offer'}
        version(combo);version(repair)
        stage('smoke2',['r2_combined','r2_reconfirm'],[202611090],['primary'],smoke=True)
        r2=stage('round2',['v1','og',father,'r2_combined','r2_reconfirm'],[202611092],BLOCKS)
        selected=select('round2',r2,[father,'r2_combined','r2_reconfirm'])
        immutable(OUT/'final_freeze.json',dict(selected=selected,version_config=json.loads((OUT/'versions'/selected/'config.json').read_text()),
                                             confirmation_not_read=True,transfer_not_read=True))
        confirm=stage('confirmation',['v1','og',selected],MANIFEST['confirmation_seeds'],BLOCKS)
        transfer=stage('transfer',['v1','og',selected],MANIFEST['transfer_seeds'],['unseen_seller'])
        check_sources();analyze(selected,confirm+transfer);publish('complete',selected=selected)
    except BaseException:
        publish('needs_attention',error=traceback.format_exc());raise
    finally:cleanup()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prepare-only',action='store_true');main(p.parse_args().prepare_only)

"""One preregistered OS-v4 control against the frozen Llama transfer cohort.

Reuse BPG/OG results byte-for-byte. No fitting, prompt search, or reward reruns.
Primary unit: 11 scenario clusters; secondary: 14 tasks, three seeds per task.
"""
from collections import defaultdict
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess
import time
import traceback
import urllib.request

from bpg_version_archive_20261104 import freeze
from run_wrapup_gaps_20261105 import audit, check_sources, idle, read_rows, save, setarg
from analyze_wrapup_gaps_20261105 import contrast

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/llama_os_control_20261107'
REPORT=ROOT/'docs/shared/2026-11-07_Llama卖方_冻结BPG与OS对照_实时报告_CN.md'
SEEDS=[202611045,202611046,202611047]
PY='/work5/qixint/miniconda3/envs/research/bin/python'


def build_manifest():
    reference=json.loads((ROOT/'runs/ap_refinement_20261104/manifest.json').read_text())
    previous=json.loads((ROOT/'runs/buyer30b_os_json_v4_20261105/manifest.json').read_text())
    sources=dict(previous['sources']);sources.update(reference['sources'])
    reused=[copy.deepcopy(c) for c in reference['transfer_options']['v1_probe']
            if c['arm'] in ['v1_probe','og_handshake']]
    formal=[]
    for seed in SEEDS:
        ref=next(c for c in reused if c['arm']=='v1_probe' and c['seed']==seed)
        config=json.loads((Path(ref['out'])/'config.json').read_text())
        assert config['served_model']=='Qwen3-14B' and config['seller_served_model']=='Meta-Llama-3.1-8B-Instruct'
        assert config['seed']==seed and config['thinking']=='off'
        assert config['tasks']==ref['argv'][ref['argv'].index('--tasks')+1]
        c=copy.deepcopy(ref);c.update(phase='formal',arm='os_v4')
        c['env']={'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','AP_BASELINE_CAP':'0.615'}
        c['argv'][1]=str(ROOT/'tools/agenticpay_os_json_v4_repro_20261105.py')
        setarg(c['argv'],'--buyer-impl','os_adapted')
        dest=OUT/'formal'/str(seed);c['out']=str(dest);setarg(c['argv'],'--out',dest)
        c['argv']+=['--task-timeout','21600'];formal.append(c)
    smoke=copy.deepcopy(formal[0]);smoke.update(phase='smoke',seed=202611070,expected=3)
    dest=OUT/'smoke'/str(smoke['seed']);smoke['out']=str(dest)
    setarg(smoke['argv'],'--out',dest);setarg(smoke['argv'],'--seed',smoke['seed'])
    setarg(smoke['argv'],'--tasks',','.join('only_multi_seller/'+task for task in [
        'Task1_parallel_two_seller_negotiation.py','Task2_parallel_three_seller_negotiation.py',
        'Task7_s3_short_term_rental_negotiation.py']))
    for c in reused:
        audit(c)
        for name in ['config.json','tasks.jsonl','version_manifest.json']:
            p=Path(c['out'])/name;sources[str(p.resolve())]=hashlib.sha256(p.read_bytes()).hexdigest()
    for p in [Path(__file__),ROOT/'tests/test_llama_os_control_20261107.py',
              ROOT/'runs/wrapup_final_20261107/scenario_cluster_sensitivity.json']:
        sources[str(p.resolve())]=hashlib.sha256(p.read_bytes()).hexdigest()
    for model in ['Qwen3-14B','Meta-Llama-3.1-8B-Instruct']:
        for name in ['config.json','tokenizer_config.json']:
            p=ROOT.parent/'models'/model/name
            sources[str(p.resolve())]=hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(sources=sources,formal=formal,smoke=[smoke],reused=reused,
        expected_new_formal=42,expected_smoke=3,expected_reused=84,
        os_version='v4 guided candidate JSON + shared public context and handshake',
        bpg_version='v1_probe, existing frozen transfer outputs',no_new_fitting=True,
        seeds=SEEDS,primary_contrast='BPG minus OS, 11 scenario clusters (Task1-4 clustered together)',
        secondary='14-task cluster analysis; existing OG descriptive reference',
        multiplicity='One new predeclared primary contrast; also report joint Holm sensitivity over this and nine previous scenario-cluster contrasts.',
        no_reward_based_reruns=True,
        caveat='Llama was excluded from fitting, but these tasks/model outputs have already been inspected. This is a matched follow-up, not a new blind benchmark.')


def scenario_comparison(a,b):
    import numpy as np
    assert set(a)==set(b) and len(a)==42
    tasks=defaultdict(list)
    for key,r in a.items():tasks[key[0]].append(r['summary']['buyer_score']-b[key]['summary']['buyer_score'])
    assert len(tasks)==14 and all(len(v)==3 for v in tasks.values())
    grouped=defaultdict(list)
    for task,values in tasks.items():
        m=re.search(r'_s(\d+)_',task);grouped['s'+m.group(1) if m else 'basic'].append(statistics.mean(values))
    assert len(grouped)==11
    keys=sorted(grouped);sums=np.array([sum(grouped[k]) for k in keys]);counts=np.array([len(grouped[k]) for k in keys])
    delta=float(sums.sum()/counts.sum());signs=2*((np.arange(1<<11)[:,None]>>np.arange(11))&1)-1
    null=(signs*sums).sum(axis=1)/counts.sum()
    rng=np.random.default_rng(20261107);idx=rng.integers(0,11,size=(20000,11))
    draws=sums[idx].sum(axis=1)/counts[idx].sum(axis=1)
    return dict(mean_delta=delta,scenario_clusters=11,paired_episodes=42,
        exploratory_ci95=np.quantile(draws,[.025,.975]).tolist(),
        exact_sign_flip_p=float(np.mean(np.abs(null)>=abs(delta)-1e-12)))


def analyze(manifest):
    import numpy as np
    indexed=defaultdict(dict)
    for c in manifest['formal']+manifest['reused']:
        for r in read_rows(c):
            key=(r['task'],c['seed']);assert key not in indexed[c['arm']]
            indexed[c['arm']][key]=r
    primary=scenario_comparison(indexed['v1_probe'],indexed['os_v4'])
    secondary=contrast(indexed['v1_probe'],indexed['os_v4'],np.random.default_rng(20261107))
    previous=json.loads((ROOT/'runs/wrapup_final_20261107/scenario_cluster_sensitivity.json').read_text())['comparisons']
    pvalues={k:r['exact_cluster_sign_flip_p'] for k,r in previous.items()}
    name='llama/v1_probe_minus_os_v4';pvalues[name]=primary['exact_sign_flip_p'];adjusted={};pmax=0.
    for i,k in enumerate(sorted(pvalues,key=pvalues.get)):
        pmax=max(pmax,min(1.,(10-i)*pvalues[k]));adjusted[k]=pmax
    result=dict(primary=primary,secondary_task_clusters=secondary,
        joint_family10_sensitivity_holm_p=adjusted[name],joint_adjusted_p=adjusted,
        original_nine_primary_tests_unchanged=True)
    save(OUT/'paired_analysis.json',result)
    return result


def publish(manifest,stage,**extra):
    groups={};completed=0
    for c in manifest['formal']+manifest['reused']:
        rows=read_rows(c);g=groups.setdefault(c['arm'],dict(episodes=0,scores=[],buyer_tokens=0,errors=0,rounds=[]))
        if c['arm']=='os_v4':completed+=len(rows)
        for r in rows:
            g['episodes']+=1
            if r['returncode'] or r.get('summary',{}).get('error') or 'buyer_score' not in r.get('summary',{}):
                g['errors']+=1;continue
            g['scores'].append(r['summary']['buyer_score']);g['rounds'].append(r['summary']['total_rounds'])
            g['buyer_tokens']+=r['inference']['buyer']['tokens']
    for g in groups.values():
        g['mean_score']=statistics.mean(g['scores']) if g['scores'] else None
        g['mean_rounds']=statistics.mean(g['rounds']) if g['rounds'] else None
        del g['scores'];del g['rounds']
    status=dict(stage=stage,pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),
        completed_new_formal=completed,expected_new_formal=42,groups=groups,**extra)
    save(OUT/'status.json',status)
    lines=['# Llama 卖方：冻结 BPG 与 OS v4 配对对照','',
        f'状态：`{stage}`；新增正式任务结束 {completed}/42。更新时间 UTC：{status["updated_utc"]}。','',
        'Qwen3-14B 买方 / Meta-Llama-3.1-8B-Instruct 卖方，BF16，各单卡。'
        '对齐已有冻结 BPG v1_probe 的 14 个 only_multi_seller 任务，种子 202611045/46/47。',
        '只新增 OS 42 局和 3 局协议检查；BPG 与公平 OG 各 42 局直接复用，不训练、不选版本、不按收益重跑。',
        'OS 为已验证的 v4 候选 JSON 约束版，N=5，候选温度0.7/1024 tokens，评估温度0.2/2200 tokens。'
        '使用相同公开上下文与成交确认适配。它不是原论文逐项复现，BPG 另有离线训练成本。',
        '协议检查仅决定能否运行，不按其收益选方法。部分结果与协议无效结果不能作为正式结论。','',
        '| 方法 | 已结束 | 运行错误 | 平均 BuyerScore | 买方 tokens |','|---|---:|---:|---:|---:|']
    for arm in ['v1_probe','og_handshake','os_v4']:
        g=groups[arm];mean='—' if g['mean_score'] is None else f'{g["mean_score"]:.3f}'
        lines.append(f'| {arm} | {g["episodes"]}/42 | {g["errors"]} | {mean} | {g["buyer_tokens"]} |')
    lines+=['','主比较预先固定为 BPG−OS：以 11 个场景簇为统计单位，Task1–4 合为同一簇，保留任务加权均值。'
            '另报14任务敏感性分析，以及与前九项场景比较合计十项的 Holm 敏感性校正；原九项主分析不改。',
            'Llama 未参与拟合，但此前已观察其结果，本次是补齐匹配基线，不是新的首次盲测。']
    if (OUT/'paired_analysis.json').exists():
        result=json.loads((OUT/'paired_analysis.json').read_text());r=result['primary'];lo,hi=r['exploratory_ci95']
        lines+=['',f'完整配对：BPG−OS {r["mean_delta"]:+.3f}；场景簇探索性95%区间 [{lo:.3f}, {hi:.3f}]；'
            f'双侧精确 p={r["exact_sign_flip_p"]:.5f}；十项敏感性 Holm p={result["joint_family10_sensitivity_holm_p"]:.5f}。']
    if extra:lines+=['',json.dumps(extra,ensure_ascii=False)]
    REPORT.write_text('\n'.join(lines)+'\n')


def audit_guided(c):
    result=audit(c);candidates=guided=0
    for p in (Path(c['out'])/'traces').glob('*.baseline.jsonl'):
        for line in p.read_text().splitlines():candidates+=len(json.loads(line)['candidates'])
    for p in (Path(c['out'])/'traces').glob('*.guided_json.jsonl'):
        guided+=len(p.read_text().splitlines())
    assert guided==candidates and guided>0,(guided,candidates)
    return dict(**result,candidate_count=candidates,guided_requests=guided)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=build_manifest();check_sources(manifest)
    p=OUT/'manifest.json'
    if p.exists():assert json.loads(p.read_text())==manifest
    else:save(p,manifest)
    freeze('llama_os_control_20261107_v1',manifest['sources'],manifest)
    services=[];audits=[];child=None
    try:
        chosen=None;since=time.monotonic();deadline=since+7*86400
        while True:
            available=idle();current=tuple(sorted(available)[:2])
            publish(manifest,'waiting_idle_gpus',idle=sorted(available))
            if len(current)==2 and current==chosen and time.monotonic()-since>=120:break
            if current!=chosen:chosen=current;since=time.monotonic()
            if time.monotonic()>deadline:raise TimeoutError('Resource wait exceeded seven days')
            time.sleep(15)
        specs=[('Qwen3-14B',8007,chosen[0]),('Meta-Llama-3.1-8B-Instruct',8019,chosen[1])]
        for _,port,_ in specs:
            with socket.socket() as s:s.bind(('127.0.0.1',port))
        metadata=[]
        for model,port,gpu in specs:
            assert gpu in idle(),'GPU acquired by another process'
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1')
            argv=['/work5/qixint/venvs/vllm-cu124/bin/python','-m','vllm.entrypoints.openai.api_server',
                '--model','/work5/qixint/models/'+model,'--served-model-name',model,'--host','127.0.0.1','--port',str(port),
                '--tensor-parallel-size','1','--dtype','bfloat16','--max-model-len','40960','--gpu-memory-utilization','.92',
                '--max-num-seqs','4','--enforce-eager','--disable-log-requests']
            with (OUT/f'server_{port}.log').open('a') as log:
                proc=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            services.append(proc);metadata.append(dict(pid=proc.pid,model=model,port=port,gpu=gpu,argv=argv))
        save(OUT/'services.json',metadata);publish(manifest,'starting_model_services')
        for proc,meta in zip(services,metadata):
            for _ in range(240):
                if proc.poll() is not None:raise RuntimeError('Model exited: '+meta['model'])
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{meta["port"]}/v1/models',timeout=3) as r:
                        assert any(m['id']==meta['model'] for m in json.load(r)['data'])
                    break
                except Exception:time.sleep(5)
            else:raise TimeoutError('Model startup timeout')
        for phase in ['smoke','formal']:
            for c in manifest[phase]:
                check_sources(manifest);dest=Path(c['out']);dest.mkdir(parents=True,exist_ok=True)
                env={k:v for k,v in os.environ.items() if not k.startswith(('BPG_AP_','AP_RESEARCH_','AP_REFINEMENT_'))}
                env.update(c['env']);env['OPENAI_API_KEY']='dummy'
                with (dest/'driver.log').open('a') as log:
                    child=subprocess.Popen(c['argv'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    while child.poll() is None:
                        publish(manifest,phase,active_seed=c['seed']);time.sleep(15)
                    if child.returncode:raise RuntimeError(f'{phase} seed {c["seed"]}: driver exited {child.returncode}')
                try:result=audit_guided(c)
                except Exception:
                    audits.append(dict(phase=phase,seed=c['seed'],passed=False,error=traceback.format_exc()))
                    save(OUT/'audits.json',audits);raise
                audits.append(dict(phase=phase,seed=c['seed'],**result));save(OUT/'audits.json',audits)
        check_sources(manifest);analyze(manifest);publish(manifest,'complete')
    except BaseException:
        publish(manifest,'needs_attention',error=traceback.format_exc());raise
    finally:
        if child is not None and child.poll() is None:os.killpg(child.pid,signal.SIGTERM)
        for p in services:
            if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
        for p in services:
            try:p.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL)


if __name__=='__main__':main()

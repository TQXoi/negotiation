"""Frozen closing controls: Q14 final OS/Direct, Q30 buyer and Q30 seller.

No reward-driven selection or refitting. Preserve old incomplete OS v2 results.
Own services only; wait for idle GPUs and never use GPU4.
"""
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import time
import traceback
import urllib.request

from bpg_version_archive_20261104 import freeze

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'runs/wrapup_gaps_20261105'
PY = '/work5/qixint/miniconda3/envs/research/bin/python'
REPORT = ROOT/'docs/shared/2026-11-05_Wrapup补测_实时结果_CN.md'


def save(path, value):
    tmp = path.with_suffix('.tmp'); tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False)); tmp.replace(path)


def setarg(argv, flag, value): argv[argv.index(flag)+1] = str(value)


def build_manifest():
    old = json.loads((ROOT/'configs/wrapup_focus_20261102/commands.json').read_text())
    prior = json.loads((ROOT/'runs/ap_refinement_20261104/manifest.json').read_text())
    template = next(c for c in prior['development'] if c['arm']=='v1_probe' and c['block']=='primary')
    jobs = []; smoke = []
    for block in ['buyer30b','seller30b','q14_final']:
        arms = ['os','v1_probe','og_handshake','direct'] if block!='q14_final' else ['os','direct']
        seeds = [202611021,202611022,202611023] if block!='q14_final' else [202611042,202611043,202611044]
        for seed in seeds:
            for arm in arms:
                source = next(c for c in old if c['block']==('primary' if block=='q14_final' else block)
                              and c['arm']==('os' if arm=='os' else 'direct' if arm=='direct' else 'bpg'))
                c = copy.deepcopy(source); c.update(block=block, arm=arm, seed=seed, expected=14)
                c['env'] = dict(source['env'])
                if arm in ['v1_probe','og_handshake']:
                    c['argv'][1] = str(ROOT/'tools/agenticpay_refinement_repro_20261104.py')
                    setarg(c['argv'],'--buyer-impl','bpg' if arm=='v1_probe' else 'og_adapted')
                    c['env'].update(template['env']); c['env']['AP_REFINEMENT_VARIANT']=arm
                    c['env'].pop('AP_REFINEMENT_MODEL',None)
                elif arm=='os':
                    c['argv'][1]=str(ROOT/'tools/agenticpay_os_wrapup_repro_20261105.py')
                setarg(c['argv'],'--seed',seed)
                # Historical primary may point at other services. These are our owned endpoints.
                setarg(c['argv'],'--endpoint',f'http://127.0.0.1:{8017 if block=="buyer30b" else 8006}/v1/chat/completions')
                setarg(c['argv'],'--seller-endpoint',f'http://127.0.0.1:{8017 if block=="seller30b" else 8006}/v1/chat/completions')
                dest=OUT/'formal'/block/arm/str(seed); c['out']=str(dest); setarg(c['argv'],'--out',dest)
                if arm=='v1_probe':c['env']['BPG_AP_DECISIONS']=str(dest/'decisions.jsonl')
                else:
                    c['env']={k:v for k,v in c['env'].items() if not k.startswith('BPG_AP_')}
                jobs.append(c)
                if seed==seeds[0]:
                    s=copy.deepcopy(c); s['expected']=2; s['seed']=202611050
                    dest=OUT/'smoke'/block/arm; s['out']=str(dest)
                    setarg(s['argv'],'--out',dest);setarg(s['argv'],'--seed',s['seed'])
                    setarg(s['argv'],'--tasks','only_multi_seller/Task1_parallel_two_seller_negotiation.py,'
                           'only_multi_seller/Task2_parallel_three_seller_negotiation.py')
                    if arm=='v1_probe':s['env']['BPG_AP_DECISIONS']=str(dest/'decisions.jsonl')
                    smoke.append(s)
    # Interleave model settings by seed, rather than finishing all buyer seeds first.
    jobs.sort(key=lambda c:((c['seed']-202611021) if c['block']!='q14_final' else c['seed']-202611042,
                            ['buyer30b','seller30b','q14_final'].index(c['block']),
                            ['os','v1_probe','og_handshake','direct'].index(c['arm'])))
    sources=dict(prior['sources'])
    extras=[Path(__file__),ROOT/'tools/agenticpay_os_wrapup_repro_20261105.py',
            ROOT/'framework/ap_os_protocol_20261105.py',ROOT/'framework/ap_os_protocol_20261103.py',
            ROOT/'tests/test_ap_os_protocol_20261105.py']
    for p in extras:sources[str(p.resolve())]=hashlib.sha256(p.read_bytes()).hexdigest()
    reused=[]
    for arm in ['v1_probe','og_handshake']:
        for seed in [202611042,202611043,202611044]:
            reused.append(dict(block='q14_final',arm=arm,seed=seed,expected=14,
                out=str(ROOT/f'runs/ap_refinement_20261104/confirmation/primary/{arm}/{seed}')))
    return dict(sources=sources,smoke=smoke,formal=jobs,reused=reused,
                expected_new_formal=sum(c['expected'] for c in jobs),expected_smoke=sum(c['expected'] for c in smoke),
                frozen_bpg='v1_probe',selection='none; all arms and failures retained',
                os='v3 concise JSON + shared public context and exact-price confirmation',
                caveats=['Direct is the official native agent, without the extra shared adapter.',
                         'OS v3 is a new adapted baseline; do not pool with v2.',
                         'Online tokens exclude BPG offline data and fitting costs.',
                         'Q30 is the same BF16 30B-A3B model, not dense 30B.'])


def read_rows(c):
    p=Path(c['out'])/'tasks.jsonl'
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def audit(c):
    rows=read_rows(c);assert len(rows)==c['expected'],f'Expected {c["expected"]} tasks, got {len(rows)}'
    for r in rows:
        assert r['returncode']==0 and 'buyer_score' in r['summary'] and not r['summary'].get('error'),r['task']
        for role in ['buyer','seller']:
            assert r['inference'][role]['tokens']>0 and not r['inference'][role]['errors'],(r['task'],role)
    for path in (Path(c['out'])/'traces').glob('*.baseline.jsonl'):
        for line in path.read_text().splitlines():
            r=json.loads(line)
            assert all(s>-1e11 for s in r['scores']),f'Evaluator failure: {path}'
            assert all(x.get('repair')!='parse_fallback' for x in r['candidates']),f'Candidate fallback: {path}'
    return dict(passed=True,tasks=len(rows))


def publish(manifest,stage,**extra):
    groups={};completed=0
    for c in manifest['formal']+manifest['reused']:
        rows=read_rows(c);key=c['block']+'/'+c['arm'];group=groups.setdefault(key,dict(scores=[],tokens=0,episodes=0,errors=0))
        if c in manifest['formal']:completed+=len(rows)
        for r in rows:
            group['episodes']+=1
            if r['returncode'] or r['summary'].get('error') or 'buyer_score' not in r['summary']:
                group['errors']+=1;continue
            group['scores'].append(r['summary']['buyer_score']);group['tokens']+=r['inference']['buyer']['tokens']
    for g in groups.values():
        g['mean']=statistics.mean(g['scores']) if g['scores'] else None;g.pop('scores')
    status=dict(stage=stage,pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),
                completed_new_formal=completed,expected_new_formal=manifest['expected_new_formal'],groups=groups,**extra)
    save(OUT/'status.json',status)
    lines=['# Wrapup 补测：实时状态','',f'状态：`{stage}`；新增正式实验 {completed}/{manifest["expected_new_formal"]}。',
           f'更新时间（UTC）：{status["updated_utc"]}。','',
           '当前 BPG v1_probe 完全冻结，不继续拟合或按补测结果选版本。OS v3 保留 N=5 和原采样/token预算，'
           '约束候选 JSON 简洁输出，并与 OG/BPG 共享公开上下文及精确价格确认适配。它是新适配版本，不与旧 OS v2 混合。',
           'Direct 使用官方 native agent。Q14 的 BPG/OG 复用已完成的同任务、同三种子确认集；30B 两种方向全部重跑。',
           '买方 token 不含离线采集、拟合成本。部分结果不得当作三种子结论。','',
           '| 设置/方法 | 已结束 | 运行错误 | 平均 buyer score | 买方 tokens |','|---|---:|---:|---:|---:|']
    for k,g in groups.items():
        mean='—' if g['mean'] is None else f'{g["mean"]:.3f}'
        lines.append(f'| {k} | {g["episodes"]}/42 | {g["errors"]} | {mean} | {g["tokens"]} |')
    lines+=['','所有正式批次均做候选/评估器解析审计；协议失败保留原始输出，并停止该设置下该方法的后续批次。',
            '状态与有效性以 status.json / audits.json 为准；不能仅凭本表运行错误为 0 判断协议通过。',
            '',f'原始目录：`{OUT}`。', '',json.dumps(extra,ensure_ascii=False)]
    REPORT.write_text('\n'.join(lines)+'\n')


def idle():
    result=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu',
                                    '--format=csv,noheader,nounits'],text=True)
    return {int(i) for i,m,t,u in (line.split(',') for line in result.strip().splitlines())
            if int(i)!=4 and int(m)<1000 and int(t)>=40000 and int(u)<5}


def check_sources(manifest):
    for f,h in manifest['sources'].items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    manifest=build_manifest();p=OUT/'manifest.json'
    if p.exists():assert json.loads(p.read_text())==manifest
    else:save(p,manifest)
    check_sources(manifest);freeze('wrapup_controls_20261105_v1',manifest['sources'],manifest)
    services=[];audits=[];failures=[];blocked=set()
    try:
        stable=None;since=None;deadline=time.monotonic()+7*86400
        while True:
            current=idle();chosen=tuple(sorted(current)[:3])
            publish(manifest,'waiting_idle_gpus',idle=sorted(current))
            if len(chosen)==3 and chosen==stable:
                if time.monotonic()-since>=120:break
            else:stable=chosen;since=time.monotonic()
            if time.monotonic()>deadline:raise RuntimeError('Resource wait exceeded seven days')
            time.sleep(15)
        for port in [8006,8017]:
            with socket.socket() as probe:probe.bind(('127.0.0.1',port))
        specs=[('Qwen3-14B','Qwen3-14B',8006,chosen[:1]),
               ('Qwen3-30B-A3B-Instruct-2507','Qwen3-30B-A3B-Instruct-2507-base',8017,chosen[1:])]
        metadata=[]
        for folder,served,port,gpus in specs:
            assert set(gpus)<=idle(),'Selected GPUs acquired by another process; stop without interference'
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=','.join(map(str,gpus)),CUDA_DEVICE_ORDER='PCI_BUS_ID',OMP_NUM_THREADS='1')
            argv=['/work5/qixint/venvs/vllm-cu124/bin/python','-m','vllm.entrypoints.openai.api_server',
                  '--model','/work5/qixint/models/'+folder,'--served-model-name',served,'--host','127.0.0.1',
                  '--port',str(port),'--tensor-parallel-size',str(len(gpus)),'--dtype','bfloat16',
                  '--max-model-len','40960','--gpu-memory-utilization','0.92','--max-num-seqs','4',
                  '--enforce-eager','--disable-log-requests']
            with (OUT/f'{folder}.log').open('a') as log:
                proc=subprocess.Popen(argv,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            services.append(proc);metadata.append(dict(pid=proc.pid,gpus=gpus,model=served,port=port,argv=argv))
        save(OUT/'services.json',metadata);publish(manifest,'starting_model_services')
        for proc,spec in zip(services,metadata):
            for _ in range(240):
                if proc.poll() is not None:raise RuntimeError('Model exited: '+spec['model'])
                try:
                    with urllib.request.urlopen(f'http://127.0.0.1:{spec["port"]}/v1/models',timeout=3) as r:
                        assert any(m['id']==spec['model'] for m in json.load(r)['data'])
                    break
                except Exception:time.sleep(5)
            else:raise RuntimeError('Model startup timeout')
        for phase in ['smoke','formal']:
            for c in manifest[phase]:
                key=(c['block'],c['arm'])
                if key in blocked:continue
                check_sources(manifest);dest=Path(c['out']);dest.mkdir(parents=True,exist_ok=True)
                publish(manifest,phase,active=dict(block=c['block'],arm=c['arm'],seed=c['seed']),failures=failures)
                env={k:v for k,v in os.environ.items() if not k.startswith(('BPG_AP_','AP_RESEARCH_','AP_REFINEMENT_'))}
                env.update(c['env']);env['OPENAI_API_KEY']='dummy'
                try:
                    with (dest/'driver.log').open('a') as log:
                        proc=subprocess.Popen(c['argv'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                        while proc.poll() is None:
                            publish(manifest,phase,active=dict(block=c['block'],arm=c['arm'],seed=c['seed']),failures=failures)
                            time.sleep(15)
                        if proc.returncode:raise RuntimeError(f'Driver exited {proc.returncode}')
                    audits.append(dict(phase=phase,block=c['block'],arm=c['arm'],seed=c['seed'],**audit(c)))
                except Exception:
                    failure=dict(phase=phase,block=c['block'],arm=c['arm'],seed=c['seed'],error=traceback.format_exc())
                    failures.append(failure);blocked.add(key)
                    audits.append(dict(**failure,passed=False))
                save(OUT/'audits.json',audits)
        check_sources(manifest)
        publish(manifest,'needs_attention' if failures else 'complete',failures=failures)
    except BaseException:
        publish(manifest,'needs_attention',error=traceback.format_exc(),failures=failures);raise
    finally:
        for proc in services:
            if proc.poll() is None:os.killpg(proc.pid,signal.SIGTERM)
        for proc in services:
            try:proc.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL)


if __name__=='__main__':main()

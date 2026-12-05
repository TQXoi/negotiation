"""User-requested replication after the original one-seed negative gate.

Reuse 84 completed episodes, add 168 with unchanged policies, and report the
two new seeds separately from the three-seed aggregate. No reward-based gate.
Wait for the already queued 30B comparison before acquiring GPU resources.
"""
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

import queue_ap_online_particles_20261103 as online
from start_unseen_seller_20261102 import idle_gpus
from summarize_ap_research_20261103 import paired

run = online.run
ROOT = run.ROOT
ORIGINAL = ROOT / 'runs/ap_online_particles_20261103'
OUT = ROOT / 'runs/ap_online_three_seeds_20261103'
REPORT = ROOT / 'docs/shared/2026-11-03_BPG单局学习_三seed重复验证_CN.md'
ANALYSIS = ROOT / 'docs/shared/2026-11-03_BPG单局学习_三seed配对分析_CN.md'
run.OUT, run.REPORT = OUT, REPORT
run.idle_gpus = lambda: idle_gpus() - {4}


def analyze(jobs):
    pools = {}
    for j in jobs:
        rows = run.records(Path(j['out']) / 'tasks.jsonl')
        pool = pools.setdefault((j['block'], j['arm']), {})
        for r in rows:
            if r.get('returncode') == 0 and 'buyer_score' in (r.get('summary') or {}) and not r['summary'].get('error'):
                pool[j['seed'], r['family'], r['task']] = r['summary']['buyer_score']
    results, seed_means = {}, {}
    for (block, arm), pool in pools.items():
        for seed in [202611035, 202611036, 202611037]:
            scores = [v for (s, _, _), v in pool.items() if s == seed]
            if len(scores) == 14:
                seed_means[f'{block}/{arm}/{seed}'] = statistics.mean(scores)
    for scope, seeds in [('new_two_seeds', {202611036, 202611037}),
                         ('all_three_seeds', {202611035, 202611036, 202611037})]:
        for block in run.BLOCKS:
            a = {k:v for k,v in pools.get((block,'online'),{}).items() if k[0] in seeds}
            for ref in ['context','og_context']:
                b = {k:v for k,v in pools.get((block,ref),{}).items() if k[0] in seeds}
                if len(a) == len(b) == 14 * len(seeds) and a.keys() == b.keys():
                    results[f'{scope}/{block}/online_minus_{ref}'] = paired(a,b)
    run.atomic(OUT/'paired_analysis.json',dict(seed_means=seed_means,comparisons=results))
    lines=['# 单局学习三 seed 重复验证：配对分析','',
           '原开发 seed 为 202611035；用户在看到负结果后要求补跑 202611036、202611037。策略保持冻结，新增两 seed 与合并三 seed 分开报告，不称为原预注册确认。', '',
           '| 环境/方法/seed | 完整 14 任务均值 |','|---|---:|']
    lines += [f'| {k} | {v:.3f} |' for k,v in sorted(seed_means.items())]
    lines += ['', '| 范围/环境/比较 | 配对局数 | 任务数 | 均值差 | 探索性 95% 区间 |','|---|---:|---:|---:|---|']
    for k,v in results.items():
        lines.append(f"| {k} | {v['paired_episodes']} | {v['tasks']} | {v['mean']:+.3f} | [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] |")
    lines += ['', '仅比较完成的完整集合。先对同任务各 seeds 求平均，再按任务 bootstrap；未校正多重比较。三个 seeds 不等于三个新环境，也不足以单独证明普遍泛化。']
    ANALYSIS.write_text('\n'.join(lines)+'\n')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    original=json.loads((ORIGINAL/'manifest.json').read_text())
    sources=dict(original['sources'])
    for p in [Path(__file__), ROOT/'tools/start_unseen_seller_20261102.py', ROOT/'tools/summarize_ap_research_20261103.py', ORIGINAL/'manifest.json']:
        sources[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    old=[dict(j,phase='replication') for j in original['development']]
    new=[online.job('replication',arm,seed,block) for seed in [202611036,202611037]
         for arm in online.ARMS for block in run.BLOCKS]
    jobs=old+new
    manifest=dict(sources=sources,reused=old,additional=new,additional_episodes=168,
                  total_episodes=252,reason='User requested three seeds after observing the one-seed negative development result.',
                  policy_changes=False,gate='Run all planned additional episodes regardless of reward; preserve original negative gate.',
                  transfer_included=False)
    p=OUT/'manifest.json'
    if p.exists():assert json.loads(p.read_text())==manifest
    else:run.atomic(p,manifest)
    def check():
        for f,h in sources.items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
    if not REPORT.exists():
        REPORT.write_text('# 单局学习：三 seed 重复验证\n\n固定原策略和两类环境，各 14 个任务，对比 context、og_context、online。复用原 84 局，补充两 seed 共 168 局，总计 252 局。原预设开发门槛失败记录保留；新增两 seed 单独分析。此处不包含 Llama 迁移，也不把 BPG 换成 handshake。\n\n<!-- RESEARCH_LIVE_START -->\n<!-- RESEARCH_LIVE_END -->\n\n配对统计见同目录“三seed配对分析”报告。排在既有 30B 验证之后，仅使用空闲 GPU。\n')
    active=None
    try:
        check()
        for j in old:run.audit(j)
        analyze(jobs)
        while True:
            check()
            p=ROOT/'runs/buyer30b_protocol_v2_20261103/buyer30b_service/status.json'
            state=json.loads(p.read_text()) if p.exists() else {}
            if state.get('stage') in ('selected_blocks_complete','complete','needs_attention'):break
            run.publish('queued_behind_buyer30b_v2',jobs,buyer30b_stage=state.get('stage'))
            if time.monotonic()>run.DEADLINE:raise TimeoutError('Seven-day queue deadline')
            time.sleep(30)
        for j in new:
            check()
            try:run.audit(j);continue
            except (AssertionError,FileNotFoundError,KeyError):pass
            for startup in range(4):
                try:run.ensure_services(jobs);break
                except (RuntimeError,TimeoutError) as exc:
                    run.cleanup()
                    if startup==3 or not any(x in str(exc) for x in ['Owned service exited','Model startup timeout']):raise
                    run.publish('retrying_model_startup',jobs,attempt=startup+1,error=str(exc));time.sleep(60)
            dest=Path(j['out']);dest.mkdir(parents=True,exist_ok=True)
            env={k:v for k,v in os.environ.items() if not k.startswith(('BPG_AP_','AP_RESEARCH_'))}
            env.update(j['env']);env['OPENAI_API_KEY']='dummy'
            for attempt in range(2):
                with (dest/'driver.log').open('a') as log:
                    active=subprocess.Popen(j['argv'],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    while active.poll() is None:
                        run.publish('running',jobs,arm=j['arm'],block=j['block'],seed=j['seed'],attempt=attempt)
                        time.sleep(15)
                    rc=active.returncode;active=None
                if rc==0:run.audit(j);break
            else:raise RuntimeError('Failed after one transport retry: '+str(dest))
            check();analyze(jobs)
        check();analyze(jobs);run.publish('complete',jobs,interpretation='Report new-two-seed replication separately from three-seed aggregate; original development gate remains failed.')
    except BaseException:
        run.publish('needs_attention',jobs,error=traceback.format_exc());raise
    finally:
        if active is not None and active.poll() is None:
            os.killpg(active.pid,signal.SIGTERM)
            try:active.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(active.pid,signal.SIGKILL);active.wait()
        run.cleanup()


if __name__=='__main__':main()

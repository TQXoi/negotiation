"""CPU-only portability audit of the existing ANL adapter, with official RUFL.

This is NOT a transfer of AgenticPay handshake parameters, nor an official
competition score. Run center role only, private opponent utility unavailable.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from datetime import datetime, timezone

ROOT=Path(__file__).resolve().parents[1]
EXTERNAL=Path(os.environ.get('BPG_ANL_ROOT', str(ROOT/'external_upstreams/ANL') if (ROOT/'external_upstreams/ANL').exists() else '/work5/qixint/external_negotiation_envs/ANL_2024_2026'))
OUT=ROOT/'runs/anl2025_revalidation_20261104'
REPORT=ROOT/'docs/shared/2026-11-04_ANL2025迁移复核_持续更新_CN.md'
ARMS=['boulware2025','rufl2025','framework_static_belief_global_planner','framework_continuous_belief_global_planner']


def setup():
    for p in [EXTERNAL,EXTERNAL/'official/anl-agents/src',EXTERNAL/'official/anl-2025-platform/src',
              EXTERNAL/'official/anl-platform-current/src',EXTERNAL/'official/negmas/src']:
        sys.path.insert(0,str(p))
    sys.path.insert(0, str(ROOT/'ANL_Env'))
    os.environ.setdefault('MPLCONFIGDIR','/tmp/anl2025-mpl')
    from belief_planner_anl.anl2025 import runner
    # Load the unmodified submitted package in isolation: anl_agents.__init__
    # eagerly imports unrelated 2024 TensorFlow agents not used in this audit.
    import importlib.util
    package=EXTERNAL/'official/anl-agents/src/anl_agents/anl2025/team_271'
    spec=importlib.util.spec_from_file_location('bpg_audit_rufl',package/'__init__.py',
                                              submodule_search_locations=[str(package)])
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    runner.BASELINES['rufl2025']=module.RUFL
    return runner


def publish(stage,rows,**extra):
    status=dict(stage=stage,pid=os.getpid(),updated_utc=datetime.now(timezone.utc).isoformat(),
                completed=len(rows),expected=60,errors=sum(bool(r.get('has_error')) for r in rows),**extra)
    (OUT/'status.json').write_text(json.dumps(status,indent=2))
    lines=['# ANL2025 迁移复核','',
           '这是既有独立 ANL 适配器的 CPU 复核，不是 AgenticPay handshake 的原样迁移，也不测试自然语言生成。',
           '5 类场景 × 3 seeds × 4 方法 = 60 局，30 步，只测 center 角色，share_ufuns=False。官方 RUFL 源码与 Boulware 为对照，edge 仍为经典三策略。固定场景重复不等于新增场景。', '',
           f"状态 `{stage}`，已结束 {len(rows)}/60，错误 {status['errors']}；UTC {status['updated_utc']}。",'',
           '| 方法 | 有效/计划 | Center utility |','|---|---:|---:|']
    for arm in ARMS:
        valid=[r for r in rows if r['variant']==arm and not r.get('has_error')]
        mean=f"{statistics.mean(r['center_utility'] for r in valid):.4f}" if valid else '—'
        lines.append(f'| {arm} | {len(valid)}/15 | {mean} |')
    lines+=['','未完成集合不作排名；接口验证结果不能作为正式泛化或比赛成绩。失败保留，不按零效用混入均值。正式实验仍需更多生成场景、对手和 center/edge 角色控制。']
    REPORT.write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker');parser.add_argument('--output');args=parser.parse_args()
    if args.worker:
        j=json.loads(args.worker);runner=setup()
        scenario=runner.load_scenario(EXTERNAL/'official/anl-2025-platform/scenarios',j['scenario'],j['seed'])
        row=runner.run_episode(scenario=scenario,variant=j['arm'],repetition=j['rep'],nsteps=30,episode_seed=j['seed'])
        Path(args.output).write_text(json.dumps(row,ensure_ascii=False))
        return
    import fcntl
    from bpg_version_archive_20261104 import freeze
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    paths=[Path(__file__)]
    for directory in ['belief_planner_anl/anl2025','official/anl-agents/src/anl_agents/anl2025/team_271',
                      'official/anl-2025-platform/src','official/negmas/src', 'official/anl-2025-platform/scenarios']:
        paths += [p for p in (EXTERNAL/directory).rglob('*') if p.is_file() and p.suffix in ('.py','.json','.yaml','.yml','.csv')]
    sources={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    jobs=[dict(scenario=scenario,seed=2026110400+si*100+rep,rep=rep,arm=arm)
          for si,scenario in enumerate(['dinners','job_hunt','target_quantity','generated','generated_max'])
          for rep in range(3) for arm in ARMS]
    manifest=dict(sources=sources,jobs=jobs,nsteps=30,share_ufuns=False,role='center',purpose='portability smoke, not confirmatory superiority')
    p=OUT/'manifest.json'
    if p.exists():assert json.loads(p.read_text())==manifest
    else:p.write_text(json.dumps(manifest,indent=2))
    freeze('anl2025_existing_adapter_audit',sources,manifest)
    rows=[]
    try:
        for i,j in enumerate(jobs):
            for f,h in sources.items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
            dest=OUT/f'episode_{i:03d}.json'
            if not dest.exists():
                publish('running',rows,active=j)
                with (OUT/f'episode_{i:03d}.log').open('w') as log:
                    try:
                        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLCONFIGDIR='/tmp/anl2025-mpl')
                        subprocess.run([sys.executable,str(Path(__file__)),'--worker',json.dumps(j),'--output',str(dest)],
                                       cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=180,check=True)
                    except (subprocess.TimeoutExpired,subprocess.CalledProcessError) as exc:
                        dest.write_text(json.dumps(dict(variant=j['arm'],has_error=True,run_error=str(exc),job=j)))
            rows.append(json.loads(dest.read_text()))
            publish('running',rows)
        publish('complete' if not any(r.get('has_error') for r in rows) else 'complete_with_errors',rows)
    except BaseException as exc:
        publish('needs_attention',rows,error=str(exc));raise


if __name__=='__main__':main()

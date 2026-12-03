"""ANL continuation v2: frozen successor, queued after v1, exact-job control reuse."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import anl2025_revalidate_20261104 as base
from bpg_version_archive_20261104 import freeze

ROOT = base.ROOT
OUT = ROOT / 'runs/anl_continuation_20261104'
REPORT = ROOT / 'docs/shared/2026-11-04_ANL组合规划与停止交易_持续更新_CN.md'
CANDIDATES = ['anl_stop_static_v2', 'anl_dp_static_v2', 'anl_dp_shrink_v2']
STATIC = 'framework_static_belief_global_planner'
CONTINUOUS = 'framework_continuous_belief_global_planner'
CONTROLS = [STATIC, CONTINUOUS, 'anl_guard_static_v1', 'boulware2025', 'rufl2025']
DEVELOPMENT = CONTROLS + CANDIDATES


def worker(job):
    from anl2025_rufl_compat_20261104 import setup
    sys.path.insert(0, str(ROOT))
    runner = setup()
    from framework.anl_refinement_20261104 import install
    install(runner)
    from framework.anl_continuation_20261104 import install as install_v2
    install_v2(runner)
    if job['profile'] != 'mixed':
        cls = runner.BASELINES[job['profile']]
        runner._edge_assignment = lambda seed: [cls]
    original_diag = runner._belief_diagnostics

    def diagnostic(center, truth):
        result = original_diag(center, truth)
        # Evaluator-only accuracy: true preferences never enter the policy.
        if hasattr(center, 'beliefs'):
            result['response_calibration_records'] = [
                dict(thread_index=i, **r) for i, b in enumerate(center.beliefs)
                for r in b.calibration_records]
        return result
    runner._belief_diagnostics = diagnostic
    scenario = runner.load_scenario(base.EXTERNAL / 'official/anl-2025-platform/scenarios',
                                    job['scenario'], job['scenario_seed'])
    row = runner.run_episode(scenario=scenario, variant=job['arm'], repetition=job['rep'],
                             nsteps=30, episode_seed=job['seed'])
    row['job'] = job
    row['baseline_implementation'] = ('RUFLCompat_public_metadata_v1'
                                      if job['arm'] == 'rufl2025' else job['arm'])
    return row


def make_jobs(stage, arms):
    if stage == 'smoke':
        return [dict(stage=stage, arm=a, scenario=f, profile='mixed', rep=0,
                     seed=2026110495 + i, scenario_seed=2026110495 + i)
                for i, f in enumerate(['target_quantity', 'generated']) for a in CANDIDATES]
    if stage == 'development':
        return [dict(stage=stage, arm=a, scenario=f, profile='mixed', rep=r,
                     seed=2026111400 + i*100 + r, scenario_seed=2026111400 + i*100 + r)
                for i, f in enumerate(['dinners', 'job_hunt', 'target_quantity', 'generated', 'generated_max'])
                for r in range(3) for a in arms]
    return [dict(stage=stage, arm=a, scenario=f, profile=profile, rep=r,
                 seed=2026113400 + i*100 + r + pi*1000000,
                 scenario_seed=2026113400 + i*100 + r)
            for i, f in enumerate(['generated', 'generated_max']) for r in range(10)
            for pi, profile in enumerate(['mixed', 'boulware2025', 'conceder2025']) for a in arms]


def publish(stage, rows, **extra):
    groups = defaultdict(list)
    for r in rows:
        j = r['job']; groups[j['stage'] + '/' + j['arm']].append(r)
    summary = {}
    for key, rr in groups.items():
        good = [r for r in rr if not r.get('has_error')]
        def mean(field):
            vals = [r[field] for r in good if r.get(field) is not None]
            return statistics.mean(vals) if vals else None
        summary[key] = dict(completed=len(rr), valid=len(good), errors=len(rr)-len(good),
                            center_utility=mean('center_utility'),
                            preference_accuracy=mean('belief_pairwise_preference_accuracy'),
                            acceptance_brier=mean('belief_acceptance_brier'),
                            agreement_fraction=mean('agreement_fraction'))
    status = dict(stage=stage, updated_utc=datetime.now(timezone.utc).isoformat(),
                  pid=os.getpid(), completed=len(rows), maximum=486, groups=summary, **extra)
    tmp = OUT/'status.tmp'; tmp.write_text(json.dumps(status, ensure_ascii=False, indent=2))
    tmp.replace(OUT/'status.json')
    lines = ['# ANL 组合规划与停止交易（第二轮）', '',
        '版本 v2：当前线程无正增量时允许不交易；小状态空间采用可根据未来成交/拒绝调整的 Bellman 规划。'
        '对所有当前候选统一检查联合状态数，超过 200000 则整批沿用原规划并记录 fallback。', '',
        '候选为 stop＋static、DP＋stop＋static、DP＋stop＋shrunk belief。对照为原 static、continuous、'
        '第一轮 guard-static、Boulware、RUFL 公开接口兼容版。只测试 center，30 步，不访问对手效用，无新增离线拟合。', '',
        '执行预检 6 局；开发 5 类场景 × 3 seeds × 8 方法 = 120 局，其中 75 局对照按完全相同 job 从第一轮复用。'
        '确认 2 类新生成场景 × 10 seeds × 3 对手组合 × 6 方法 = 360 局。最多 486 条配对记录、411 次新执行。', '',
        '开发场景已观察；本轮仅依据开发集选一个候选，不使用第一轮确认集调参。'
        '确认只覆盖生成的 linear/max 两类效用，固定 target_quantity 的改善不能冒充未见组合效用泛化。', '',
        f'状态 `{stage}`；记录 {len(rows)}/最多 486；UTC {status["updated_utc"]}。', '',
        '| 阶段/方法 | 有效/已结束 | Center utility | 偏好排序准确率 | 接受 Brier |',
        '|---|---:|---:|---:|---:|']
    def fmt(v): return '—' if v is None else f'{v:.4f}'
    for k, s in summary.items():
        lines.append(f'| {k} | {s["valid"]}/{s["completed"]} | {fmt(s["center_utility"])} | '
                     f'{fmt(s["preference_accuracy"])} | {fmt(s["acceptance_brier"])} |')
    lines += ['', 'Brier 在各方法自己的交互轨迹上计算，正负样本分布不同，不能直接将较低 Brier 当作更好的策略。'
              '原始轨迹、错误、模型源文件和全部中途版本均保留；运行错误不作为零收益。']
    if extra: lines += ['', '执行信息：`' + json.dumps(extra, ensure_ascii=False) + '`']
    REPORT.write_text('\n'.join(lines)+'\n')


def summarize_confirmation(rows, winner):
    import numpy as np
    selected = [r for r in rows if r['job']['stage'] == 'confirmation']
    assert len(selected) == 360 and not any(r.get('has_error') for r in selected)
    keyed = {(r['job']['scenario'], r['job']['scenario_seed'], r['job']['profile'], r['variant']): r
             for r in selected}
    output = dict(winner=winner, comparisons={}, by_family_profile={})
    rng = np.random.default_rng(20261104)
    for baseline in CONTROLS:
        clustered = defaultdict(list)
        for (family, seed, profile, arm), row in keyed.items():
            if arm != winner: continue
            ref = keyed[(family, seed, profile, baseline)]
            assert row['edge_types'] == ref['edge_types']
            delta = row['center_utility'] - ref['center_utility']
            clustered[(family, seed)].append(delta)
            output['by_family_profile'].setdefault(f'{family}/{profile}/{baseline}', []).append(delta)
        values = np.array([statistics.mean(v) for v in clustered.values()])
        # Stratified within family, cluster the three opponent profiles together.
        strata = [np.array([statistics.mean(v) for (f, _), v in clustered.items() if f == family])
                  for family in ['generated', 'generated_max']]
        draws = sum(rng.choice(v, size=(10000, len(v)), replace=True).mean(axis=1) for v in strata)/2
        output['comparisons'][baseline] = dict(paired_episodes=60, scenario_clusters=len(values),
            mean_delta=float(values.mean()), exploratory_ci95=np.quantile(draws, [.025,.975]).tolist(),
            scenario_wins=int((values>1e-12).sum()), scenario_losses=int((values< -1e-12).sum()))
    output['by_family_profile'] = {k: dict(n=len(v), mean_delta=statistics.mean(v))
                                          for k,v in output['by_family_profile'].items()}
    (OUT/'confirmation_comparison.json').write_text(json.dumps(output, indent=2))
    with REPORT.open('a') as f:
        f.write('\n## 完整确认集的配对差\n\n候选 `' + winner + '`；20 个生成场景，'
                '每个场景三种对手组合。区间为探索性场景聚类 bootstrap，不作多重比较校正。\n\n'
                '| 对照 | 平均差 | 探索性 95% 区间 | 场景胜/负 |\n|---|---:|---|---:|\n')
        for k,v in output['comparisons'].items():
            lo,hi = v['exploratory_ci95']
            f.write(f'| {k} | {v["mean_delta"]:+.4f} | [{lo:.4f}, {hi:.4f}] | '
                    f'{v["scenario_wins"]}/{v["scenario_losses"]} |\n')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker');parser.add_argument('--output')
    args=parser.parse_args()
    if args.worker:
        row=worker(json.loads(args.worker))
        Path(args.output).write_text(json.dumps(row, ensure_ascii=False)); return
    import fcntl
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'runner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    sources = dict(json.loads((ROOT/'runs/anl_belief_refinement_20261104/manifest.json').read_text())['sources'])
    # Include the other imported platform and version/test tooling in this archive.
    paths = [Path(__file__), ROOT/'framework/anl_continuation_20261104.py',
             ROOT/'tests/test_anl_continuation_20261104.py', ROOT/'tools/bpg_version_archive_20261104.py']
    paths += list((base.EXTERNAL/'official/anl-platform-current/src').rglob('*.py'))
    for p in paths: sources[str(p.resolve())] = hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = dict(sources=sources, candidates=CANDIDATES, development_arms=DEVELOPMENT,
                    smoke=make_jobs('smoke', CANDIDATES), development=make_jobs('development', DEVELOPMENT),
                    confirmation_templates={a:make_jobs('confirmation', CONTROLS+[a]) for a in CANDIDATES},
                    selection='maximum equal-weight mean utility across all 15 development cases; tie by candidate order',
                    offline_fit=False, own_role='center', nsteps=30, share_ufuns=False,
                    shrink_pseudocount=5., dp_state_limit=200000, fixed_before_development=True)
    p=OUT/'manifest.json'
    if p.exists(): assert json.loads(p.read_text()) == manifest, 'Use a new version'
    else: p.write_text(json.dumps(manifest,indent=2))
    for version in CANDIDATES: freeze(version, sources, dict(arm=version, plan=manifest))
    rows=[]
    def run_stage(stage, arms):
        for i,j in enumerate(make_jobs(stage, arms)):
            for filename,digest in sources.items():
                assert hashlib.sha256(Path(filename).read_bytes()).hexdigest()==digest, filename
            dest=OUT/f'{stage}_{i:03d}.json'
            publish(stage, rows, active=j)
            if not dest.exists() and stage == 'development' and j['arm'] in CONTROLS:
                parent = ROOT/'runs/anl_belief_refinement_20261104'
                matches = [(p, json.loads(p.read_text())) for p in parent.glob('development_*.json')]
                matches = [(p, r) for p,r in matches if r['job'] == j and not r.get('has_error')]
                assert len(matches) == 1, ('Missing exact paired control', j)
                source, reused = matches[0]
                reused['reused_from'] = str(source)
                reused['reused_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
                dest.write_text(json.dumps(reused, ensure_ascii=False))
            if not dest.exists():
                with dest.with_suffix('.log').open('w') as log:
                    try:
                        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                                                        MPLCONFIGDIR='/tmp/anl2025-mpl')
                        subprocess.run([sys.executable,str(Path(__file__)),'--worker',json.dumps(j),
                                        '--output',str(dest)],cwd=ROOT,env=env,stdout=log,
                                       stderr=subprocess.STDOUT,timeout=240,check=True)
                    except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as exc:
                        dest.write_text(json.dumps(dict(variant=j['arm'],job=j,has_error=True,run_error=str(exc))))
            row=json.loads(dest.read_text());assert row['job']==j
            rows.append(row)
            if row.get('has_error'): raise RuntimeError(f'Execution failure preserved in {dest}')
    try:
        import time
        while True:
            parent_status = json.loads((ROOT/'runs/anl_belief_refinement_20261104/status.json').read_text())
            if parent_status['stage'] == 'complete': break
            if parent_status['stage'] == 'needs_attention':
                raise RuntimeError('Parent ANL campaign needs attention; do not bypass its error')
            publish('queued_behind_anl_v1', rows)
            time.sleep(30)
        run_stage('smoke', CANDIDATES)
        run_stage('development', DEVELOPMENT)
        means={a:statistics.mean(r['center_utility'] for r in rows
                 if r['job']['stage']=='development' and r['variant']==a) for a in CANDIDATES}
        winner=max(CANDIDATES,key=lambda a:means[a])
        selection=dict(winner=winner,development_means=means,
                       rule=manifest['selection'], selected_before_confirmation=True)
        p=OUT/'selection.json'
        if p.exists(): assert json.loads(p.read_text())==selection
        else: p.write_text(json.dumps(selection,indent=2))
        run_stage('confirmation', CONTROLS+[winner])
        publish('complete', rows, selected=winner)
        summarize_confirmation(rows,winner)
    except BaseException as exc:
        publish('needs_attention', rows,error=str(exc));raise


if __name__=='__main__': main()

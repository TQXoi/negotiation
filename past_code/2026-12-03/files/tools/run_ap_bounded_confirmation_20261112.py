"""Fresh-seed replication of a posthoc-selected, unchanged bounded planner."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import traceback

import run_ap_reaction_20261112 as previous

engine = previous.engine
ROOT = previous.ROOT
OUT = ROOT / 'runs/ap_bounded_confirmation_20261112'
REPORT = ROOT / 'docs/shared/2026-11-12_BPG_受限规划三seed复核_实时报告_CN.md'
ARMS = ['og', 'prior_bounded', 'prior_full']
SEEDS = [2026111231, 2026111232, 2026111233]


def prepare():
    old = json.loads((ROOT / 'runs/ap_reaction_20261112/manifest.json').read_text())
    sources = dict(old['sources'])
    for name, digest in sources.items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
    sources[str(Path(__file__).resolve())] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    specs = [c for c in previous.SPECS if c['id'] in ARMS]
    engine.MANIFEST = dict(
        sources=sources, versions=specs, seeds=SEEDS, max_episodes=252,
        selection='Posthoc selection of prior_bounded from completed two-seed development. Original combined-arm gate failed and remains unchanged.',
        primary='Unchanged prior_bounded minus OG separately on Qwen and Llama; two scenario-cluster sign-flip tests with Holm adjustment.',
        secondary='prior_bounded minus prior_full is exploratory.',
        scope='14 known one-buyer multi-seller tasks, Qwen3-14B buyer; Qwen3-14B and Llama-3.1-8B sellers.',
        replication='Fresh seeds and fresh full-request cache; policy, historical prior, narrator and adapters unchanged.',
        protocol_checks='Reuse previous completed duplicate-OG smoke in both settings and existing policy tests; no policy changes.',
        caveats=['Historical-prior arms have extra offline data; not training-free or information-matched to OG.',
                 'Tasks and seller models have repeatedly been inspected; not blind task/model generalization.',
                 'Two-test Holm addresses this replication only, not the entire adaptive research history.',
                 'All 252 episodes retained; no reward-based reruns or early stopping. Incomplete execution stops for inspection.',
                 'Request cache reports logical token usage, not actual compute.'])
    engine.immutable(OUT / 'manifest.json', engine.MANIFEST)
    for spec in specs:
        engine.immutable(OUT / 'versions' / spec['id'] / 'config.json', spec)
    previous.freeze('bounded_confirmation_20261112_r0', sources, engine.MANIFEST)
    engine.check_sources()


def publish(stage, **extra):
    groups = engine.legacy.groups(engine.JOBS)
    status = dict(stage=stage, pid=os.getpid(), updated_utc=datetime.now(timezone.utc).isoformat(),
                  completed=sum(g['completed'] for g in groups.values()), planned=252, groups=groups, **extra)
    engine.save(OUT / 'status.json', status)
    lines = ['# BPG 受限规划：冻结版本与三个新 seed 复核', '',
             f'状态：{stage}；完成：{status["completed"]}/252；更新时间（UTC）：{status["updated_utc"]}。', '',
             '## 已完成的开发结果', '',
             '14 个一买多卖任务 × 2 seed，每组 28 局；买方均为 Qwen3-14B。BuyerScore 越高越好。', '',
             '| 方法 | Qwen3-14B 卖方 | Llama-3.1-8B 卖方 |', '|---|---:|---:|',
             '| OG | 60.968 | 52.914 |', '| 完整 prior 在线规划 | 76.413 | 21.121 |',
             '| 受限 prior 规划 | 66.228 | 53.202 |', '| 受限规划 + 改价预测 | 66.228 | 50.752 |', '',
             '原先预指定的组合版没有通过开发门槛，原负结果保留。受限版是查看开发结果后选出的候选；尚未证明稳定优于 OG。',
             '受限版保留历史 prior 与公开对话更新，但先观察两次卖方反应，并限制整条候选让步日程最多超出 OG 当轮报价 5% 预算。它仍在候选集合内根据 belief 排序。',
             'Llama 的成交数由完整版本 12/28 恢复到 20/28，与 OG 相同；正分局数为 19/28，OG 为 18/28。不能据此认定 belief 已有独立贡献。', '',
             '## 冻结复核计划', '',
             '同一代码、参数和 prior：OG、受限版、完整旧版 × 两种卖方 × 14 任务 × 3 个新 seed = 252 局。',
             f'Seed：{SEEDS}。不在复核中继续调参，不按低分重跑。运行错误会停止并保留现场。',
             '主要对比为受限版减 OG；按 11 个场景簇做配对符号翻转检验，并对两个卖方设置做 Holm 校正，报告探索性聚类置信区间。完整旧版对比为次要分析。',
             '历史 prior 使用额外离线数据，不能称为免训练或与 OG 信息量相同。新 seed 仅用于重复验证；当前任务、卖方已反复观察，不属于盲测泛化。',
             '此前两种设置的重复 OG 轨迹一致性检查已通过，本轮沿用同一请求缓存实现，但使用全新的缓存目录。Token 为逻辑调用量。', '',
             '| 阶段/设置/方法 | 完成/计划 | BuyerScore | 成交 | 正分 | 错误 |', '|---|---:|---:|---:|---:|---:|']
    for key, g in groups.items():
        score = '—' if g['mean'] is None else f'{g["mean"]:.3f}'
        lines.append(f'| {key} | {g["completed"]}/{g["expected"]} | {score} | {g["agreed"]} | {g["positive"]} | {g["invalid"]} |')
    lines += ['', '部分完成的分数不用于宣称优势。']
    analysis = OUT / 'analysis.json'
    if analysis.exists():
        lines += ['', '## 完整统计', '', '```json', analysis.read_text(), '```']
    lines += ['', f'原始记录：{OUT}', '', json.dumps(extra, ensure_ascii=False)]
    temp = REPORT.with_suffix('.md.tmp')
    temp.write_text('\n'.join(lines) + '\n')
    temp.replace(REPORT)


def analyze():
    index = defaultdict(dict)
    for job in engine.JOBS:
        for row in engine.legacy.records(Path(job['out']) / 'tasks.jsonl'):
            key = (row['task'], job['seed'])
            assert key not in index[job['block'], job['arm']]
            index[job['block'], job['arm']][key] = row
    comparisons = {}
    for block in ['primary', 'unseen_seller']:
        for reference in ['og', 'prior_full']:
            comparisons[block + '/' + reference] = previous.scenario_comparison(
                index[block, 'prior_bounded'], index[block, reference])
    keys = [k for k in comparisons if k.endswith('/og')]
    maximum = 0.
    for i, key in enumerate(sorted(keys, key=lambda k: comparisons[k]['exact_sign_flip_p'])):
        maximum = max(maximum, min(1., (2-i)*comparisons[key]['exact_sign_flip_p']))
        comparisons[key]['holm_p_two_og_tests'] = maximum
    engine.save(OUT / 'analysis.json', dict(comparisons=comparisons,
                posthoc_development_selection=True, fresh_seed_replication=True,
                historical_data_advantage_disclosed=True))


def main(prepare_only=False):
    previous.OUT = engine.OUT = OUT
    previous.REPORT = engine.REPORT = REPORT
    previous.publish = engine.publish = publish
    engine.job = previous.job
    engine.execute = previous.execute
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / 'runner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    prepare()
    if prepare_only:
        publish('prepared')
        return
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        for block in ['primary', 'unseen_seller']:
            engine.stage('validation_' + block, ARMS, SEEDS, block)
        analyze()
        publish('complete')
    except BaseException:
        publish('needs_attention', error=traceback.format_exc())
        raise
    finally:
        engine.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    main(parser.parse_args().prepare_only)

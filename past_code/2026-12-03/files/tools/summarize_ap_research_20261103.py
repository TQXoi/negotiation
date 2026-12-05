"""Keep a separate analysis report, avoiding writes racing the live supervisor."""
import argparse
import json
from pathlib import Path
import random
import statistics
import time

from run_ap_adapter_followups_20261102 import records

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/ap_research_20261103'
REPORT = ROOT / 'docs/shared/2026-11-03_BPG改进实验_配对分析_CN.md'


def paired(a, b):
    common = sorted(a.keys() & b.keys())
    clusters = {}
    for seed, family, task in common:
        clusters.setdefault((family, task), []).append(a[(seed,family,task)] - b[(seed,family,task)])
    ds = [statistics.mean(v) for v in clusters.values()]
    if not ds:
        return None
    rng = random.Random(20261103)
    boot = sorted(statistics.mean(rng.choices(ds, k=len(ds))) for _ in range(10000))
    return dict(paired_episodes=len(common), tasks=len(ds), mean=statistics.mean(ds),
                ci95=[boot[250], boot[9749]], wins=sum(x>0 for x in ds), losses=sum(x<0 for x in ds))


def summarize():
    manifest = json.loads((OUT / 'manifest.json').read_text())
    jobs = manifest['development']
    extra = OUT / 'confirmation_manifest.json'
    if extra.exists():
        d = json.loads(extra.read_text()); jobs += d['confirmation'] + d['transfer']
    status = json.loads((OUT / 'status.json').read_text())
    pools, expected = {}, {}
    for j in jobs:
        key = (j['phase'], j['block'], j['arm'])
        expected[key] = expected.get(key, 0) + j['expected']
        pool = pools.setdefault(key, {})
        for row in records(Path(j['out'])/'tasks.jsonl'):
            s = row.get('summary') or {}
            if row.get('returncode') == 0 and 'buyer_score' in s and not s.get('error'):
                pool[(j['seed'],row['family'],row['task'])] = s['buyer_score']
    comparisons = {}
    for (phase, block, arm), pool in pools.items():
        if arm in ('bpg', 'og', 'og_context') or len(pool) != expected[(phase,block,arm)]:
            continue
        for ref in ['bpg', 'og', 'og_context', 'context']:
            key = (phase, block, ref)
            if key not in pools or len(pools[key]) != expected[key]:
                continue
            comparisons['/'.join([phase,block,arm+'_minus_'+ref])] = paired(pool, pools[key])
    result = dict(updated_utc=status['updated_utc'], stage=status['stage'], comparisons=comparisons)
    temp = OUT/'paired_analysis.tmp'; temp.write_text(json.dumps(result, indent=2));temp.replace(OUT/'paired_analysis.json')
    lines = ['# BPG 改进实验：完整集合的配对分析', '',
             f"状态：`{status['stage']}`；数据更新时间 UTC：{status['updated_utc']}。", '',
             '只在双方完整完成该阶段/环境的全部计划任务和 seeds 后列出对比；未列出不表示零收益。开发集用于筛选，确认集才用于评估筛选后的收益。', '',
             '| 阶段/环境/对比 | 配对局数 | 任务数 | 平均差 | 探索性 95% 区间 | 任务胜/负 |',
             '|---|---:|---:|---:|---|---:|']
    for name, v in comparisons.items():
        lines.append(f"| {name} | {v['paired_episodes']} | {v['tasks']} | {v['mean']:+.2f} | [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}] | {v['wins']}/{v['losses']} |")
    lines += ['', '区间以任务为单位，先对同任务 seeds 求平均，再重采样 10,000 次；未做多重比较校正。基本任务存在相似模板，不能把任务数量等同于完全独立的新场景数量。', '']
    selected = OUT/'selection.json'
    if selected.exists():
        s = json.loads(selected.read_text()); lines.append('开发集预先选定的两个版本：' + '、'.join(s['selected']) + '。确认集不重新选择版本。')
    if status['stage'] == 'complete' and status.get('development_gate_passed') is False:
        lines += ['', '按预先固定的开发门槛停止：在线版本未超过任一开发对照，确认与 Llama 迁移未运行。保留开发负结果，不宣称完成了确认实验。']
    elif status['stage'] == 'complete':
        lines += ['', '全部计划批次完成。是否升级主版本，应查看确认集在两类环境中相对原 BPG 和同接口 OG 的配对结果，不能只依据开发排名。Llama 单 seed 是描述性迁移检查。']
    if status['stage'] == 'needs_attention':
        lines += ['', '实验发生运行异常；未完成的部分不能用于最终排名。错误记录：', '```', status.get('error',''), '```']
    tmp = REPORT.with_suffix('.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(REPORT)
    return status['stage']


if __name__ == '__main__':
    p = argparse.ArgumentParser();p.add_argument('--watch', action='store_true')
    p.add_argument('--out');p.add_argument('--report');args=p.parse_args()
    if args.out:OUT=Path(args.out)
    if args.report:REPORT=Path(args.report)
    last = None
    while True:
        path = OUT/'status.json'
        current = path.read_text() if path.exists() else None
        if current and current != last:
            stage = summarize();last=current
            if stage in ('complete', 'needs_attention'):
                break
        if not args.watch:
            break
        time.sleep(45)

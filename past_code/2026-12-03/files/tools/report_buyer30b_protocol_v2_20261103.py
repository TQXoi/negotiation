"""File-based live report for the separately versioned 30B comparison."""
import argparse
import json
from pathlib import Path
import statistics
import time

from run_ap_adapter_followups_20261102 import records

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/buyer30b_protocol_v2_20261103'
REPORT = ROOT / 'docs/shared/2026-11-03_30B买方_OS协议修复验证_持续更新_CN.md'


def report():
    queue_path = OUT / 'buyer30b_service/status.json'
    runner_path = OUT / 'status.json'
    queue = json.loads(queue_path.read_text()) if queue_path.exists() else {}
    runner = json.loads(runner_path.read_text()) if runner_path.exists() else {}
    commands = json.loads((ROOT / 'configs/buyer30b_protocol_v2_20261103/commands.json').read_text())
    rows = []
    for arm in ['direct', 'os', 'bpg']:
        jobs = [j for j in commands if j['arm'] == arm]
        data = [r for j in jobs for r in records(Path(j['out']) / 'tasks.jsonl')]
        valid = [r for r in data if r.get('returncode') == 0 and
                 'buyer_score' in (r.get('summary') or {}) and not r['summary'].get('error')]
        scores = [r['summary']['buyer_score'] for r in valid]
        errors = 0
        for j in jobs:
            for p in (Path(j['out']) / 'traces').glob('*.baseline.jsonl'):
                for line in p.read_text().splitlines():
                    try:
                        errors += sum(v <= -1e11 for v in json.loads(line)['scores'])
                    except json.JSONDecodeError:
                        pass  # An in-progress final line is reread on the next update.
        mean = f'{statistics.mean(scores):.3f}' if scores else '—'
        label = 'OS-schema-v2' if arm == 'os' else arm
        rows.append(f'| {label} | {len(valid)}/42 | {mean} | {sum(s>0 for s in scores)} | {len(data)-len(valid)} | {errors} |')
    text = '''# 30B 买方：OS 输出协议修复与验证

这是独立版本实验，原冻结代码与失败轨迹保留。30B 买方、14B 卖方；14 个一买多卖任务 × 3 seeds × Direct / OS-schema-v2 / 原冻结 BPG，共 126 局正式测试，另有每方法 2 局协议预检。此处 BPG 不是 handshake 改进版。

原 OS 的两局预检中，35 次候选评估有 3 次在修复后仍无效。新版本只澄清评估输出格式，移除候选 JSON 指令冲突，要求紧凑单路径轨迹。候选策略、N=5、采样温度、2200 输出 token 上限、一次修复机会和奖励公式不变。所有实际模型提示另存 effective_prompts.jsonl，调用成本包含格式修复。

先让已恢复的单局学习研究完成，再等待三张空闲 GPU，避免资源争用；排队不代表已进行推理。预检只检查协议，不按收益选择版本。任何残留候选解析/评估失败都会阻止预检或正式批次通过，失败记录保留。新 OS 版本不能与历史 OS 数据直接合并。

完成前不做方法排名；表中的部分均值仅用于运行检查。正式有效性还须满足协议审核及配对统计。

队列状态：`QUEUE`；UTC 更新时间：`TIME`。
任务执行状态：`RUNNER`。

| 方法 | 已完成任务/计划 | BuyerScore | 正得分 | 无效任务 | 评估失败次数 |
|---|---:|---:|---:|---:|---:|
ROWS

来源：`runs/buyer30b_protocol_v2_20261103/`；预注册配置：`configs/buyer30b_protocol_v2_20261103/`。
'''.replace('QUEUE', queue.get('stage','not_started')).replace('TIME', queue.get('updated_utc','—')).replace('RUNNER',runner.get('stage','not_started')).replace('ROWS','\n'.join(rows))
    if not REPORT.exists() or REPORT.read_text() != text:
        REPORT.write_text(text)
    return queue.get('stage') in ('needs_attention', 'selected_blocks_complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    while True:
        if report() or not args.watch:
            break
        time.sleep(30)

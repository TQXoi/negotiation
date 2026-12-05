"""Finite, frozen five-arm Marketplace comparison; preserve every attempt."""
from collections import defaultdict
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'tools'))
import run_ap_public_portfolio_20261110 as engine
from service_compact_20261115_r1 import service
from diagnose_run_20261114 import diagnose

OUT = ROOT/'runs/marketplace_baselines_20261116_r0'
REPORT = ROOT/'docs/shared/2026-11-16_Marketplace_OG_OS五组对比_实时报告_CN.md'
PY = '/work5/qixint/venvs/magentic-bpg/bin/python'
BENCH = ROOT.parent/'benchmarks/magentic-marketplace'
ARMS = ['official', 'fixed_batch', 'og_adapted', 'os_adapted', 'bpg_nocost']
PHASES = [('development', 'mexican_3_9', [2026111311,2026111312,2026111313]),
          ('transfer', 'contractors/contractors_10_30', [2026111321,2026111322,2026111323])]
MANIFEST = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summaries():
    result = {}
    for phase, _, _ in PHASES:
        for arm in ARMS:
            completed = []
            for path in (OUT/phase).glob(arm+'_*/analytics.json'):
                status = path.parent/'status.json'
                if status.exists() and json.loads(status.read_text()).get('stage') == 'complete':
                    completed.append((json.loads(path.read_text()), diagnose(path.parent)))
            if not completed:
                continue
            n = sum(a['total_customers'] for a, _ in completed)
            result[phase+'/'+arm] = dict(markets=len(completed), customers=n,
                utility=sum(a['total_marketplace_customer_utility'] for a, _ in completed)/n,
                met=sum(a['customers_with_needs_met'] for a, _ in completed),
                calls=sum(d['raw_completion_calls'] for _, d in completed),
                tokens=sum(d['tokens_including_retries'].get('total_tokens',0) for _, d in completed),
                truncated=sum(d['finish_reasons'].get('length',0) for _, d in completed))
    return result


def publish(stage, **extra):
    groups = summaries()
    now = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    engine.save(OUT/'status.json', dict(stage=stage, pid=os.getpid(), updated_cst=now, groups=groups, **extra))
    lines = ['# Marketplace：OG / OS 与冻结 BPG 五组对比', '', f'北京时间：{now}；状态：{stage}。', '',
        '## 目标与固定比较', '',
        '在当前 Magentic Marketplace 比较 official、fixed_batch、OG-adapted、OS-adapted、BPG nocost。'
        'BPG 仍为 11 月 13 日冻结的去询问成本版本；本轮不根据 contractors 结果修改参数。'
        '先在餐饮 3 客户 × 3 seeds 完成五组（45 个客户任务），再在 contractors 10 客户 × 3 seeds 完成五组（150 个客户任务）。'
        '另有官方故障 seed 的餐饮回归 3 客户和单请求格式重放；最多 198 个客户任务。'
        '开发收益无论正负均进入跨域比较，只有执行错误会停止队列；不根据收益重跑或挑 seed。', '',
        '| 方法 | 当前环境中的实现 |', '|---|---|',
        '| official | 上游 CustomerAgent，附统一效用/预算提示 |',
        '| fixed_batch | 一次询问 3 个搜索结果，必要时每家澄清一次，选最低价且已核验方案 |',
        '| OG-adapted | 固定线性接受阈值：从客户价值的一半升至完整价值；优先买满足阈值的已核验方案，否则按检索次序轮流询问，LLM 负责询问话术 |',
        '| OS-adapted | 每次决策独立提示采样 5 个候选，从合法询问/购买/退出目录选择；分别用 LLM 模拟到交易或截止，代码按预测终局计算效用并选最大者 |',
        '| BPG nocost | 冻结的公开信息 belief、预期询问收益和可行方案选择；无人工询问成本 |', '',
        '## 适配边界与公平性', '',
        '此环境主要是发现商家、询问、核验和购买，卖方遵循菜单价格。OG 原来的价格让步在此变成接受阈值，'
        '不是原论文的价格议价协议。客户价值为两倍自有商品参考价之和，作为正效用支付上限；不是卖家底价或拟合先验。'
        'OS 保留候选生成与后续模拟的机制，但限定在共享适配器的合法动作目录，是 OS-adapted，不是原论文完整复现。',
        '四个结构化方法共享公开搜索字段、带引文的证据 reader、需求核验和提案支付协议；OS 与 OG 不读取 BPG 的概率分布或询问价值。'
        'OS 模拟不会向真实卖方发送任何消息，模拟结果也不会写入真实 belief。'
        'official 保留其自己的提示与决策方式，不使用共享 reader。',
        '所有方法：Qwen3-14B 买卖方、24 个买方动作、最多 3 个联系商家和 6 条文本消息、相同数据与 seed、相同同步调度。'
        '模型每次输出最多 4096 token；默认温度 0.3，OG narrator 0，OS 候选 0.7 / 模拟 0.2。'
        'OS 每次规划最多 5 次候选 + 5 次评估；退出候选的零效用由代码直接算。'
        '交互预算相同，不声称推理算力相同；表中 token 包括买方、卖方、reader、模拟和格式重试。', '',
        '## 格式修复与版本', '',
        '11 月 15 日 r1 在首个官方回归任务停止，OG/OS 尚无完整结果。原因是 send_messages 的 messages 为 null。11 月 16 日版本采用动作分支 schema：发送必须含至少一条真实文本或支付；搜索必须有查询和有效页码；商家必须提供所选动作的 payload。仅约束序列化格式，不生成替代消息或补造交易。BPG/OG/OS 决策算法保持冻结，控制组统一重跑。',
        '旧 r2 在启动时失败：vLLM CLI 不允许 backend 选项后缀。本轮用本地版本公开的 Python 配置接口设置 '
        '`guidance:disable-any-whitespace`，不改 vendor 代码。CLI 和 DecodingConfig 验证通过；真实模型先通过保存故障请求的重放才开始对比。'
        '五组队列 r0 的单请求重放通过，但订单 schema 被显式 xgrammar 后端拒绝；原失败保留。r1 统一改用 guidance 后端，6 类 schema 编译校验通过，正式结果仍需真实推理。旧实验与本轮结果分别保存，不将旧 baseline 数值与新方法拼接。原始 completion、源代码哈希、环境依赖、决策及模拟轨迹均归档。', '',
        '## 当前完整结果', '',
        '| 阶段/方法 | 完成 seed | 客户任务 | 平均效用 ↑ | 满足需求 | 调用数 | 总 token | 截断次数 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, g in groups.items():
        lines.append(f'| {name} | {g["markets"]} | {g["customers"]} | {g["utility"]:.3f} | {g["met"]} | {g["calls"]} | {g["tokens"]} | {g["truncated"]} |')
    if not groups:
        lines.append('尚无完整的五组新配置结果，不能宣称任何新增优势。')
    lines += ['', '三个 seed 是重复运行，开发仅 3 个不同客户，跨域仅 10 个不同客户且共享一个市场配置。'
              '本轮报告同任务配对差和逐客户表现，不把重复 seed 当独立任务，不声称全新盲测或统计稳健优势。', '',
              '## 队列信息', '', '```json', json.dumps(extra, ensure_ascii=False, indent=2), '```', '', f'记录：{OUT}']
    tmp = REPORT.with_suffix('.md.tmp'); tmp.write_text('\n'.join(lines)+'\n'); tmp.replace(REPORT)


def prepare():
    global MANIFEST
    old = json.loads((ROOT/'runs/magentic_migration_20261113/pilot_r1/manifest.json').read_text())
    for p, digest in old['sources'].items():
        assert sha(Path(p)) == digest, p
    names = ['framework/marketplace/baselines_20261115.py', 'framework/marketplace/bpg_v1_nocost.py',
        'framework/marketplace/schema_recovery_20261114.py', 'framework/marketplace/raw_transport_20261114.py',
        'tools/marketplace/run_baselines_20261116.py', 'tools/marketplace/compare_baselines_20261116.py',
        'tools/marketplace/service_compact_20261115_r1.py', 'tools/marketplace/serve_compact_20261115_r1.py',
        'tools/marketplace/replay_whitespace_20261114.py', 'tools/marketplace/fixtures/whitespace_failure_20261114.json',
        'tools/marketplace/diagnose_run_20261114.py', 'tools/marketplace/fixtures/baseline_schemas_20261115.json', 'tests/marketplace/test_baselines_20261115.py', 'tests/marketplace/test_action_envelopes_20261116.py',
        'framework/marketplace/action_envelopes_20261116.py', 'tools/marketplace/fixtures/action_envelopes_20261116.json',
        'tools/run_ap_public_portfolio_20261110.py']
    paths = sorted(set([Path(p) for p in old['sources']]+[ROOT/n for n in names]))
    data = [p for _, dataset, _ in PHASES for p in (BENCH/'data'/dataset).rglob('*.yaml')]
    MANIFEST = dict(sources={str(p):sha(p) for p in paths}, data={str(p):sha(p) for p in data},
        arms=ARMS, phases=PHASES, upstream_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=BENCH,text=True).strip(),
        maximum_customer_episodes=198, no_reward_reruns=True, freeze_all_arms=True,
        primary_comparisons=['bpg_nocost minus og_adapted', 'bpg_nocost minus os_adapted'],
        other_comparisons=['bpg_nocost minus official', 'bpg_nocost minus fixed_batch'],
        inference='Descriptive paired differences; 3 or 10 unique customers in one fixture per domain.',
        planned_timeout_per_market_seconds=7200, idle_gpu_wait_hours=24, excluded_gpus=[4],
        model='Qwen3-14B', decode='guidance:disable-any-whitespace', max_output_tokens=4096,
        offline_training=False, os_candidates=5, os_simulations='one per non-end candidate',
        adaptation='OG acceptance cap + narrator; OS legal action catalog + imagined continuations; not paper replicas')
    engine.immutable(OUT/'manifest.json', MANIFEST)
    for p in paths:
        dest = OUT/'source_snapshot'/p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(p, dest)
    (OUT/'dependencies.txt').write_text(subprocess.check_output([PY,'-m','pip','freeze'],text=True))


def check_sources():
    for group in ['sources','data']:
        for p, digest in MANIFEST[group].items():
            assert sha(Path(p)) == digest, p


def run_one(phase, arm, seed, dataset):
    check_sources()
    dest = OUT/phase/f'{arm}_{seed}'
    assert not dest.exists(), 'Preserve existing attempt: '+str(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with dest.with_suffix('.log').open('x') as log:
        engine.ACTIVE = subprocess.Popen([PY,'-u',str(ROOT/'tools/marketplace/run_baselines_20261116.py'),
            '--arm',arm,'--seed',str(seed),'--dataset',dataset,'--out',str(dest),
            '--endpoint','http://127.0.0.1:8044/v1'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        while engine.ACTIVE.poll() is None:
            publish('running', phase=phase, arm=arm, seed=seed, elapsed_seconds=round(time.monotonic()-started))
            if time.monotonic()-started > 7350:
                raise TimeoutError('Parent timeout; incomplete attempt preserved')
            time.sleep(15)
        rc = engine.ACTIVE.returncode; engine.ACTIVE = None
    if dest.exists():
        engine.save(dest/'diagnosis.json', diagnose(dest))
    assert rc == 0, str(dest)
    audit = json.loads((dest/'audit.json').read_text())
    assert audit['unique_proposal_ids'] and not audit['runner_errors'] and audit['failed_llm_calls'] == 0
    check_sources()


def analyze(phase, seeds):
    groups = {}
    for arm in ARMS:
        rows = {}
        for seed in seeds:
            d = json.loads((OUT/phase/f'{arm}_{seed}'/'analytics.json').read_text())
            for c in d['customer_summaries']:
                rows[c['customer_id'],seed] = c
        groups[arm] = rows
    bpg = groups['bpg_nocost']
    comparisons = {}
    for arm, rows in groups.items():
        if arm == 'bpg_nocost':continue
        assert rows.keys() == bpg.keys()
        by_customer = defaultdict(list)
        for (cid, seed), r in rows.items():
            by_customer[cid].append(bpg[cid,seed]['utility']-r['utility'])
        comparisons[arm] = dict(mean_utility_delta=sum(sum(ds) for ds in by_customer.values())/len(rows),
            per_customer_mean_delta={c:sum(ds)/len(ds) for c,ds in by_customer.items()},
            needs_met_delta=sum(int(bpg[k]['needs_met'])-int(r['needs_met']) for k,r in rows.items()),
            paired_episodes=len(rows), unique_customers=len(by_customer), descriptive_only=True)
    engine.save(OUT/f'{phase}_analysis.json', comparisons)


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    lock = (OUT/'runner.lock').open('w'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    engine.OUT = OUT; engine.publish = publish
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        prepare(); publish('prepared')
        deadline = time.monotonic()+24*3600
        while True:
            raw = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,memory.total,utilization.gpu',
                '--format=csv,noheader,nounits'],text=True)
            rows = [tuple(map(int,line.split(','))) for line in raw.splitlines()]
            if any(i!=4 and m<1000 and total>=40000 and u<5 for i,m,total,u in rows):break
            if time.monotonic() > deadline:raise TimeoutError('No idle GPU within 24 hours')
            publish('waiting_for_idle_gpu', gpu_snapshot=rows); time.sleep(20)
        check_sources(); service(engine,'Qwen3-14B',8044)
        publish('format_replay')
        subprocess.run([PY,str(ROOT/'tools/marketplace/replay_whitespace_20261114.py'),str(OUT/'format_replay')],check=True,timeout=240)
        run_one('regression','official',2026111302,'mexican_3_9')
        for phase, dataset, seeds in PHASES:
            for seed in seeds:
                for arm in ARMS:
                    run_one(phase,arm,seed,dataset)
            analyze(phase,seeds)
        publish('complete')
    except BaseException:
        publish('needs_attention', error=traceback.format_exc()); raise
    finally:
        engine.cleanup()


if __name__ == '__main__':
    main()

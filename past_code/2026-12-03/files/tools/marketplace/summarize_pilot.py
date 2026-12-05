"""Refresh the Chinese migration report from retained pilot artifacts."""
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]
RUNS=ROOT/'runs/magentic_migration_20261113'
REPORT=ROOT/'docs/shared/2026-11-13_MagenticMarketplace迁移与试运行_CN.md'


def main():
    lines=['# Magentic Marketplace：BPG 迁移与开发试运行', '',
      '更新时间：'+datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), '',
      '## 目的与当前边界', '',
      '检验在多商家之间收集信息、核实需求、比较方案和选择成交的能力。保留 AgenticPay 三新 seed 未显著优于 OG 的结果，不以更换环境替代原有负结果。',
      '这是 marketplace 新 adapter：沿用 belief → planner → generator 的模块划分，没有直接复用 AgenticPay 的底价网格和让步模型，不声称原规划核心已零修改迁移。', '',
      '官方仓库：https://github.com/microsoft/multi-agent-marketplace；本地固定 commit：9a651c7632685e4aeb2956dfe315df0cec6e8a92。',
      '官方商家提示要求按菜单价格报价，评分器还记录偏离菜单价格的错误。因此首轮测试采购与商家选择，不把它叫作可自由还价的议价 benchmark；暂不生硬移植 OG 的线性让步日程。', '',
      '## 公平性与信息边界', '',
      '- 官方 SQLite 后端、搜索协议、商家提示、订单与支付接口、原始评分器均保留。统一修复上游漏增提案计数器的问题：原版反复生成相同提案 ID；r1 在存入新提案时递增计数，所有方法一致。r0 因该协议问题中断并保留，不按其分数筛选。',
      '- 搜索底层返回完整商家档案，但官方买方提示仅显示名称、描述和评分；新 adapter 同样只读这三项和 ID。隐藏菜单、设施真值、min_price_factor 不进入 BPG。',
      '- 三组都获得自己的需求、参考价格、相同效用说明与预算提示；最多 24 个动作、3 个不同商家、6 条询问消息。相同 Qwen3-14B、temperature=0.3、1800 输出 token 上限。',
      '- 统一采用买方动作后处理卖方回复的同步调度，消除速度和空轮询造成的差异。这改变了原版异步时序，故称受控适配实验，不是论文原表复现或响应速度偏差实验。',
      '- 不加载训练集、历史 prior 或拟合权重；仍有手工不确定性假设与询问成本系数，不能称为无先验。',
      '- 三组共享交互预算上限，不保证实际 token 消耗相等；买卖双方和 reader 用量均留日志。', '',
      '## 三个方法', '',
      '| 方法 | 决策机制 |', '|---|---|',
      '| official | 官方 CustomerAgent 的原提示与结构化动作生成；附加公共预算/效用说明及统一调度 |',
      '| fixed_batch | 同一证据 reader；批量询问搜索页中的 3 家商户，至多每家再澄清一次，选择已确认满足条件的最低价正效用提案 |',
      '| bpg | 同一 reader 和模板 renderer；根据商家证据、不确定性及当前最佳提案，逐次选择询问或停止并购买 |', '',
      '## BPG v0 的具体实现', '',
      'Belief 是每个商家的证据表：公开描述、已询问次数、收到的消息、各商品/设施条件的 yes/no/unknown 状态及逐字证据。LLM reader 只读实际收到的卖方消息；非 unknown 更新必须带有消息中真实存在的引用。引用检查不能保证语义解释正确，卖家自身的错误陈述也不等于真值。',
      '对未确认条件，手工概率设为 0.5；描述中出现条件原文时为 0.75；明确否定为 0，明确确认为 1。多个条件暂按独立假设相乘。这不是已校准的贝叶斯 posterior。',
      '未知报价使用本次客户参考总价的 [0.5,0.75,1,1.25,1.5] 倍等权离散假设；收到覆盖全部商品的提案后使用实际报价。询问价值近似为 P(满足条件)×E[max(候选效用−当前最佳效用,0)]−0.02×客户价值。',
      'Planner 仅在预测净询问价值为正且剩余动作足够时选择商家追问；否则购买已核实且正效用的最佳提案，无合适提案则退出。每家最多询问两次。它是短视信息价值规划，不是多步最优搜索。',
      'Generator 使用共享固定模板表达选定询问，再将接受动作转成官方支付消息；本版没有训练语言生成器，也没有让 LLM 重新改价。', '',
      '## 评分与检查', '',
      '原生 customer utility = 2×客户参考总价×[至少一次购买满足全部商品和设施要求] − 全部实际支付金额。无购买为 0；不满足需求的购买可能为负。报告所有客户平均效用、需求满足率、购买率、无效提案及 LLM 错误，不仅报告成功购买者。',
      '7 项本地测试通过：隐藏字段隔离、伪造引用拒绝、设施核实与报价一致性、询问价值变化、选择已确认的方案、无合适方案时不购买、提案 ID 唯一性。官方 HTTP 协议 12 项测试在主机上通过，初次沙箱尝试的 socket 权限失败日志单独保留。', '',
      '## 开发试运行', '',
      '官方 mexican_3_9 场景，3 客户/9 商家 × 3 方法 × 3 seed，共 9 个市场运行、27 个客户任务。seed 为 2026111301/02/03。只用于迁移验证和开发诊断，不作显著性或跨场景泛化结论。', '',
      '| 版本/方法 | 完成市场 | 客户数 | 全客户平均效用 | 需求满足 | 购买 | 无效提案购买 | LLM 失败 |',
      '|---|---:|---:|---:|---:|---:|---:|---:|']
    for campaign in sorted(RUNS.glob('pilot_r*')):
        groups=defaultdict(list)
        for p in campaign.glob('*/analytics.json'):
            groups[p.parent.name.rsplit('_',1)[0]].append(json.loads(p.read_text()))
        for arm, values in groups.items():
            n=sum(v['total_customers'] for v in values)
            score=sum(v['total_marketplace_customer_utility'] for v in values)/n
            lines.append(f'| {campaign.name}/{arm} | {len(values)} | {n} | {score:.3f} | '
                f'{sum(v["customers_with_needs_met"] for v in values)}/{n} | '
                f'{sum(v["customers_who_made_purchases"] for v in values)}/{n} | '
                f'{sum(v["transaction_summary"]["invalid_proposals_purchased"] for v in values)} | '
                f'{sum(v["failed_llm_calls"] for v in values)} |')
        status=campaign/'status.json'
        if status.exists():lines+=['',campaign.name+' 状态：`'+status.read_text().replace('\n',' ')+'`','']
    lines+=['', '## 下一步', '',
      '先审计三组端到端轨迹、信息与预算对齐、失败原因和实际资源用量；通过后再冻结版本，扩到官方较大餐饮与 contractors 场景。保留新场景作测试，不在测试结果出来后追调参数并仍称其为盲测。',
      '如需要回到价格谈判，需要另外定义并明确标注扩展环境，不能改官方卖方规则后仍称原生 benchmark。', '',
      '## 代码与复现', '',
      '- 策略：`framework/marketplace/bpg_v0.py`。',
      '- 单次市场运行：`tools/marketplace/run_pilot.py`。',
      '- 有限试运行与代码快照：`tools/marketplace/supervise_pilot.py`。',
      '- 汇总报告：`tools/marketplace/summarize_pilot.py`。',
      '- 环境：`/work5/qixint/venvs/magentic-bpg`；依赖版本保存在每次 campaign 的 `dependencies.txt`。',
      '- 原始数据、SQLite 事件库、动作/证据/调用日志：`runs/magentic_migration_20261113/`。', '',
      '单次复现（需要本地模型服务，输出目录必须不存在）：', '', '```bash',
      'cd /work5/qixint/negotiation_final',
      '/work5/qixint/venvs/magentic-bpg/bin/python tools/marketplace/run_pilot.py \\',
      '  --arm bpg --seed 2026111301 --out runs/magentic_manual_new \\',
      '  --endpoint http://127.0.0.1:8043/v1', '```','']
    REPORT.write_text('\n'.join(lines))
    print(REPORT)


if __name__=='__main__':
    import sys
    import time
    if '--watch' in sys.argv:
        # Finite report updater, independent of model ownership and evaluation.
        for _ in range(240):
            main()
            status=RUNS/'pilot_r1/status.json'
            if status.exists() and json.loads(status.read_text())['stage'] in ['complete','needs_attention']:
                break
            time.sleep(30)
    else:
        main()

"""Compose a story-first Markdown report; preserve all experiment artifacts."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'docs/shared/2026-11-07_BPG完整Wrapup报告_CN.md'
OUT = ROOT / 'docs/shared/2026-11-08_BPG_Wrapup_框架与Story版_CN.md'
FRONT = ROOT / 'tools/wrapup_20261108/story_cn.md.in'
RUN = ROOT / 'runs/llama_os_control_20261107'


def build():
    status = json.loads((RUN / 'status.json').read_text())
    stats = json.loads((RUN / 'paired_analysis.json').read_text())
    audits = json.loads((RUN / 'audits.json').read_text())
    assert status['stage'] == 'complete' and status['completed_new_formal'] == 42
    formal = [a for a in audits if a['phase'] == 'formal']
    assert len(formal) == 3 and all(a['passed'] and a['tasks'] == 14 for a in formal)
    old = OLD.read_text()
    results = old.split('## 5. ', 1)[1].split('## 13. ', 1)[0]
    results = '## 5. ' + results
    results = results.replace('计划 42 新增；BPG/OG 各复用 42', '42 新增已完成；BPG/OG 各复用 42')
    results = results.replace('已结束 18/42 局，其中完整批次通过审计 14/42 局；状态 formal', '42/42 局已完成；三个种子均通过审计')
    g = status['groups']
    p = stats['primary']
    lo, hi = p['exploratory_ci95']
    llama = f'''### 8.3 Llama OS 最终匹配对照：已完成

三个种子各 14 任务，共 42 局 OS v4 正式对照全部通过审计，运行错误为 0。BPG 和 OG 各复用同任务、同种子的 42 局冻结结果。

| 方法 | 平均 BuyerScore | 买方输入加输出 tokens（42 局合计） |
|---|---:|---:|
| OS v4 | {g['os_v4']['mean_score']:.3f} | {g['os_v4']['buyer_tokens']:,} |
| 冻结 BPG v1_probe | {g['v1_probe']['mean_score']:.3f} | {g['v1_probe']['buyer_tokens']:,} |
| 公平 OG | {g['og_handshake']['mean_score']:.3f} | {g['og_handshake']['buyer_tokens']:,} |

预声明的 11 场景簇主分析中，BPG−OS = **{p['mean_delta']:+.3f}**，探索性 95% 区间 **[{lo:.3f}, {hi:.3f}]**，精确 sign-flip p={p['exact_sign_flip_p']:.4f}。将本次与此前九项场景比较一起做十项敏感性校正，Llama 的 Holm p={stats['joint_family10_sensitivity_holm_p']:.1f}。原九项主分析保留，不用新增比较悄悄替换原检验家族。

**对 story 的影响：**BPG 对 OS 有均值优势，但没有确认统计上稳定的跨模型族优势；公平 OG 的均值仍最高。BPG 在线买方 tokens 远少于 OS，但多于 OG，而且未计离线成本，不能据此声称总体效率最优。

Llama 未参与相应离线拟合，但项目此前已经观察过其输出。因此这是冻结版本的匹配基线补充，不是首次盲测一个从未观察过的模型；没有用 Llama 数据重新拟合，也没有根据这次结果重新挑 BPG 版本。[S11][S23]

'''
    results = re.sub(r'### 8\.3 Llama OS.*?(?=## 9\.)', lambda m: llama, results, flags=re.S)
    closing = '''<a id="writing"></a>

## 13. 论文可以怎样组织

建议引言按四步写：自然语言谈判需要真实策略决策；已有 OS 已经使用候选与对手模拟，因此难点不是是否预测对手；我们显式构造策略、计算后果并锁定执行；实验分别检验系统收益、候选机制和适用边界。

方法章节应展示一轮决策的输入输出、belief 与响应模型的区别、候选日程和评分、滚动重规划、环境适配。以价格谈判给出完整实例，再交代其他协议的变化。不要把未统一实现的共享接口写成已经完成的一个通用算法。

实验章节建议依次回答四个问题：完整系统是否有用；候选与评估器各自做了什么；多卖方及模型变化下是否保留收益；相对强规则基线的收益、资源和训练成本如何。将负结果放在对应问题下，而不是在最后一页统一淡化。

| 论文位置 | 建议放什么 | 需要避免的推论 |
|---|---|---|
| 主方法 | BPG 的实际决策流程与参数化策略搜索 | 三模块拆分本身就是全部新意 |
| 主结果 | Simple/Arena 本地 OS、OG 与系统结果 | 精确复现了全部原论文绝对分数 |
| 机制分析 | 固定候选/评估器，固定后续策略与表达 | 整体提升中某个固定百分比来自 planner |
| 外部验证 | AgenticPay 最终三设置、多商品、Llama | 所有拓扑、卖方都胜出 |
| 成本与失败分析 | 在线 token、早成交轨迹、拟合依赖、公平 OG | 减少在线 tokens 就证明总成本更低 |
| 附录或边界研究 | ANL、无离线拟合、历史联合版本和 RL 探索 | 复杂 belief 或规划在任何任务都更好 |

本文不主张“首次 opponent modeling + best-of-N”“免训练”“预算公平地击败充分训练 RLVR”，也不把均值接近 OG 写成统计等效。

## 14. 目前收尾状态与是否还要实验

本轮约定的 AgenticPay 三设置强对照及 Llama OS 匹配补充均已完成。ANL 的训练研究与同参数重复性复核也已有结果。就这些已约定队列而言，已没有等待完成的实验。

当前优先工作是按主张整理方法、训练数据、版本与协议说明，把最终 Llama 结果和场景聚类敏感性写进论文，再决定是否有必要扩大实验。

| 想主张的内容 | 当前证据状态 | 如需加强，应该补什么 |
|---|---|---|
| 当前结构化候选方案比 OS 候选有用 | 一个受控研究有支持 | 若要独立归因于表示而非数量，匹配候选数量与计算预算 |
| 所有设置都相对同版 OS 有优势 | 不成立，OS 版本有差异且部分比较不显著 | 统一 v4 的两组需 84 局；不能保证结论变显著 |
| 多商品也稳定胜过 OS | 当前主要是 OG 对照 | 冻结版本与多商品匹配 OS |
| 最终版本覆盖全部 56 多卖方任务 | 尚未全覆盖 | 补剩余拓扑及强对照；多买方另需明确 focal-agent 协议 |
| 完全未见卖方上稳定泛化 | Llama 均值正差但证据不足，且此前已观察模型 | 预先封存新的对手和场景，不用测试结果调参 |
| AgenticPay 的 belief 本身带来收益 | 未得到清晰因果支持 | 同状态、候选、后续策略下控制预测来源或 belief |

这些是不同主张对应的条件性补充，不是一份要求全部启动的新实验清单。本次仅更新报告，没有开启新的调参或实验队列。先确认论文定位，再决定其中哪项是目标投稿真正需要的证据。

## 15. 以 Story 为主的导师汇报讲法

建议用约 20 分钟，先建立问题和方法，再用最少的结果支持逻辑，详细表格留作问答。

| 时间 | 讲什么 | 可以直接说的话 |
|---|---|---|
| 0–2 分钟 | 研究问题 | “买方知道对方可能让步，还需要决定现在接受还是继续压价。我们研究的是预测怎样进入真实的动作选择。” |
| 2–7 分钟 | 框架与一个决策 | “我们先更新对卖方的判断，再比较报价和让步日程，选好动作后再生成语言。下一轮用真实回复重新规划。” |
| 7–11 分钟 | 系统与机制 | “Simple 和 Arena 有本地 OS 对照收益。进一步固定评估器换候选有帮助，只换评估器没有优势，所以目前最强解释在候选构造。” |
| 11–15 分钟 | 外部多卖方结果 | “AgenticPay 对 Direct 和部分 OS 设置有收益，但公平 OG 很强。Llama 的 OS 已补完，BPG 均值更高、区间仍跨零。” |
| 15–17 分钟 | 失败边界 | “有好候选也会估错；BPG 在同样收到 120 报价时接受，OG 继续谈到 90。ANL 也表明更复杂模型不自动更好。” |
| 17–20 分钟 | 决定论文范围 | “我们希望以结构化搜索和可执行规划为主线。需要确认现有候选机制证据是否够、ANL 放哪里，以及哪些更强主张应舍弃。” |

### 15.1 老师可能追问的四个问题

**“既然 belief 没有普遍增益，为什么还叫 BPG？”**

Belief 是方法接口，不是先验保证每种实现都提高收益。系统仍需一种预测来评价计划；现在的证据说明预测与决策要联合检验，不能只靠预测精度论证系统贡献。论文保留完整系统，但将模块独立收益按实验范围报告。

**“这是不是仅仅多枚举了一些动作？”**

显式候选覆盖确实是目前最直接的机制证据。完整方法还包括后续策略评价和执行约束，但现有实验没有严格排除候选数量/预算的影响。若这是投稿最关键的质疑，匹配规模的候选实验比继续盲目加卖方 seed 更对题。

**“OG 这么强，为什么不直接用 OG？”**

在当前 AgenticPay 条件下，OG 是很有竞争力的选择，应如实承认。Simple 有 BPG 超过 OG 的结果，多卖方则还没有稳定优势。研究价值是识别何时预测搜索值得投入、何时规则已经够用；不能由框架复杂度推导部署优势。

**“你们到底通用了什么？”**

共享的是预测—候选评价—执行的职责划分和可检查决策方式；有共享代码，也有环境专用规划器、收益和协议。我们提供跨环境适配证据，而不是声称一个不变策略已经解决所有多买多卖情形。

### 15.2 希望会后确定的三件事

1. 是否认可“结构化策略搜索与可执行规划”为论文主线，而不要求 belief 在每个环境独立显著。
2. 是否需要补候选数量/预算匹配，或者其他直接影响核心归因的实验。
3. AgenticPay 与 ANL 分别承担多大篇幅，以及哪些跨环境、未见卖方和低成本主张应收窄。

<a id="sources"></a>

## 16. 代码、数据和证据索引

以下入口对应本文第 2 节的实际实现。源码用于理解机制；复现实验应以相应 manifest 和冻结归档为准，不假设当前工作树等于所有历史版本。

| 内容 | 代码入口 |
|---|---|
| Simple 的 belief、reader、校准与决策调用 | [agent.py](/work5/qixint/negotiation_final/framework/bpg/agent.py)、[belief.py](/work5/qixint/negotiation_final/framework/bpg/belief.py) |
| 卖方接受/还价响应模型 | [seller_model.py](/work5/qixint/negotiation_final/framework/bpg/seller_model.py) |
| 报价日程、预期价值、接受与继续比较 | [planner.py](/work5/qixint/negotiation_final/framework/bpg/planner.py) |
| 语言表达与金额校验 | [generator.py](/work5/qixint/negotiation_final/framework/bpg/generator.py) |
| AgenticPay 核心状态、响应模型和评分 | [agenticpay_paper.py](/work5/qixint/negotiation_final/framework/bpg/agenticpay_paper.py) |
| 公开线程适配、扩展候选与确认 | [ap_research_20261103.py](/work5/qixint/negotiation_final/framework/ap_research_20261103.py) |
| 最终半预算开局变体及保留的中间版本 | [ap_refinement_20261104.py](/work5/qixint/negotiation_final/framework/ap_refinement_20261104.py) |
| OG 与 OS 本地基础实现 | [agenticpay_baselines.py](/work5/qixint/negotiation_final/framework/bpg/agenticpay_baselines.py) |
| 候选/评估器机制实验 | [os_mechanism_20261101.py](/work5/qixint/negotiation_final/tools/os_mechanism_20261101.py) |
| ANL 训练与规划扩展 | [anl_fitted_20261104.py](/work5/qixint/negotiation_final/framework/anl_fitted_20261104.py)、[anl_continuation_20261104.py](/work5/qixint/negotiation_final/framework/anl_continuation_20261104.py) |

历史文档可能包含后来被修正的进度或主张。当前汇总数字以本报告及其引用的最终统计 JSON 为准；保留旧报告是为了可追溯，不是将旧结论全部继承。

'''
    sources = old[old.index('[S01] [架构、训练来源'):]
    sources = sources.split('本报告没有把相关工作', 1)[0]
    sources += '[S23] [Llama OS 最终配对统计](' + str(RUN / 'paired_analysis.json') + ')；[三个种子协议审计](' + str(RUN / 'audits.json') + ')\n'
    text = FRONT.read_text() + results + closing + sources
    assert '18/42' not in text and '状态 formal' not in text
    assert all(f'## {i}. ' in text for i in range(1, 17))
    for path in re.findall(r'\]\((/[^)]+)\)', text):
        assert Path(path).exists(), path
    ids = set(re.findall(r'<a id="([^"]+)">', text))
    assert all(x in ids for x in re.findall(r'\]\(#([^)]+)\)', text))
    OUT.write_text(text)
    evidence = ROOT / 'runs/wrapup_story_20261108'
    evidence.mkdir(exist_ok=True)
    paths = [FRONT, OLD, RUN / 'status.json', RUN / 'paired_analysis.json', RUN / 'audits.json']
    (evidence / 'manifest.json').write_text(json.dumps(dict(
        report=str(OUT), report_sha256=hashlib.sha256(OUT.read_bytes()).hexdigest(),
        sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        experiments_modified=False, earlier_pdf_ppt_updated=False), ensure_ascii=False, indent=2))
    print(json.dumps(dict(report=str(OUT), characters=len(text), sections=16,
                         llama_episodes=42, local_links_verified=True), ensure_ascii=False))


if __name__ == '__main__':
    build()

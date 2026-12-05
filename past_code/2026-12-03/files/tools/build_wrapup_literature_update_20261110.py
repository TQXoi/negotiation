"""Build a literature-aware briefing from frozen evidence; no experiment mutations.

Preserves the earlier package and its September 30 _new template lineage.
PPTX and PDF preview use the same editable layout source, not an Office renderer.
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import re

import build_wrapup_package_20261107 as base
import build_wrapup_update_20261110 as prior

OriginalDeck = base.Deck
ROOT = base.ROOT
OUT = ROOT / 'runs/wrapup_literature_20261110'
PPT = base.DECKDIR / '2026-11-10_BPG_Wrapup_Literature_Updated_EN.pptx'
REPORT = base.SHARED / '2026-11-10_BPG完整报告_文献与最新结果版_CN.md'
NOTES = base.SHARED / '2026-11-10_BPG_Wrapup_文献更新版_中文讲稿_CN.md'
LIT = base.SHARED / '2026-11-10_Negotiation相关工作全面核查与对比建议_CN.md'
AUDIT = base.SHARED / '2026-11-10_BPG_实现细节与Baseline审计_CN.md'
base.BUILD = prior.BUILD = OUT
base.PPT = PPT
base.PREVIEW = PPT.with_suffix('.pdf')
base.NOTES = NOTES

REFS = {
    'L01': ('ASTRA, EMNLP 2025', 'https://aclanthology.org/2025.emnlp-main.821/'),
    'L02': ('BOND, arXiv 2026', 'https://arxiv.org/abs/2605.04507'),
    'L03': ('Preference Estimation, Findings ACL 2026', 'https://aclanthology.org/2026.findings-acl.1398.pdf'),
    'L04': ('BEDA, AAMAS 2026 extended abstract', 'https://www.ifaamas.org/Proceedings/aamas2026/pdfs/ZJJG5330.pdf'),
    'L05': ('TERMS-Bench, arXiv 2026', 'https://arxiv.org/abs/2605.13909'),
    'L06': ('GLEE hybrid solver, arXiv 2026', 'https://arxiv.org/abs/2610.37397'),
    'L07': ('MERIT / ICL-MF, ACL 2026', 'https://aclanthology.org/2026.acl-long.1155/'),
    'L08': ('RLVR negotiation, arXiv 2026', 'https://arxiv.org/abs/2604.09855'),
    'L09': ('CANO, arXiv 2026', 'https://arxiv.org/abs/2610.06017'),
    'L10': ('OS, ICML 2026', 'https://proceedings.mlr.press/v306/liu26ef.html'),
    'L11': ('OG-Narrator, Findings ACL 2024', 'https://aclanthology.org/2024.findings-acl.213/'),
    'L12': ('Magentic Marketplace, arXiv 2025', 'https://arxiv.org/abs/2510.25779'),
}
for key, (name, url) in REFS.items():
    base.SOURCES[key] = (name, str(LIT.relative_to(ROOT)))
base.SOURCES.update({
    'I01': ('Implementation and baseline audit', str(AUDIT.relative_to(ROOT))),
    'N06': ('Recovery pipeline final paired analysis', 'runs/ap_recovery_20261110/final_analysis.json'),
    'N07': ('Recovery development selection', 'runs/ap_recovery_20261110/development_selection.json'),
})


def snapshot():
    d = prior.data()
    p = ROOT / 'runs/ap_recovery_20261110'
    d['recovery_analysis'] = json.loads((p/'final_analysis.json').read_text())
    d['recovery_selection'] = json.loads((p/'development_selection.json').read_text())
    audits = json.loads((p/'audits.json').read_text())
    assert d['next']['stage'] == 'complete'
    assert sum(a['tasks'] for a in audits) == 432 and all(a['passed'] for a in audits)
    assert sum(g['completed'] for g in d['next']['groups'].values()) == 432
    assert d['recovery_analysis']['selected'] == 'smooth_response'
    assert d['recovery_analysis']['no_confirmation_selection']
    d['reference_urls'] = REFS
    (OUT/'evidence_snapshot.json').write_text(json.dumps(d, ensure_ascii=False, indent=2))
    return d


def latest_rows(d):
    return [[label] + [f'{d["next"]["groups"][f"confirmation/{block}/{arm}"]["mean"]:.2f}'
                     for arm in ['combined_repair', 'smooth_response', 'og']]
            for label, block in [('Llama seller', 'unseen_seller'), ('Qwen-14B seller', 'primary')]]


def write_report(d):
    old = (base.SHARED/'2026-11-10_BPG_Wrapup_导师汇报更新_CN.md').read_text()
    old = old[old.index('## 0.'):]
    old = old.replace('新的候选/评估器流水线已经启动，尚无完整确认结论。',
                      '候选/评估器流水线也已完成，选定版本在两类卖方上均低于父版，仍没有稳定战胜 OG。')
    start = old.index('### 0.3 ')
    end = old.index('### 0.4 ', start)
    replacement = f'''### 0.3 最新流水线已完成：平滑评估器没有带来确认增益

完成时间：{d['next']['updated_beijing']}。36 个批次审计均通过，432/432 局有效完成，无无效记录；包括12局 smoke、168局开发和252局确认。这些是运行局数，不是432个独立任务。[N04–N07]

同一个 anchored belief 下，分别检验响应概率平滑、增加恢复候选及两者结合。开发阶段两个卖方设置等权平均：平滑评估器61.72、恢复候选61.35、两者结合51.28、组合父版59.22、OG 61.62。按开发结果选择 smooth_response 并冻结，没有根据确认成绩重新选版本。

{base.mdtable(['卖方设置','组合父版','平滑评估版','公平 OG'], latest_rows(d))}

每格为14任务×3seeds，买方为 Qwen-14B。Llama 上平滑版−父版−4.13，探索性95%区间[-19.01,8.87]；相对OG−13.08，区间[-38.95,5.22]。Qwen 上相对父版−2.37，区间[-7.60,0.25]；相对OG+2.28，区间[-14.58,28.59]。四项比较的区间均跨零，Holm校正后均不显著；不显著不表示等效。

Llama 正收益成交：父版24/42、平滑版20/42、OG28/42。平滑版总体成交26/42，父版32/42、OG33/42。平均收益和成交表现都不支持将该研究版本替换为主版本。

**结论：**开发均值稍好没有转化为确认优势。不能说“找到了问题，所以修复成功”；候选恢复版本也只有开发结果，不能拿它在某一块的最高开发分代替冻结确认。本轮不是新的卖家盲测，11个场景簇的配对分析保留原设置。

这一轮结果与前两轮使用不同 seeds；不能拿本表 OG 与上一表 BPG 交叉排名。所有中间版本、候选和负结果仍归档。现有这条流水线已结束，本次材料更新没有开启新实验。

'''
    old = old[:start] + replacement + old[end:]
    start = old.index('### 0.4 ')
    end = old.index('**阅读路线：**', start)
    old = old[:start] + '''### 0.4 本次向导师讨论的重点

“我们补查了结构化谈判、概率对手模型和 RL 文献。三模块架构已有明确先例，准确 belief 不保证收益也不是独有发现。现有结果支持部分系统收益和一个候选覆盖机制，但 AgenticPay 仍未稳定胜过公平 OG；三轮追加改进也没有改变这个结论。希望确认论文能否围绕具体策略搜索及其适用边界展开，以及是否优先补忠实 ASTRA、作者版 ICL-MF 和匹配预算的候选实验。我们不把扩大 benchmark 数量当作关键对照的替代。”

本文把文献层面的必要讨论、实验层面的必要对照和候选扩展环境分开。完整实现见第二部分，文献和最小追加矩阵见第三部分。所有未运行的方案均为建议，不是已有成绩。

原冻结主版本与后续研究版本分别报告。下列第1–16节保留各自实验协议；第0节是最新追加结果。

''' + old[end:]
    old = old.replace('最新数字及进行中的实验见第0节。', '最新完成结果见第0节；当前队列已结束。')
    old = old.replace('11月9–10日两轮追加改进均未证明稳定战胜公平OG。', '11月9–10日三轮追加研究均未证明稳定战胜公平OG。')
    old = old.replace('**贡献一：把对手预测接入显式、可执行的策略搜索。**',
                      '**待定位贡献一：一个可复现的具体策略搜索实现。** 三模块组合与工具化报价已有 ASTRA/GLEE 等先例，本项目需解释具体候选参数化和后续策略评估的增量。')
    old = old.replace('**贡献二：把系统收益与模块归因分开验证。**',
                      '**待定位贡献二：本任务上的受控机制证据。** 组件替换与 belief-action 分离已有 BOA/BOND/TERMS 等前史；本项目新增价值应由实际干预设计和发现支持。')
    old = old.replace('**贡献三：给出跨协议应用及适用边界。**',
                      '**待定位贡献三：明确训练成本与适配边界的外部验证。**')
    old = old.replace('其中第二项是当前最直接的机制证据；第三项是一组有正有负的外部验证，不能包装成全面胜出。',
                      '这些是待与导师确认的贡献候选，不是新意已被证明的声明。第二项是当前最直接的机制证据，但还需排除候选数量/计算预算影响；第三项不能包装成全面胜出。')
    old = old.replace('已有 OS 已经使用候选与对手模拟，因此难点不是是否预测对手；',
                      '已有 OS、ASTRA、BOND、GLEE 等覆盖对手预测与结构化决策，TERMS 已研究预测与控制分离；')
    old = old.replace('当前优先工作是按主张整理方法、训练数据、版本与协议说明，把最终 Llama 结果和场景聚类敏感性写进论文，再决定是否有必要扩大实验。',
                      '最新432局修正队列也已完成。当前优先补充的是忠实结构化方法对照、强效用提示与候选预算控制；这些是建议而非已启动队列。ASTRA 在 Simple 为价格适配，AP 实现只是轻量近似，不能认为原版对照已经齐全。')
    old = old.replace('本次仅更新报告，没有开启新的调参或实验队列。',
                      '本次只更新材料，没有开启新的调参或实验队列；详见第三部分最小追加实验矩阵。')
    old = old.replace('是否认可“结构化策略搜索与可执行规划”为论文主线，而不要求 belief 在每个环境独立显著。',
                      '在 ASTRA/GLEE/BOND/TERMS 等先例下，具体策略搜索与机制证据是否仍构成足够清晰的研究贡献。')
    old = old.replace('是否需要补候选数量/预算匹配，或者其他直接影响核心归因的实验。',
                      '是否优先补忠实 ASTRA、作者版 ICL-MF，以及候选数量/预算匹配；RL 主张是否收窄。')
    old = old.replace('Llama 均值正差但证据不足，且此前已观察模型',
                      '原冻结 BPG 相对 OS 均值正差但证据不足；相对 OG 未占优，且此前已观察模型')
    old = old.replace('| 2–7 分钟 | 框架与一个决策 | “我们先更新对卖方的判断，再比较报价和让步日程，选好动作后再生成语言。下一轮用真实回复重新规划。” |',
                      '| 2–7 分钟 | 框架与相关工作 | “先比较报价和后续日程，再生成语言；但 ASTRA/GLEE 已有相近架构，所以我们的差异必须落在具体搜索实现和受控证据。” |')
    old = old.replace('| 15–17 分钟 | 失败边界 | “有好候选也会估错；BPG 在同样收到 120 报价时接受，OG 继续谈到 90。ANL 也表明更复杂模型不自动更好。” |',
                      '| 15–17 分钟 | 最新确认与失败边界 | “最新432局已完成，平滑评估器在两个卖方设置均低于父版。开发领先没有转化为确认优势；保留原冻结版。” |')
    old = old.replace('| 17–20 分钟 | 决定论文范围 | “我们希望以结构化搜索和可执行规划为主线。需要确认现有候选机制证据是否够、ANL 放哪里，以及哪些更强主张应舍弃。” |',
                      '| 17–20 分钟 | 决定论文范围 | “候选机制能否构成核心贡献？是否先补忠实ASTRA、作者ICL-MF和预算匹配？哪些主张应舍弃，而不继续堆benchmark？” |')
    old = old.replace('## 3. 与 OS、OG 的关系和真正需要解释的差别',
                      '## 3. 与 OS、OG 的关系和真正需要解释的差别\n\n**文献更新：**不能只与 OS/OG 区分。ASTRA 已结合对手理解与报价优化，BOND 研究概率 belief 和决策，GLEE 使用贝叶斯模型、求解器和话术组合。完整关系与链接见第三部分。Simple ASTRA-price 与 AP ASTRA-like 的实现层级不同，不能混称原版复现。')
    old = old.replace('## 4. 从研究问题到证据的完整 Story',
                      '## 4. 从研究问题到证据的完整 Story\n\n**更新后的研究问题：**在已有模块化谈判框架基础上，具体候选覆盖、后续策略、评估器和执行约束如何共同改变收益，哪些作用能迁移？不以“三模块”或“预测更准未必收益高”作为独立首次贡献。')
    header = f'''# BPG 完整中文报告：框架、实验证据、相关工作与 Wrapup 决策

材料生成：{d['cutoff']}（北京时间）。最新研究队列于 {d['next']['updated_beijing']} 完成。本版保留旧报告和旧 PPT，新增完整文献定位与最新432局确认结果。

配套：[英文 PPT]({PPT})、[逐页中文讲稿]({NOTES})、[英文幻灯片 PDF 预览]({PPT.with_suffix('.pdf')})、[69项文献表]({base.SHARED/'2026-11-10_Negotiation相关工作文献清单_CN.md'})。

**阅读顺序：**第一部分用于导师讨论，先读第0、1、4、14节；第二部分解释 belief 变量、函数、候选与训练；第三部分逐项解释相关工作重合、baseline 选择及追加实验。各结果属于不同冻结批次，不横向拼接最优分数。

## 第一部分：研究故事与全部实验结果

'''
    technical = AUDIT.read_text()
    technical = technical[technical.index('## 1.'):]
    technical = technical.replace(
        '| Zeng–Sycara 风格 Bayes / ASTRA 等 | 本地传统策略适配，见 classical_baselines | 辅助对照，不等于逐字复现原始系统全部细节；不同实验的覆盖不同 |',
        '| Zeng–Sycara 风格 Bayes | 本地传统策略适配，见 classical_baselines | 辅助对照，须披露假设与适配 |\n'
        '| ASTRA-price（Simple） | 对手估计、阶段推理和报价优化的价格任务适配；不是普通经典让步函数 | 原多议题 LP 在单价格任务退化；必须标 price-adapted |\n'
        '| ASTRA-like（AgenticPay） | 轻量对手估计＋规则报价；源码明确声明不是原版 | 不能作为已公平比较 ASTRA 原系统的证据 |')
    literature = LIT.read_text()
    literature = literature[literature.index('## 1.'):]
    # Keep the full technical audit and literature analysis accessible in one file.
    technical = re.sub(r'^(#{2,5}) ', lambda m: '#'+m[1]+' ', technical, flags=re.M)
    literature = re.sub(r'^(#{2,5}) ', lambda m: '#'+m[1]+' ', literature, flags=re.M)
    text = header + old
    text += '\n\n## 第二部分：实现细节与 Baseline 审计\n\n以下按实际代码解释变量、公式、候选、训练和环境差异；不将设计目标写成已经实现的功能。\n\n'+technical
    text += '\n\n## 第三部分：相关工作、必须对比的方法与实验取舍\n\n检索截至2026-11-10；69项清单覆盖不同核查深度，并非全部已全文复现。下文建议未自动转为实验。\n\n'+literature
    text += '\n\n## 新增证据索引\n\n'
    for k in ['N04','N05','N06','N07','I01']:
        title, path = base.SOURCES[k]
        text += f'- [{k}] [{title}]({ROOT/path})\n'
    REPORT.write_text(text)


class LiteratureDeck(OriginalDeck):
    def page(self, title, kicker, notes, sources):
        if title == 'Evidence is organized by question':
            self.literature_pages()
        if title == 'The paper story should match the strongest evidence':
            self.latest_pages()
            title = 'Agree on the claim before expanding the benchmark suite'
            notes = ('这里希望老师决定的是论文贡献，而不是再开多少实验。三模块和 belief 与决策分离已有先例；我们最有希望的证据是具体候选搜索及受控机制，'
                     '但仍需更强结构化对照和预算控制。建议优先忠实 ASTRA 与作者版 ICL-MF。只有保留优于训练方法的主张时才需要完整 RLVR。'
                     '最新432局没有成功，不替换原冻结主版本。请老师确认是否以机制和边界为主线，以及停止继续调参的标准。')
            sources = ['S08','N06','L01','L07']
        notes = notes.replace('Llama OS正在补齐，状态以本页快照为准。',
                              'Llama OS已完成。最新432局修正也已完成，仍未证明稳定胜过OG。文献更新要求重新审视贡献。')
        notes = notes.replace('查看实时Llama报告，不要为得到更高分重复运行已完成批次。',
                              '所有已列队列均有完成快照，不要为得到更高分重复运行已完成批次。新增建议未开跑。')
        if title == 'Llama transfer remains a difficult boundary':
            notes = notes.replace('OS对照的状态动态读取快照，未完成前不拿部分均值与完整三种子并排。',
                                  '匹配OS已完成；以下为完整42局结果，不能混入后续调参批次。')
        if title == 'AgenticPay: the final matched comparisons':
            title = 'AgenticPay: original frozen comparisons'
        if title == 'One-minute summary':
            notes += ' 这些是本地证据，不是统一SOTA。文献显示框架组合已有先例，我们需要确认具体算法和实验增量。'
        if title == 'One buyer, three responsibilities':
            notes += ' 底价分布描述当前对手，response model描述给定动作会怎样回应。两者不是同一件事。这个模块划分不是新意本身。'
        if title == 'Candidate coverage has the clearest mechanism evidence':
            notes += ' 还不能排除候选数量和计算预算的影响，也不能把一次局部干预外推为全部环境的贡献分解。'
        if title == 'Traceable artifacts, not an aggregate leaderboard':
            sources = ['N06','N07','I01','L01']
        return self.newpage(title, kicker, notes, sources)

    def newpage(self, title, kicker, notes, sources):
        OriginalDeck.page(self, title, kicker, notes, sources)
        urls = [f'{k}: {REFS[k][0]} — {REFS[k][1]}' for k in sources if k in REFS]
        if urls:
            self.s.notes_slide.notes_text_frame.text += '\n\nLiterature:\n'+'\n'.join(urls)
        return self.s

    def text(self, text, *args, **kwargs):
        # Suppress the bottom metadata row in both editable slides and PDF.
        y = args[1] if len(args) > 1 else kwargs.get('y', 0)
        if y >= 7.0:
            return None
        replacements = {
            'Full-system gains are supported. A universal belief advantage is not.':
                'Local gains exist. The contribution must go beyond the three-module architecture.',
            'Position the paper around reliable decisions, with explicit limits.':
                'Test a specific decision mechanism; do not claim an architecture first.',
            'Separate prediction, structured plan search and executable language.\n\nShow system gains and controlled candidate-coverage evidence.':
                'Specify the candidate and continuation search.\n\nTest its contribution beyond existing structured negotiators.',
            'Finish the matched Llama OS control.\n\nDecide whether ANL belongs in the main paper or appendix.\n\nDo not promise universal wins.':
                'Prioritize faithful ASTRA and ICL-MF.\n\nMatch candidate and compute budgets.\n\nKeep ANL as a boundary study.',
            'Ready for a scope / story discussion; complete the remaining control honestly.':
                'Latest repairs did not establish a win. Choose the smallest decisive next study.',
            'Chinese wrapup report, editable DOCX and PDF.\nChinese speaker notes for every slide.\nEvidence snapshot, table CSV, paired statistics and source hashes.':
                'Complete Chinese Markdown report and per-slide speaker notes.\n69-item literature registry with verification levels.\nFrozen evidence snapshot and paired statistics.',
        }
        return OriginalDeck.text(self, replacements.get(text,text), *args, **kwargs)

    def literature_pages(self):
        self.newpage('Structured negotiation already has strong precedents','Related work / Architecture and strategy',
            '先把新意边界说明白。OG已经把价格和话术分开，ASTRA把对手理解和工具报价优化结合，GLEE更直接使用贝叶斯对手模型、数值求解器和LLM话术。'
            '所以不能说我们第一次提出这三个模块。这里不是承认项目没有价值，而是把需要证明的差异具体化：搜索了哪些策略、用什么响应模型评分、怎样保证合法执行、在什么条件下产生收益。'
            'OS已确认是ICML2026正式论文，ASTRA为EMNLP2025；GLEE按预印本介绍，不抬高发表状态。',
            ['L10','L11','L01','L06'])
        self.table(['Work','Existing contribution','Implication for BPG'],[
            ['OG / OS','Offer control / opponent rollouts','Neither locking nor BoN is new'],
            ['ASTRA','Opponent reasoning + offer optimization','Need a faithful structured rival'],
            ['GLEE hybrid solver','Bayesian model + solver + language','Three modules are not a novelty claim']],
            widths=[2.65,4.60,4.95],rowh=1.10,size=16)
        self.text('Earlier foundations: BOA component analysis; strategy / language separation; CICERO.',.73,6.00,11.8,.28,14,color=base.MUTED)
        self.takeaway('State the algorithmic difference, not just the names of the modules.')

        self.newpage('Belief quality and decision quality are already distinct questions','Related work / Prediction and control',
            'BOND维护概率偏好并蒸馏，但主要结果来自离线对话重放，不能直接与我们的在线利润比较。它还发现改动学生显式posterior很少改变动作。'
            'TERMS通过oracle posterior和真实类型干预检验预测与控制，发现准确belief不一定带来收益。Preference Estimation已有语言证据概率融合，BEDA已有belief约束战略动作。'
            '因此我们的增量不能只说更显式或更可解释，而应展示闭环中哪种候选和评估组合改变了行为及收益。',
            ['L02','L03','L04','L05'])
        self.table(['Work','What it establishes','Important boundary'],[
            ['BOND','Explicit posterior and belief-action audits','Main results: turn-level replay'],
            ['Preference Estimation','Language evidence + Bayesian updating','Multi-party preference estimation'],
            ['BEDA','Belief constraints on strategic acts','Not a price-plan optimizer'],
            ['TERMS-Bench','Oracle information vs realized utility','Fixed policy, not an LLM seller']],
            widths=[3.0,4.65,4.55],rowh=.87,size=16)
        self.takeaway('A new payoff mechanism needs evidence beyond a more accurate belief.')

        self.newpage('A defensible research question is more specific','Positioning / Proposed, not established novelty',
            '建议用这个问题组织后半段：候选覆盖、后续策略、评估器和执行约束分别起什么作用？当前最直接证据来自Arena固定因素实验，但数量和计算预算尚未完全排除。'
            'Simple与Arena有系统收益，AgenticPay有强OG边界，ANL说明复杂模型不自动占优。这些结果可以组成机制研究；是否足以成为目标会议贡献，仍要看更强对照后的差异。'
            '要避免把负结果重新命名成贡献，也避免把文献共同的问题写成我们的首次发现。', ['S08','N06','L01','L05'])
        self.text('Which candidate plans, response estimates and execution rules\nactually change bargaining utility?',.74,1.70,11.8,1.18,27,True)
        self.box('Evidence we have','Local system gains.\nOne controlled candidate study.\nDocumented transfer failures.',.55,3.25,5.97,2.55,base.TEAL)
        self.box('Evidence still needed','Faithful structured baseline.\nCandidate / compute controls.\nA genuinely held-out test.',6.78,3.25,5.97,2.55,base.AMBER)
        self.takeaway('The paper contribution remains a hypothesis to substantiate, not a rebranding.')

        self.newpage('Add decisive controls, not every published method','Experiment priorities / Proposed work only',
            '新增方法建议控制在两类。第一是忠实ASTRA：Simple已有价格适配，但多议题LP会退化；AgenticPay的同名实现明确是轻量近似，所以不能当原版已经比过。'
            '第二是作者ICL-MF提示，让模型自己按效用推理，检验复杂模块是否超过一个好的prompt。BOND和TERMS必须讨论，但不是都要硬塞进AgenticPay。'
            '若论文说比训练更好，完整同预算RLVR就必须补；若不保留该主张，可如实报告小预算RL探索，不必重训所有RL论文。', ['I01','L01','L07','L08'])
        self.table(['Priority','Comparison','Purpose'],[
            ['Keep','Direct / fair OG / OS / frozen BPG','Preserve the matched core evidence'],
            ['Add first','Faithful ASTRA; author ICL-MF','Structured rival; strong prompt control'],
            ['Control','Candidate count + compute budget','Separate representation from resources'],
            ['Conditional','Properly trained RLVR','Required only for training-superiority claims']],
            widths=[2.1,5.0,5.1],rowh=.90,size=16)
        self.takeaway('The AP ASTRA-like approximation is not a reproduction of ASTRA.')

    def latest_pages(self):
        d = self.data
        self.newpage('Dynamic prediction: improvements did not generalize reliably','Nov 9 cohort / Completed; 684 audited episodes',
            '这张表保留原动态版的三种子结果。Qwen两组相对v1均值提高约4分，Llama下降。多商品比OG均值高3.93，但区间跨零。'
            '684局包括开发和smoke，不能当成独立测试场景。我们不跨批次拼接最好值。这一轮提示可能存在响应模型失配，但还不能凭平均退步定位因果。', ['N01'])
        self.table(['Setting','BPG v1','Dynamic','Fair OG'],prior.rows9(d),widths=[4.1,2.7,2.7,2.7],rowh=.90,size=18)
        self.text('Each cell: 14 tasks x 3 seeds. All six paired intervals include zero.\nMulti-product vs OG: +3.93; 95% interval [-7.35, 21.43].',.73,5.50,11.8,.74,18)
        self.takeaway('Report the mixed transfer results; do not select the most favorable setting.')

        self.newpage('Anchoring the belief did not establish a repair gain','Nov 10 first cohort / Completed; 516 audited episodes',
            '这轮组合修正解决了两个已定位的假设问题：失败接受后的报价漂移，以及过分相信卖方低报价。确认结果Llama只比动态父版高0.84，仍比OG低8.35；Qwen略低于动态父版。'
            '六个确认区间都跨零。代码中的失配可以确认，修复是否提高收益仍必须以真实交互检验。后面最新流水线继续固定belief，只调整评分和候选。', ['N02','N03'])
        self.table(['Seller','BPG v1','Dynamic','Repair','Fair OG'],prior.rows10(d),widths=[3.4,2.2,2.2,2.2,2.2],rowh=.90,size=18)
        self.text('Llama repair - parent: +0.84 [-14.45, 12.05].\nLlama repair - OG: -8.35 [-34.18, 8.27].',.73,4.65,11.8,.86,19,True,base.AMBER)
        self.takeaway('An identified model mismatch is not proof that its repair improves utility.')

        self.newpage('Why the response model can mis-rank a useful plan','Diagnosis / Mechanism evidence and its limits',
            'Llama在精确接受后经常再改价，而旧模拟失败分支保持价格不变。这是有代码和轨迹支持的失配。'
            '但471次是包含同局重复尝试的动作，不是471个独立案例。同历史重放614次只有93次动作或价格改变，语言变化也会导致后续轨迹不同。'
            '因此不能说全部损失都由belief引起。它支持继续拆开候选与评估器检验，不支持先宣布修复有效。', ['N03','I01'])
        self.box('Observed behavior','471 exact-price attempts on Llama:\n31 repeats; 127 price increases;\n313 decreases.\n\nQwen: 51 / 51 repeat the price.',.55,1.72,5.97,4.23,base.AMBER)
        self.box('Causal limit','Repeated actions are not independent.\n\nOnly 93 / 614 replay decisions\nchange action or price.\n\nBetter prediction need not change policy.',6.78,1.72,5.97,4.23,base.BLUE)
        self.takeaway('Measure the chosen action and realized payoff, not only prediction quality.')

        self.newpage('Latest pipeline: no confirmed gain from the selected evaluator','Completed / 432 valid episodes; 10 Nov 2026, 14:41 CST',
            '这页替换旧PPT的正在运行页。432局全部完成并通过审计。固定anchored belief，只改平滑评估器、恢复候选或二者。'
            '开发中平滑版61.72略高于OG61.62，因而选定并冻结；三种子确认中两类卖方都低于父版。Llama正收益成交父版24、平滑20、OG28，均为42局。'
            'Qwen虽比OG均值高2.28，但区间很宽，不能称稳定优势。四项对比区间跨零；不以确认集重选版本，不替换主版。', ['N04','N05','N06','N07'])
        self.table(['Seller','Repair parent','Smooth evaluator','Fair OG'],latest_rows(d),widths=[3.5,2.9,2.9,2.9],rowh=.90,size=18)
        self.text('vs parent: Llama -4.13 [-19.01, 8.87]; Qwen -2.37 [-7.60, 0.25].\nvs OG: Llama -13.08 [-38.95, 5.22]; Qwen +2.28 [-14.58, 28.59].',.73,4.60,11.8,.88,17)
        self.text('12 smoke + 168 development + 252 confirmation. No confirmation-based reselection.',.73,5.76,11.8,.30,14,color=base.MUTED)
        self.takeaway('All four intervals include zero. Keep the frozen main version and negative results.')

    def implementation_appendix(self):
        self.newpage('What the belief actually stores','Appendix E / SimpleEnv implementation',
            'Simple将卖方底价除以买方预算，离散成116个假设。内存中存对数权重和最近还价证据，均值、分位数、熵都是这条分布的统计量，不是另训的人格参数。'
            '回复的行动、数字和语言标签经过响应模型转成似然，reader再提供是否已高于底价的证据。最新还价槽避免重复计算近似同一信息。'
            'response model是在历史数据拟合的，测试时只更新当前分布。详细函数和代码行链接在中文报告第二部分。', ['I01'])
        self.table(['Object','Stored or computed'],[
            ['Latent variable','r = seller floor / buyer budget; 116 grid points'],
            ['State','log_base + counter_slot; normalized by softmax'],
            ['Observations','Action, counteroffer, language labels, reader evidence'],
            ['Calibration','Temper the update toward the prior; held-out CRPS'],
            ['Summaries','Mean, quantiles, entropy and probability of feasible trade']],
            widths=[3.0,9.2],rowh=.76,size=17)
        self.takeaway('The belief distribution and the action-conditioned response model are different.')

        self.newpage('The planner searches plans; fitting is a separate operation','Appendix F / Candidates, evaluation and training',
            'planner一般没有神经网络权重，也不是主版本中通过RL学出来的。代码枚举当前报价和后续让步日程，响应模型预测接受、还价或退出，再把成交概率与收益相乘求期望。'
            '只执行首步，收到回复后重新规划。增加OG日程不保证会选OG：案例里已经有该候选，却被评分低估。'
            '需要训练的是成本先验、响应分类器、还价分布及部分reader；校准和规则参数在训练或开发数据上选择。单次更新belief与离线拟合不是同一件事。', ['I01','S02'])
        self.box('At decision time','Enumerate legal price schedules.\nPredict accept / counter / exit.\nScore expected deal utility.\nExecute the first action; replan.',.55,1.70,5.97,3.66,base.BLUE)
        self.box('Before evaluation','Fit priors and response functions.\nFit some language / reader evidence.\nSelect calibration and search settings.\nFreeze artifacts before confirmation.',6.78,1.70,5.97,3.66,base.TEAL)
        self.text('Expected plan value = sum over possible deals of probability x utility\n                      + protocol-specific continuation / failure value',.73,5.55,11.8,.65,16)
        self.takeaway('No buyer-LLM fine-tuning is not the same as no training or no development data.')

        self.newpage('Shared decision structure does not mean identical implementations','Appendix G / Environment adapters',
            '这是回答泛用性的关键。Simple是底价网格和响应拟合，Arena复用了主要价格规划核心但要映射其动作协议；AgenticPay有自己的126点底价网格和交易确认，多线程并不等于全市场联合最优。'
            'ANL是有限结构化结果、组合效用和接受估计，没有自然语言generator。共享的是可检查的决策过程与部分代码，不是一个完全不变的策略。'
            '这些差异不否定适配研究，但决定我们应使用transfer with adapters，而不是universal frozen policy。', ['I01','S13'])
        self.table(['Environment','Prediction / planning','What changes'],[
            ['SimpleEnv','116-point cost belief; price schedules','Fitted action / counteroffer models'],
            ['Arena','Price belief and core planner reused','Integer actions; repeated-game protocol'],
            ['AgenticPay','126-point cost belief; per-thread plans','Seller threads, products, confirmation'],
            ['ANL2025','Preference / acceptance; finite outcomes','Combined utility; structured actions']],
            widths=[2.7,4.75,4.75],rowh=.92,size=16)
        self.takeaway('Claim adaptation with explicit interfaces, not a single universal frozen policy.')

        self.newpage('The existing RL runs are exploratory, not a full RLVR comparison','Appendix H / Training baselines',
            '我们确实有RL探索，不是完全没做；但它不是原RLVR的完整复现。已有LoRA和group-relative policy gradient设置的训练预算及优化细节不同，BPG还用了额外历史拟合数据。'
            '不能用这些小预算结果说RL不行。PPDPP、DPDP和DMNA也说明学习planner已有成熟路线，但本轮不需要全训。'
            '若要比较训练路线，优先在最匹配的Simple协议做一个充分训练的RLVR代表，统一模型、训练商品、卖家、总交互预算和checkpoint选择，再评估真正留出的对手。', ['I01','S06','L08'])
        self.box('What we already ran','Small-budget LoRA policy learning.\nGroup-relative policy gradients.\nSome useful early checkpoints.\n\nNot a matched full-paper reproduction.',.55,1.70,5.97,4.21,base.BLUE)
        self.box('When more RL is necessary','Claim: better than training\nor more data-efficient.\n\nThen match total data, interactions,\nbackbone and checkpoint selection.',6.78,1.70,5.97,4.21,base.AMBER)
        self.takeaway('Do not equate a weak training run with a weak learning paradigm.')

        self.newpage('Choose a benchmark for the missing scientific question','Appendix I / Environment expansion',
            '新benchmark不是越多越好。当前AP先补公平矩阵；ANL已经接入，要与对应赛道强代理比。CaSiNo最适合忠实ASTRA或BOND，但不是多卖家。'
            'TERMS适合分离预测和控制，源码状态尚未确认；MagenticMarketplace才是真正多商家选择，但需要搜索和调度adapter。E-CommerceBench把采购混入一年经营，短期不建议整套跑。'
            'CANO已研究并发采购与价格上限，所以不能把多seller任务中的逐线程报价说成新的联合规划。', ['L01','L05','L09','L12'])
        self.table(['Question','Best next use','Caution'],[
            ['Stronger method control','CaSiNo / Simple: ASTRA','Faithful vs price-adapted'],
            ['Prediction vs control','TERMS-Bench','Runnable source not confirmed'],
            ['Multi-merchant choice','Magentic Marketplace','Needs search / scheduling adapter'],
            ['Joint contract utility','Existing ANL2025','Structured, not natural language']],
            widths=[3.5,4.4,4.3],rowh=.91,size=16)
        self.takeaway('Finish decisive controls before adding several large environments.')

        for part, keys in enumerate([['L01','L02','L03','L04','L05','L06'],['L07','L08','L09','L10','L11','L12']],1):
            self.newpage(f'Selected primary references ({part}/2)','Appendix J / Clickable sources; full 69-item registry accompanies report',
                '这一页用于会后查阅。标题、会议状态和链接已核对；预印本按预印本记录。部分OpenReview页面有访问验证，因此采用正式会议或作者页面交叉核验。'
                '完整清单区分正文核查与摘要筛选，公开代码入口不等于本地已跑通。', keys)
            y=1.57
            for key in keys:
                title,url = REFS[key]
                self.text(f'{key}  {title}',.73,y,11.8,.34,17,True)
                sh=self.text(url,.73,y+.36,11.8,.32,12,color=base.BLUE)
                for p in sh.text_frame.paragraphs:
                    for run in p.runs:run.hyperlink.address=url
                y+=.75
            self.takeaway('Primary-source links are in the PPT notes and the Chinese report.')

    def finish(self):
        self.implementation_appendix()
        OriginalDeck.finish(self)
        # Make the standalone script usable without the PPT notes pane.
        route = [1,2,4,5,6,7,8,11,12,14,15,18,28,29]
        header = f'''# 英文 PPT 逐页中文讲稿：文献与最新结果版

对应：[英文PPT]({PPT})、[英文PDF预览]({PPT.with_suffix('.pdf')})、[完整中文报告]({REPORT})。

材料快照：{self.data['cutoff']}（北京时间）。共{self.n}页；主讲到第29页，后面为备用证据与实现/文献附录。

**20分钟路线：**第{ '、'.join(map(str,route)) }页。第1–8页约6分钟建立问题、框架及新意边界；第11、12、14、15、18页约7分钟讲系统、机制与失败例子；第28页约3分钟讲最新完成结果；第29页约4分钟决定论文定位与必要实验。其他结果页供追问，勿逐页堆数字。

**开场建议：**“今天希望确认论文究竟讲什么。我们有部分系统收益和候选机制证据，但最新修正没有稳定胜过OG。文献核查也发现很接近的框架，所以我会先说明已有工作，再解释我们的实验证据及缺口。”

**三个表达边界：**数字属于同一表内冻结批次；不把均值领先说成稳定胜出；不把建议实验说成已经完成。第二部分技术问题可跳到第34–37页。

'''
        sections=[]
        for item in self.notes:
            refs=[]
            for key in item['sources']:
                if key in REFS:
                    title,url=REFS[key];refs.append(f'[{key}: {title}]({url})')
                else:
                    title,path=base.SOURCES[key];refs.append(f'[{key}: {title}]({ROOT/path})')
            sections.append(f'## 第 {item["slide"]} 页：{item["title"]}\n\n**建议讲法：**\n\n{item["notes"]}\n\n**依据：**'+ '；'.join(refs))
        NOTES.write_text(header+'\n\n'.join(sections)+'\n')


def validate(z,d):
    import pymupdf as fitz
    from PIL import Image
    deck=base.Presentation(PPT)
    assert len(deck.slides)==40, len(deck.slides)
    assert len(z.notes)==40
    visible=[]
    for s in deck.slides:
        assert s.notes_slide.notes_text_frame.text.strip()
        for sh in s.shapes:
            assert sh.left>=0 and sh.top>=0
            assert sh.left+sh.width<=deck.slide_width+2000
            assert sh.top+sh.height<=deck.slide_height+2000
            if sh.has_text_frame:visible.append(sh.text)
            if sh.has_table:
                visible.extend(c.text for row in sh.table.rows for c in row.cells)
    alltext='\n'.join(visible)
    assert not re.search(r'[\u4e00-\u9fff]',alltext), 'Non-English visible slide text'
    for s in ['38.50','42.64','74.18','76.55','ASTRA','ICL-MF','BOND','TERMS']:
        assert s in alltext,s
    assert 'still running' not in alltext
    assert 'Finish the matched Llama' not in alltext
    pdf=fitz.open(PPT.with_suffix('.pdf'));assert len(pdf)==len(deck.slides)
    preview=OUT/'preview';preview.mkdir(exist_ok=True)
    thumbs=[]
    for i,p in enumerate(pdf):
        pix=p.get_pixmap(matrix=fitz.Matrix(.5,.5),alpha=False)
        thumbs.append(Image.frombytes('RGB',[pix.width,pix.height],pix.samples))
        if i in [5,6,7,8,27,28,33,34,35,36,37,38,39]:
            p.get_pixmap(matrix=fitz.Matrix(1.25,1.25),alpha=False).save(preview/f'slide_{i+1:02}.png')
    for batch in range(2):
        ims=thumbs[batch*20:(batch+1)*20];w,h=ims[0].size
        montage=Image.new('RGB',(w*4,h*math.ceil(len(ims)/4)),'#DCE3EC')
        for i,im in enumerate(ims):montage.paste(im,((i%4)*w,(i//4)*h))
        montage.save(preview/f'montage_{batch+1}.png')
    files=[PPT,PPT.with_suffix('.pdf'),REPORT,NOTES]
    for p in [REPORT,NOTES]:
        for target in re.findall(r'\]\((/[^)]+)\)',p.read_text()):
            clean=re.sub(r':\d+$','',target)
            assert Path(clean).exists(), (p.name,target)
    manifest={
        'cutoff':d['cutoff'],'slides':len(deck.slides),'main_slides':29,'appendix_slides':11,
        'latest_pipeline':dict(stage=d['next']['stage'],valid_episodes=432,selected='smooth_response'),
        'all_visible_slide_text_english':True,
        'preview':'Same-source vector PDF; not a native PowerPoint/LibreOffice render.',
        'files':{str(p):{'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in files}}
    (OUT/'package_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':
    d=snapshot()
    write_report(d)
    base.Deck=LiteratureDeck
    z=base.make_deck(d)
    validate(z,d)

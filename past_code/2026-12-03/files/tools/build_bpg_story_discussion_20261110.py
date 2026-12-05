"""Short results-first briefing, followed by an implementation walkthrough."""
import hashlib
import json
import math
import re
from pathlib import Path

import build_wrapup_literature_update_20261110 as previous

base=previous.base
OriginalDeck=previous.OriginalDeck
ROOT=base.ROOT
OUT=ROOT/'runs/story_discussion_20261110'
PPT=base.DECKDIR/'2026-11-10_BPG_Core_Results_and_Method_EN.pptx'
NOTES=base.SHARED/'2026-11-10_BPG_核心结果与实现讨论_中文讲稿_CN.md'
REPORT=previous.REPORT
base.BUILD=OUT
base.PPT=PPT
base.PREVIEW=PPT.with_suffix('.pdf')
base.NOTES=NOTES


class DiscussionDeck(OriginalDeck):
    def text(self,text,*args,**kwargs):
        y=args[1] if len(args)>1 else kwargs.get('y',0)
        if y>=7:return None
        return OriginalDeck.text(self,text,*args,**kwargs)

    def page(self,title,kicker,notes,sources,question=''):
        OriginalDeck.page(self,title,kicker,notes,sources)
        self.notes[-1]['question']=question
        if question:self.s.notes_slide.notes_text_frame.text+='\n\nDiscussion prompt:\n'+question
        refs=[f'{k}: {previous.REFS[k][1]}' for k in sources if k in previous.REFS]
        if refs:self.s.notes_slide.notes_text_frame.text+='\n\nPrimary references:\n'+'\n'.join(refs)

    def finish(self):
        OriginalDeck.finish(self)
        intro=f'''# 核心结果与实现讨论：英文 PPT 中文讲稿

对应：[22页英文PPT]({PPT})、[PDF预览]({PPT.with_suffix('.pdf')})。正文20页，附录2页。实验沿用{self.data['cutoff']}冻结快照，不新增或重选实验。

**会议路线：**第1–7页约8分钟，只讲核心结果与一个失败案例；第8–18页约15分钟，逐步解释实际算法；第19–20页约7分钟，讨论与已有工作的差异、story 和最少补测。第21–22页只在被问到 RL 或扩环境时打开。讲稿中的“讨论点”供主持讨论，不要求逐句读出。

**删减内容：**主讲不再逐轮展示开发排行榜、三轮修正全表、历史111/56任务、成本专题和ANL所有消融。结果与负结果仍保留在[完整中文报告]({REPORT})及[40页详细版]({previous.PPT})，不会因为缩短PPT而删除证据。

**开场：**“这次想先用几页结果说明我们已经证明什么，然后把一次决策拆开，和您讨论哪些具体实现值得写成论文贡献。重点不是展示实验数量。”

'''
        blocks=[]
        for n in self.notes:
            refs=[]
            for k in n['sources']:
                if k in previous.REFS:
                    title,url=previous.REFS[k]
                else:
                    title,path=base.SOURCES[k];url=str(ROOT/path)
                refs.append(f'[{k}: {title}]({url})')
            b=f'## 第 {n["slide"]} 页：{n["title"]}\n\n**建议讲法**\n\n{n["notes"]}'
            if n['question']:b+='\n\n**讨论点：**'+n['question']
            b+='\n\n**依据：**'+'；'.join(refs)
            blocks.append(b)
        NOTES.write_text(intro+'\n\n'.join(blocks)+'\n')


def make(d):
    z=DiscussionDeck(d)
    z.page('BPG: evidence first, implementation next','Story discussion',
        '这版不再逐项汇报所有实验。前七页只回答完整系统有没有收益、目前哪部分有机制证据、复杂环境的边界是什么。后面沿一次决策讲清每一步的输入、公式和训练来源，再讨论story。'
        '一句话结论是：部分本地对照有系统收益，候选覆盖有受控证据，但AgenticPay没有稳定超过公平OG。我们不会把三模块架构本身说成首创。', ['S08','S09','N06'])
    z.text('What works?\nWhat exactly produces the decision?\nWhat is the paper contribution?',.75,1.84,11.7,2.10,32,True)
    z.box('Two parts','Core evidence: 6 slides\nImplementation walkthrough, then a story decision',.55,4.40,12.2,1.65,base.TEAL)
    z.takeaway('Local gains and candidate evidence; no stable AgenticPay win over fair OG.')

    z.page('SimpleEnv: the full system improves local buyer outcomes','Part I / Core result 1',
        '先看最清楚的系统证据。第一行是在修复OG解析后的独立对照中，reader版BPG为0.610，OG为0.485，配对差约0.124，区间不跨零。'
        '后两行是另一个重复谈判实验：R保留跨局历史，S每局重置，完整BPG均高于OS。这里20指20局谈判，不是20轮。'
        '三行不是同一个数据划分或同一版本的排行榜，不能用它们计算跨表增益。也没有完全匹配离线训练数据和在线计算预算。下一页检验换环境后是否仍成立。', ['S03','S04'])
    z.table(['Separate local studies','Control','BPG','Paired difference'],[
        ['Corrected OG comparison','OG 0.485','Reader 0.610','+0.124 [0.084, 0.164]'],
        ['20 games; history retained','OS 0.153','Full 0.554','+0.401 [0.309, 0.491]'],
        ['20 games; reset each game','OS 0.144','Full 0.590','+0.446 [0.352, 0.534]']],
        widths=[4.0,2.25,2.25,3.7],rowh=1.02,size=17)
    z.text('Different cohorts / variants. These are local comparisons, not a resource-matched leaderboard.',.73,5.95,11.8,.25,13,color=base.MUTED)
    z.takeaway('The system helps here; this table does not isolate a belief advantage.')

    z.page('Arena: gains depend on the seller and interaction setting','Part I / Core result 2',
        'Arena不是所有条件都胜。重复设置中三个30B卖家行为条件有显著优势，4B这一行没有；独立局设置的四类卖家都没有显著优势。'
        '统计单位是完整谈判序列，而不是把序列中的每一局当作独立样本。原研究有3800局，但本页只保留最重要的卖家异质性结论。'
        '这支持条件性的系统有效性，不支持对所有卖家通胜，也不等于精确对上OS原论文所有分数。', ['S07'])
    z.table(['Seller; repeated setting','OS','BPG','Holm p'],[
        ['Qwen30B brainstorm','18.920','21.900','0.0078'],
        ['Qwen30B fairness','15.600','21.890','0.0078'],
        ['Qwen30B cunning','2.885','9.975','0.0117'],
        ['Qwen4B brainstorm','20.385','21.055','0.3379']],widths=[5.4,2.25,2.25,2.3],rowh=.80,size=18)
    z.text('Independent-game setting: no significant gain in the four seller conditions.',.73,5.87,11.8,.33,17,color=base.AMBER)
    z.takeaway('The relevant claim is conditional benefit, not universal opponent generalization.')

    z.page('The clearest mechanism evidence is candidate coverage','Part I / Core result 3',
        '这页是最接近story核心的实验。固定OS候选和后续策略，只换成BPG评估器，真实收益变化为负0.825，没有改善证据。'
        '固定BPG评估器，只把OS候选换成结构化网格候选，收益增加1.742，Holm p约0.0469。60个固定状态、668条真实卖方分支提供了受控证据。'
        '但不能说我们已精确算出belief或planner贡献百分比；候选数量与计算预算的影响尚未完全排除。后半部分要解释的就是这些候选到底是什么。', ['S08'],
        '我们的增量是候选表示、候选数量，还是后续策略覆盖？需要什么最小控制来区分？')
    z.box('Same candidates and continuation','Swap OS evaluator -> BPG evaluator\n\nPayoff difference: -0.825\nHolm p = 0.1406\n\nNo improvement established.',.55,1.70,5.97,4.20,base.AMBER)
    z.box('Same evaluator and continuation','Swap OS candidates -> structured grid\n\nPayoff difference: +1.742\nHolm p = 0.0469\n\nCandidate coverage has evidence.',6.78,1.70,5.97,4.20,base.TEAL)
    z.takeaway('60 fixed states; 668 real branches. Candidate count / compute remain a confound.')

    z.page('AgenticPay: stronger than Direct; fair OG remains competitive','Part I / Core result 4',
        '这张图是原冻结主表，三个买卖方组合，每格14任务乘3seeds。BPG对Direct收益较大，对OS均值也高，但公平OG仍很强。'
        '考虑11个场景簇后，两个30B设置的OS比较保留显著，Q14校正p为0.0703。三组对OG均未显著，因此不能只盯30B买方那根更高柱子。'
        'OS使用的v3和v4格式适配不同，30B是MoE；完整协议细节在报告。本页保留这些最影响结论的限制，不再加整页统计表。', ['S09','S21','S22'])
    rows=base.main_rows(d)
    z.bars([r[0] for r in rows],['Direct','OS-adapted','Fair OG','BPG'],[[float(v) for v in r[1:]] for r in rows],height=2.70)
    z.text('Buyer / seller models; 14 tasks x 3 seeds. All OG contrasts are non-significant.\nScenario-cluster OS tests: Q14 p=0.0703; the two 30B settings remain significant.',.73,5.38,11.8,.58,15)
    z.text('OS v3: 14B/14B and 14B/30B; v4: 30B/14B. 30B = Qwen3-30B-A3B (MoE).',.73,6.02,11.8,.23,11,color=base.MUTED)
    z.takeaway('A gain over Direct or OS is not evidence of a stable gain over fair OG.')

    z.page('Keep the boundaries visible without showing every experiment','Part I / Core result 5',
        '把其余最关键边界收成一页。原冻结Llama集，BPG42.31，OG55.64；不支持未见卖家普遍优势。ANL拟合版0.7810，Boulware0.7818，说明更复杂模型也未必更好。'
        '最新432局已结束，开发选出的平滑版在确认中比父版低：Llama负4.13，Qwen负2.37，区间都跨零。这不是一张跨任务排名表，而是三项独立的边界证据。'
        '我们保留这些负结果，但不再用三轮开发和确认全表占据主讲时间。它们约束story，而不是让听众记住每个版本号。', ['S10','S16','N06'])
    z.table(['Independent study','Key finding','What it limits'],[
        ['Llama; original frozen cohort','BPG 42.31 vs OG 55.64','No general win over OG'],
        ['ANL; fitted-response test','0.7810 vs Boulware 0.7818','No established fitting advantage'],
        ['Latest 432-episode pipeline','vs parent: -4.13 / -2.37','No confirmed repair gain']],widths=[4.1,4.2,3.9],rowh=.87,size=17)
    z.text('The latest deltas are Llama / Qwen. Their 95% intervals both include zero.\nThese studies use different protocols and seeds; do not rank across rows.',.73,5.35,11.8,.70,17,color=base.MUTED)
    z.takeaway('Retain the frozen main version. Full development history stays in the report.')

    z.page('One failure explains why we need to inspect the implementation','Part I / Core result 6: a real trajectory',
        '用一个真实例子从结果转到实现。预算150，双方开价75，卖方回120。BPG接受120，OG继续让步到90成交。'
        '关键是BPG当时已经有2723条候选，包含OG日程，所以这里不是根本没有好动作，而是评估器把继续谈判的价值估低。立即接受预测71.82，最好新增反应路径62.07。'
        '这是可追溯案例，不是全局因果结论。接下来请沿这个问题看代码：belief怎么形成、候选怎么来、哪个函数把一个好计划排到了后面？', ['S02'],
        '应优化预测模型、候选空间，还是让评分对模型失配更稳健？')
    z.text('Task1, Qwen14B, seed 202611042. Buyer budget = 150.',.73,1.60,11.8,.4,18,color=base.MUTED)
    z.box('Same opening','Buyer: 75\nSeller: 120',.55,2.28,3.50,2.36,base.BLUE)
    z.box('BPG','Accepts 120.\nPays 120.',4.32,2.28,4.07,2.36,base.AMBER)
    z.box('OG','Keeps negotiating.\nPays 90.',8.66,2.28,4.09,2.36,base.TEAL)
    z.text('2,723 candidates already include the OG schedule.\nPredicted value: accept now 71.82; best added reactive plan 62.07.',.73,5.10,11.8,.85,19)
    z.takeaway('A useful plan can be present and still be rejected by the evaluator.')

    z.page('A decision is produced by five explicit operations','Part II / Implementation walkthrough',
        '从这里开始不再新增结果表。我们用Simple价格谈判作最完整实例，再说明AgenticPay等环境的区别。输入是公开历史、自己的预算和环境协议，不包括测试卖方真实底价。'
        '第一步维护底价分布；第二步构造报价路径；第三步预测对方反应并计算收益；第四步比较继续、接受和退出；第五步锁定动作并生成语言。收到真实反馈后回到第一步。'
        'belief与响应函数分开：前者是对这个卖方的未知量的判断，后者是给定动作后会发生什么的假设。', ['I01'])
    steps=[('Observe','Public dialogue + own budget + protocol'),('Infer','Update a distribution over the seller floor'),('Propose','Enumerate legal offers and continuation schedules'),('Evaluate','Predict responses; compare expected utility'),('Execute','Choose offer / accept / exit; generate and validate text')]
    z.table(['Operation','Concrete output'],steps,widths=[2.7,9.5],rowh=.75,size=18)
    z.takeaway('Execute one action, observe the real reply, then replan.')

    z.page('Step 1: represent uncertainty about the seller floor','SimpleEnv / GridBelief',
        'Simple的belief不是一段模糊的性格描述。设卖方底价C、买方预算B，用r=C/B表示未知底价，在0.05到1.20上设116个网格点。'
        '每个点的概率表示这个底价假设目前有多可信。log_base保存先验和累计证据，counter_slot保存还价项，softmax后得到后验。均值、分位数、熵都由该分布算出。'
        '初始先验由历史商品信息和真实训练成本拟合回归，再用残差标准差形成离散高斯。因此不读取测试底价，但确实用过离线成本标签。', ['I01'],
        '底价是否足够描述当前对手？哪些行为差异应进入响应模型，而不是再塞进 belief？')
    z.text('r = seller reservation price / buyer budget\n116 hypotheses on [0.05, 1.20]',.73,1.62,11.8,.95,24,True,base.BLUE)
    z.table(['Quantity','Implementation'],[
        ['Prior','Historical price / category regression + residual spread'],
        ['Posterior','softmax(log_base + counter_slot)'],
        ['Derived summaries','Mean; q10 / q50 / q90; entropy; P(C <= B)']],y=2.92,widths=[3.6,8.6],rowh=.82,size=18)
    z.takeaway('These are probabilities over costs, not independently learned personality traits.')

    z.page('Step 2: turn the observed reply into evidence','SimpleEnv / GridBelief.observe()',
        '每条回复可以有几种证据。行动是接受、还价、拒绝或退出；数值是卖方报价；语言由LLM抽取价格评价、坚定程度、自报底价等标签。'
        '拟合模型回答：如果真实成本是某个r，看到这条行动、还价或语言标签的可能性多大？按这些似然更新每个r的权重。'
        'latest模式只保留最近还价因子，防止相关的重复报价不断把posterior压得过尖；不合法因子会跳过并记录。它是带温度和相关性处理的近似Bayes，不能说严格独立或精确识别对手。', ['I01'])
    z.text('posterior(r) is proportional to\nprior(r) x action evidence x counteroffer evidence x language evidence',.73,1.63,11.8,.90,21,True)
    z.table(['Evidence','How it is computed'],[
        ['Action','Fitted response probabilities under each cost hypothesis'],
        ['Counteroffer','Kernel-smoothed, binned likelihood table'],
        ['Language','LLM labels -> training-estimated label likelihoods']],y=2.83,widths=[3.1,9.1],rowh=.84,size=18)
    z.takeaway('Evidence weights and the latest-counter slot limit overconfident updates.')

    z.page('Step 3: reader and calibration control the strength of evidence','SimpleEnv / Reader and calibrated variants',
        'reader与前面的LLM抽标签不是同一个模块。它是TF-IDF文本加四个数值特征的逻辑回归，预测我方报价是否已经覆盖卖方底价。'
        '若输出q较大，就提高C小于当前报价的假设权重；按训练基率修正，避免重复引入先验。它不直接输出应该报多少钱。'
        '校准再控制posterior离开prior的程度。beta=0回到先验，beta=1保留全部证据，中间值降低证据影响。证据权重用训练交叉拟合，reader和校准用留出商品CRPS选择；不是在测试集按利润挑beta。'
        '尤其要说清楚：这是Simple的reader/cal变体，不是AgenticPay主版本已经使用的模块。', ['I01'],
        '更好的校准是否改变候选排序？应同时报告预测误差、动作改变和收益。')
    z.box('Reader: infer a threshold event','TF-IDF + four public numeric features\nLogistic regression\n\nq = P(current offer >= seller floor)\nUse q as an additional belief factor.',.55,1.68,5.97,3.70,base.BLUE)
    z.box('Calibration: temper the update','log p_cal = log p_prior\n + beta x (log p_updated - log p_prior)\n + normalization\n\nbeta chosen using held-out CRPS.',6.78,1.68,5.97,3.70,base.TEAL)
    z.text('beta = 0: prior only. beta = 1: full update. Intermediate values reduce evidence strength.',.73,5.67,11.8,.40,16)
    z.takeaway('AgenticPay does not directly reuse this TF-IDF reader / calibration pipeline.')

    z.page('Step 4: predict the response to a hypothetical action','Response model / Separate from the current belief',
        'planner要比较没做过的动作，因此需要反事实响应函数。Simple将当前报价、假设成本、时间、自己的让步和双方价差等作为特征，调用标准化后的多分类逻辑回归，输出接受、还价、拒绝或退出概率。'
        '还价分布来自平滑统计。对每个假设成本都计算一遍，再由当前belief加权。这样同样的belief，换响应模型，也会换动作排序。'
        'AgenticPay则用阶段概率表和平均让步模型，公式如右边；不能假装各环境都使用Simple分类器。均值模型压缩了语言和非平稳行为，这正是OG案例和Llama修正想检查的地方。', ['I01','N03'])
    z.box('SimpleEnv','Features: offer-cost gap, time,\nconcession, last ask and price gap.\n\nStandardScaler + logistic classifier\n-> accept / counter / reject / exit.',.55,1.70,5.97,3.91,base.BLUE)
    z.box('AgenticPay','Stage-dependent response tables.\nMean concession predicts the next ask:\n\na_next = a - delta_mean\n                 x max(a - max(x,m), 0)',6.78,1.70,5.97,3.91,base.AMBER)
    z.text('a: seller ask; x: buyer offer; m: hypothesized seller floor. Parameters are fitted offline.',.73,5.82,11.8,.34,15,color=base.MUTED)
    z.takeaway('Belief says which hidden state is likely; the response model says what happens next.')

    z.page('Step 5: enumerate a structured candidate bank','Planner / Explicit continuation schedules',
        '候选不是让LLM随便写N句话。Simple枚举开价、终价和让步形状：xk=xstart+(xend-xstart)乘归一化时间的g次方。开价默认步长0.01B，终价步长0.025B，g取0.5、1、2、3，再加保持原价。'
        '范围和历史报价限制后去重，offer_support可用训练日志的第5百分位数约束支持范围。候选数随状态变化，可能数千，并不是与OS一样只有5个。'
        'AgenticPay候选另实现：最多8轮的部分路径加跟随报价，以及24条反应式全程路径。它含OG线性路径；v1开局半预算是开发选定规则，不是该轮搜索结果。', ['I01','S02'],
        '需要比较同样数量的结构化候选和LLM候选，才能区分表示与覆盖数量。')
    z.text('x[k] = x_start + (x_end - x_start) x (k / (K-1))^g',.73,1.62,11.8,.58,23,True,base.BLUE)
    z.table(['SimpleEnv search','AgenticPay candidate bank'],[
        ['Start step 0.01B; end step 0.025B','Partial schedules, then follow the seller ask'],
        ['g in {0.5, 1, 2, 3}; constant paths','24 reactive schedules; includes the OG path'],
        ['Legality, support bounds, deduplication','v1 opening: fixed 0.5B probe, then planning']],y=2.62,widths=[6.1,6.1],rowh=.91,size=18)
    z.takeaway('This is structured enumeration; candidate count varies and can be in the thousands.')

    z.page('Step 6: score each plan under the belief','Planner / Expected utility over modeled futures',
        '对每条路径，先固定一个假设成本r，逐轮计算尚未结束的概率、本轮成交概率以及成交效用；退出和未成交用相应outside value。把所有轮次贡献加起来，再对r按posterior平均。'
        'Simple的效用用价格和成本归一化，AgenticPay用官方BuyerScore目标，Arena则用买方剩余效用；分数不能跨环境直接比较。'
        '关键近似是：这不是完整生成每条自然语言对话，也没有精确展开所有未来观察引起的belief分支。因此它不是一般POMDP的精确求解。搜索再广，如果响应函数持续低估某类路径，仍会选错。', ['I01','S02'],
        '是否需要把模型不确定性或保守评分作为实际算法差异？现有试验尚未证明修复有效。')
    z.text('V(plan) = sum over cost hypotheses r of\n                 belief(r) x modeled return(plan, r)',.73,1.70,11.8,1.02,25,True,base.BLUE)
    z.table(['Within one cost hypothesis','Contribution'],[
        ['Deal at round t','P(reach t) x P(deal at t) x utility(price, t)'],
        ['Continue','Carry forward the remaining probability mass'],
        ['No deal / exit','Add the environment-specific outside value']],y=3.08,widths=[4.0,8.2],rowh=.75,size=17)
    z.takeaway('Future observations and language are approximated; this is not exact POMDP planning.')

    z.page('Step 7: choose an action, execute it, and replan','Decision and language interface',
        '评分之后不是直接执行整条路径。planner比较最佳路径第一步、立即接受当前可支付卖方报价、退出。如果接受价值不低于路径，就接受，否则报价或退出。'
        '随后enforce检查预算等合法性，generator拿锁定价格、动作和谈话要点生成语言；检查失败可回退模板。AgenticPay还要精确价格一致及成交确认，不能把文本说接受就等同成交。'
        '下一轮得到新回复重新规划，因此候选库含OG路径也不保证实际整局走OG。锁定数字不消除话术影响，当前模型也没有精确模拟任意说法的后果。', ['I01','S02'])
    z.table(['Stage','Concrete operation'],[
        ['Select','Compare best offer plan, immediate acceptance and exit'],
        ['Validate','Apply budget, action and protocol constraints'],
        ['Express','Generate text for the locked price / action; check output'],
        ['Confirm','Use the environment\'s actual deal-completion rule'],
        ['Replan','Update with the real reply; execute only one action at a time']],widths=[2.8,9.4],rowh=.76,size=18)
    z.takeaway('The generator executes a numerical choice, but its wording can still affect the seller.')

    z.page('What is trained, and what is only searched?','Training and evaluation separation',
        '这页回答是否需要提前训练。主DT planner是代码枚举和评分，没有梯度训练权重。离线训练的是成本先验、响应模型、还价/语言统计、reader；校准和参数在训练或开发中选。'
        'Simple训练标签可以用历史真实成本，测试不能读当前成本。商品级分折避免同一商品多条回复泄漏。AP基础拟合有1164响应样本，不能说完全training-free。'
        '“训练planner”在一些实验只是选择搜索边界或四组ANL参数，不是端到端RL；另存的planner-RL才是学习策略。这些成本必须和OS的在线计算区别披露。', ['I01','S06'])
    z.table(['Component','Before testing','During testing'],[
        ['Prior / response / reader','Fit on historical training data','Frozen parameters'],
        ['Calibration / search settings','Select on held-out development data','Frozen settings'],
        ['Current opponent belief','Define prior and update rules','Update from public history'],
        ['Main DT planner','Define the candidate family','Enumerate and score; no gradient update']],widths=[3.8,4.3,4.1],rowh=.91,size=16)
    z.takeaway('No buyer-LLM fine-tuning does not mean no offline fitting or development cost.')

    z.page('What is shared across environments, and what is adapted?','Transfer / A concrete scope statement',
        '统一的不是一组完全相同参数，而是可检查的预测、候选、评分和执行流程。Arena复用Simple的GridBelief和DecisionPlanner，但动作和效用变了，而且要区分直接加载Simple产物和Arena重新拟合两版。'
        'AgenticPay是126点成本网格、阶段响应表和线程协议，没有原样用Simple reader；当前主要逐线程规划，不是所有卖方与商品的联合最优分配。'
        'ANL用频率偏好和接受模型、结构化outcome和组合效用，没有自然语言generator。这样的差异支持带adapter的迁移研究，不能声称一个冻结通用策略解决所有环境。', ['I01','S13'])
    z.table(['Environment','Reused idea / code','Material difference'],[
        ['SimpleEnv','Cost belief + schedule search','116-point grid; fitted evidence'],
        ['Arena','GridBelief + DecisionPlanner','Integer bids; new utility; F/A artifacts'],
        ['AgenticPay','Predict -> search -> execute','126-point grid; per-thread model; deal protocol'],
        ['ANL2025','Predict outcomes; score continuation','Preference / acceptance; combined utility; no text']],widths=[2.6,4.5,5.1],rowh=.94,size=16)
    z.takeaway('Describe reusable components and explicit adapters, not a universal frozen policy.')

    z.page('Why can two best-of-N planners behave differently?','Mechanism / OS, OG and BPG',
        'best-of-N只是最后选最优的外壳。OS由LLM提出候选，再用模拟对手滚动对话。BPG枚举数值日程，用拟合响应和成本belief算期望效用；候选空间、未来策略、评分器与资源都不同。'
        'OG则不用拟合对手模型，按预算一半到全预算的让步轨迹加阈值接受。它很容易覆盖一个有效慢让步策略，也没有BPG评分失配的同样风险。'
        '已有控制实验支持候选覆盖，但不能把全部系统差值归因于belief。接下来应匹配候选和后续策略换评估器，固定评估器换生成方式，并同时控制数量与预算。', ['S02','S08','L10','L11'],
        '论文究竟强调候选家族、响应建模，还是两者在固定预算下的组合？')
    z.table(['Method','Candidate / continuation','Evaluator'],[
        ['OS-adapted','LLM proposals + simulated dialogue','Opponent-simulation return'],
        ['BPG','Explicit prices + concession schedules','Belief-weighted fitted response model'],
        ['OG-adapted','Fixed concession + threshold acceptance','No learned plan evaluator']],widths=[2.6,5.0,4.6],rowh=1.04,size=17)
    z.text('Same N is not the same compute budget. Our current candidate counts are not matched.',.73,5.82,11.8,.34,16,color=base.AMBER)
    z.takeaway('The selection operator is shared; the strategy space and response assumptions are not.')

    z.page('Locate the contribution against the closest prior work','Story discussion / One literature page',
        '文献不再逐篇占很多页，只保留会改变贡献判断的几条。ASTRA和GLEE已有模型、求解器和语言分工；BOND、Preference Estimation和BEDA已有概率belief与决策连接；TERMS已有预测和控制区分。'
        '因此框架方框和准确belief未必高收益都不能单独说首次。我们需要展示具体候选与后续策略的增量、固定条件下的收益证据、以及响应失配的可重复边界。'
        '实验上优先补忠实ASTRA和作者ICL-MF。现有AP ASTRA-like不等于原算法；是否值得做CaSiNo取决于我们保留多议题主张的程度。', ['L01','L02','L05','L06','L07'])
    z.table(['Existing line','Already covered','Our evidence must establish'],[
        ['ASTRA / GLEE','Model + optimizer + language','A specific search / decision improvement'],
        ['BOND / Preference Estimation / BEDA','Explicit belief and strategic decisions','Actual closed-loop action and payoff effects'],
        ['TERMS-Bench','Prediction vs control diagnostics','A tested mechanism beyond the observation']],widths=[3.4,4.0,4.8],rowh=1.02,size=16)
    z.text('Priority controls: faithful ASTRA and author ICL-MF; not every method in the 69-item registry.',.73,5.92,11.8,.29,14,color=base.MUTED)
    z.takeaway('The contribution is the specific mechanism and evidence, not the three-box diagram.')

    z.page('Story to discuss: from candidate plans to realized utility','Meeting decision',
        '建议story这样收束：自然语言谈判的关键不是输出一个听起来合理的对手分析，而是把可行策略放入候选、准确比较其后果并执行。'
        '我们给出一套具体实现，已有部分系统收益和候选覆盖证据；跨卖家、协议和强OG比较揭示响应假设的适用范围。这是候选定位，不是已经证明新意足够。'
        '请老师决定三点：第一是否把具体搜索机制作为核心而不要求belief普遍显著；第二最小补测是否是忠实ASTRA、ICL-MF及候选预算控制；第三是否收窄多卖家联合优化和优于RL等现有证据不足的主张。'
        '不要再以追逐某个seed上战胜OG作为无限迭代目标。', ['S08','N06','L01','L07'],
        '哪一个可检验的机制足以构成主贡献？哪些补测会改变投稿判断，哪些只是增加实验数量？')
    z.box('Proposed narrative','Define explicit candidate plans.\nShow which decisions they improve.\nExplain when response assumptions fail.\n\nUse external tasks to test the boundary.',.55,1.70,5.97,4.10,base.TEAL)
    z.box('Decisions for this meeting','1. Is candidate search the core claim?\n\n2. Which matched controls are essential?\n\n3. Which generalization claims should\n    remain outside the paper?',6.78,1.70,5.97,4.10,base.BLUE)
    z.takeaway('Prioritize a decisive comparison; retain negative results and the frozen version.')

    z.page('If asked: what about reinforcement-learning baselines?','Backup / Training comparison',
        '项目有Simple单体RL和planner-RL探索，但不是完整同预算RLVR复现。训练器是group-relative policy-gradient加LoRA，不含标准PPO重要性比率clipping，训练日程也不同。'
        'BPG另用了历史拟合数据，不能只比新增rollout。若论文说优于训练或更省数据，必须补充分训练的同预算代表；否则清楚限定为结构化决策研究，不必训练PPDPP、DPDP、DMNA、SPIRAL全部方法。', ['I01','S06','L08'])
    z.box('Current evidence','Small-budget SimpleEnv RL exploration.\nSeparate mono-agent and planner-RL routes.\nExtra historical data used by fitted BPG.\n\nNo full matched RLVR reproduction.',.55,1.70,5.97,4.15,base.BLUE)
    z.box('Conditional requirement','If claiming superiority to training:\n\nMatch backbone and total interaction data.\nFreeze validation / checkpoint selection.\nEvaluate held-out items and opponents.',6.78,1.70,5.97,4.15,base.AMBER)
    z.takeaway('A weak or short training run does not establish that the learning approach is weak.')

    z.page('If asked: where should the next external test be?','Backup / Benchmark choice and source access',
        '先完成关键对照再扩环境。CaSiNo适合忠实ASTRA或BOND，但不是多卖家；TERMS适合预测控制诊断，但本次未确认可运行源码；MagenticMarketplace是真多商家选择，需要调度与搜索适配；ANL已有接口，可比较对应强代理。'
        '完整69项文献表和全部历史结果在中文报告，不需要在会议中逐页展示。CANO说明并发采购与价格上限已有人研究，不能把多线程环境当成我们的联合规划贡献。', ['L01','L05','L09','L12'])
    z.table(['Missing question','Candidate environment','Main qualification'],[
        ['Strong structured rival','CaSiNo / Simple','Original vs price-adapted ASTRA'],
        ['Prediction or control failure?','TERMS-Bench','Runnable source not confirmed'],
        ['Multi-merchant selection','Magentic Marketplace','New scheduling / search adapter'],
        ['Combined contract utility','Existing ANL2025','Structured, not natural language']],widths=[4.2,3.7,4.3],rowh=.88,size=16)
    z.takeaway('The complete report contains all results, implementation links and primary references.')
    z.finish()
    return z


def validate(z,d):
    import pymupdf as fitz
    from PIL import Image
    p=base.Presentation(PPT)
    assert len(p.slides)==22
    text=[]
    for slide in p.slides:
        assert slide.notes_slide.notes_text_frame.text.strip()
        for sh in slide.shapes:
            assert sh.top<base.Inches(7), 'Footer remained'
            assert sh.left>=0 and sh.top>=0 and sh.left+sh.width<=p.slide_width+2000 and sh.top+sh.height<=p.slide_height+2000
            if sh.has_text_frame:text.append(sh.text)
            if sh.has_table:text.extend(c.text for row in sh.table.rows for c in row.cells)
    assert not re.search(r'[\u4e00-\u9fff]','\n'.join(text))
    notes=NOTES.read_text();assert len(re.findall(r'^## 第 \d+ 页',notes,re.M))==22
    pdf=fitz.open(PPT.with_suffix('.pdf'));assert len(pdf)==22
    preview=OUT/'preview';preview.mkdir(exist_ok=True)
    thumbs=[]
    for i,page in enumerate(pdf):
        pix=page.get_pixmap(matrix=fitz.Matrix(.5,.5),alpha=False)
        thumbs.append(Image.frombytes('RGB',(pix.width,pix.height),pix.samples))
        if i in [4,5,7,10,12,13,18,19]:page.get_pixmap(matrix=fitz.Matrix(1.25,1.25),alpha=False).save(preview/f'slide_{i+1:02}.png')
    for j in range(2):
        imgs=thumbs[j*12:(j+1)*12];w,h=imgs[0].size
        im=Image.new('RGB',(w*3,h*math.ceil(len(imgs)/3)),'#DCE3EC')
        for i,img in enumerate(imgs):im.paste(img,((i%3)*w,(i//3)*h))
        im.save(preview/f'montage_{j+1}.png')
    manifest={'slides':22,'main':20,'backup':2,'result_slides':list(range(2,8)),
              'implementation_slides':list(range(8,19)),'story_slides':[19,20],
              'evidence_cutoff':d['cutoff'],'footers':False,
              'pdf_preview':'Same-source vector preview, not a native Office render.',
              'files':{str(f):{'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in [PPT,PPT.with_suffix('.pdf'),NOTES]}}
    (OUT/'package_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    d=json.loads((previous.OUT/'evidence_snapshot.json').read_text())
    (OUT/'evidence_snapshot.json').write_text(json.dumps(d,ensure_ascii=False,indent=2))
    z=make(d)
    validate(z,d)

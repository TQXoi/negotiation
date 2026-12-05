"""Three discussion pages; detailed implementation stays in the companion report."""

def draw(z,base):
    z.page('The design: make predictions change a concrete decision','Story / Three choices',
        '这页只讲三个设计，不讲网格数量和分类器公式。第一，保留对卖方底价的多种可能；第二，把可执行报价与后续让步路径明确放入候选；第三，用预测收益比较这些路径以及立即接受和退出，只执行当前一步。'
        '主要故事不是更准确的belief必然有用，而是预测要通过候选和评分改变动作。已有控制实验更支持候选覆盖的价值；如果响应模型失配，候选中有好策略仍可能被排错。', ['I01','S08','S02'])
    z.table(['Design choice','What it does','Why it matters'],[
        ['Keep uncertainty','Update plausible seller costs from replies','Avoid committing to one cost guess'],
        ['Search explicit plans','Vary prices and future concession paths','Put useful strategies in the candidate set'],
        ['Select, execute, replan','Compare expected returns; lock one action','Connect predictions to real transactions']],widths=[3.0,4.8,4.4],rowh=1.05,size=18)
    z.text('The seller response model links belief updates to predicted outcomes; the LLM expresses the choice.',.73,5.96,11.8,.28,14,color=base.MUTED)
    z.takeaway('Candidate coverage and evaluator quality are separate, testable mechanisms.')

    z.page('Transfer the decision process; disclose data and adapters','Story / Scope and training',
        '统一的是预测、候选、评分、执行的流程，并不是每个环境都用完全相同的模型和参数。Simple与Arena复用主要规划代码；AgenticPay适配线程、价格确认和评分；ANL是结构化合同，不包含语言生成。'
        'AgenticPay主版本的基础模型来自Qwen14B原生与早期BPG轨迹，共1164个响应样本，按场景组留出，训练使用历史底价标签，测试不能读当前底价。候选族和部分规则是人工设计、开发选择；主规划器不做端到端RL，买方LLM也未微调。'
        '这样介绍可以同时讲复用和成本：不能说完全免训练，也不能用旧版111任务覆盖替新版背书。', ['I01','S18','S19'])
    z.table(['Environment','What is reused / adapted'],[
        ['SimpleEnv / Arena','Cost belief + price-plan search; new utility and fitted artifacts'],
        ['AgenticPay','Per-thread planning + official score + exact-price confirmation'],
        ['ANL2025','Structured offers + combined utility; no language generator']],widths=[3.3,8.9],rowh=.88,size=18)
    z.text('AgenticPay: Qwen14B historical data; scenario-held-out fitting.\nNo buyer-LLM fine-tuning does not mean no offline training.',.73,5.36,11.8,.69,18,color=base.TEAL)
    z.takeaway('A reusable decision process with explicit adapters; not one frozen universal policy.')

    z.page('The paper story: useful search, with measured limits','Story / Discussion with the advisor',
        '建议用三句话收束。我们显式构造报价和后续策略，把对手预测接到可执行选择上；Simple和Arena有系统收益与候选覆盖证据；AgenticPay和ANL揭示强规则基线与模型失配的边界。'
        '三个模块本身已有ASTRA等先例，贡献需要落在具体策略搜索和可复查机制，而不是方框图。当前也没有证明AgenticPay稳定超过公平OG。'
        '请老师决定：是否接受这个较窄的定位，以及哪项匹配对照最可能改变论文判断。具体文献、训练公式、所有修正版留在完整报告，会议不再逐页展开。', ['S08','S09','N06','L01','L07'],
        '能否以具体候选搜索机制为主贡献？优先补哪个对照，能真正改变论文结论？')
    z.box('Proposed contribution','Explicit negotiation plans.\nBelief-weighted outcome evaluation.\nActions checked against deal rules.\n\nEvidence for system gains and\nstructured candidate coverage.',.55,1.70,5.97,4.15,base.TEAL)
    z.box('Evidence boundaries','No stable AgenticPay win over fair OG.\nNo universal gain from belief updates.\nRefined versions lack full-task coverage.\n\nPriority: matched candidate budgets\nand faithful strong baselines.',6.78,1.70,5.97,4.15,base.AMBER)
    z.takeaway('Discuss a specific search contribution; the three-module architecture alone is not new.')


def draw_og(z,base):
    z.page('OG: a strong fixed schedule; where BPG adds value','Baseline focus / Offer Generator + narrator',
        'OG的价格由代码决定：从半预算线性增加到全预算。若当前卖方报价低于计划价格，接受卖方报价，否则继续报价。随后LLM表达，代码锁定价格；公平OG还与BPG共享公开上下文和成交确认。它不需要BPG的任务专用离线响应拟合。'
        'BPG的区别是根据历史和对手预测，在多种报价路径、立即接受与退出之间选择。已确认的具体优势：Simple修复解析后的同批比较0.610对0.485，提升0.124，区间不跨零。Qwen14B的多卖方与多商品两组合计，BPG在线买方tokens比公平OG少61.3%，但没有计算离线成本。'
        '30B买方对14B卖方的均值81.67对73.69，差约8分，但不显著。因此我们能讲收益或在线成本在特定设置的优势，不能讲在AgenticPay稳定胜过OG。OG简单、免拟合，也正是必须认真比较它的原因。', ['S03','S09','S10','I01'])
    z.box('How OG chooses a price','p(r) = B x [0.5 + 0.5r / (T-1)]\n\nSeller ask <= p(r): accept that ask.\nOtherwise: offer p(r).\n\nLLM writes the message; code locks price.\nFair OG adds shared deal confirmation.',.55,1.70,5.97,4.27,base.TEAL)
    z.text('B: budget; r: round from 0; T=20 in AgenticPay.',.73,6.04,5.58,.21,11,color=base.MUTED)
    z.box('Observed BPG advantages','SimpleEnv payoff: 0.610 vs 0.485.\nDifference +0.124 [0.084, 0.164].\n\nAgenticPay Q14 buyer tokens: -61.3%.\nMulti-seller + multi-product; excludes fitting.\n\n30B buyer / 14B seller: 81.67 vs 73.69.\nMean advantage; not significant.',6.78,1.70,5.97,4.27,base.BLUE)
    z.takeaway('BPG searches adaptive plans; benefits are setting-specific, with extra offline fitting.')

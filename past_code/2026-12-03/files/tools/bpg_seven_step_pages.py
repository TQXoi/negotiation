"""A concise seven-step walkthrough, retaining the implementation's boundaries."""


def draw(z, b):
    z.page('Step 1: keep a distribution over the seller floor', 'Belief / What we think before and after a reply',
        '我们不直接猜一个底价，而是保留多个可能值及其概率。Prior是在看到当前卖方回复之前，根据训练商品的公开价格信息形成的初始分布；Posterior是结合当前对话后的更新分布。'
        '这页对应SimpleEnv的first-128版本，实际prior使用price-only回归与残差宽度，不是类别回归。预算100时，底价可能在50到70，但仍保留其他可能。训练规律冻结，当前对手的概率随回复更新。', ['I01'])
    z.text('Unknown seller floor C; buyer budget B. Model the ratio C / B.', .73, 1.56, 11.8, .48, 21, True, b.BLUE)
    z.box('Prior: before the dialogue', 'Public product price\n+ patterns from training items\n\nAn initial range of plausible costs,\nincluding how uncertain we are.', .55, 2.32, 5.97, 3.45, b.BLUE)
    z.box('Posterior: after observing replies', 'Prior + evidence from this negotiation\n\nRaise or lower the probability\nof each possible seller floor.\nKeep uncertainty instead of one guess.', 6.78, 2.32, 5.97, 3.45, b.TEAL)
    z.text('SimpleEnv implementation: 116 cost hypotheses; test-time hidden cost is not an input.', .73, 5.94, 11.8, .28, 14, color=b.MUTED)
    z.takeaway('Offline experience initializes the belief; online dialogue updates it.')

    z.page('Step 2: use the reply to update the belief', 'Belief / Turn observations into probabilistic evidence',
        '对于每种假设底价，我们问：如果它是真的，卖方刚才的拒绝、还价和措辞有多可能？越能解释观察的底价，更新后权重越大。'
        '例如报价50遭拒会降低某些低底价假设的权重，但不能断言底价一定高于50，因为低成本卖方也会策略性拒绝。行动、报价和语言提供不同证据；重复报价不应被反复当作全新信息。', ['I01'])
    z.text('Updated belief = prior x evidence likelihood, then normalize.', .73, 1.61, 11.8, .55, 23, True, b.BLUE)
    z.table(['Observed signal', 'Question asked under each possible seller floor'], [
        ['Action', 'How likely is this acceptance, rejection or counteroffer?'],
        ['Quoted price', 'How likely is this counteroffer amount?'],
        ['Language', 'How informative is "too low" or "close to my limit"?']], y=2.58, widths=[3.1, 9.1], rowh=.73, size=19)
    z.text('Example: rejecting 50 is evidence for a higher floor, not proof that the floor exceeds 50.', .73, 5.65, 11.8, .46, 17, color=b.MUTED)
    z.takeaway('Treat strategic statements as evidence, not as ground truth.')

    z.page('Step 3: control how much we trust the evidence', 'Belief / Reader and calibration variants in SimpleEnv',
        'Reader把卖方文字和公开数值信息转成一个概率：我的报价是否已经覆盖卖方底价？它提供额外证据，不直接决定报价。'
        '校准回答另一个问题：这些证据应该让我们多相信当前判断？如果更新太自信，就减弱证据影响，保留更多不确定性。Reader是轻量文本分类器，校准权重在留出的验证商品上选择。它们属于Simple的变体，不能说AgenticPay主版本原样使用。', ['I01'])
    z.box('Reader: extract a useful signal', 'Text + public numerical context\n\nEstimate the probability that\nour offer already covers the floor.\n\nFeed this signal into the belief.', .55, 1.85, 5.97, 4.02, b.BLUE)
    z.box('Calibration: set evidence strength', 'Check predictions on validation items.\n\nAdjust how far the updated belief\nshould move away from the prior.\n\nReduce overconfident inference.', 6.78, 1.85, 5.97, 4.02, b.TEAL)
    z.takeaway('A confident prediction is useful only if its confidence is warranted.')

    z.page('Step 4: predict what a candidate action would cause', 'Response model / Connect a hidden floor to future behavior',
        'Belief回答卖方底价可能是多少；反应模型回答如果我现在出这个价，对方会怎样回应。给定报价、谈判进度、最近还价以及一种假设底价，模型预测接受、还价、拒绝或退出，以及后续报价。'
        'Simple使用拟合分类器与还价统计，AgenticPay使用阶段概率与让步模型；这里不展开各自公式。模型既用于解释过去的观察，也用于预测未执行动作的后果，但预测可能失配。', ['I01', 'N03'])
    z.text('If we offer x now, what might the seller do next?', .73, 1.62, 11.8, .55, 25, True, b.BLUE)
    z.table(['Model input / output', 'Meaning'], [
        ['Input', 'Our offer, current history, time and a possible seller floor'],
        ['Output', 'Response probabilities and a predicted counteroffer'],
        ['Shared use', 'Explain observed replies and evaluate hypothetical actions']], y=2.62, widths=[3.4, 8.8], rowh=.73, size=19)
    z.text('The fitted response model is frozen during evaluation; the current belief can still change.', .73, 5.65, 11.8, .43, 17, color=b.MUTED)
    z.takeaway('Belief describes what is unknown; the response model predicts what happens next.')

    z.page('Step 5: propose explicit negotiation plans', 'Planner / Cover different prices and concession strategies',
        '候选不是N句不同措辞，而是一组可以执行的报价路径。我们改变当前报价、后续让到什么价格，以及让步速度，形成坚持原价、逐步让步或后期让步等策略。'
        '随后去除非法和重复方案。Simple主要枚举数值日程；AgenticPay还包含随卖方报价调整的反应式路径，并覆盖OG式日程。候选数量随状态变化，与OS的数量和计算预算尚未完全匹配。', ['I01', 'S08', 'S02'])
    z.text('A candidate specifies what to offer now and how to continue.', .73, 1.60, 11.8, .55, 23, True, b.BLUE)
    z.table(['Vary one strategic choice', 'Resulting alternatives'], [
        ['Opening / current price', 'More aggressive or more accommodating offers'],
        ['Final price', 'Different limits on how far to concede'],
        ['Concession path', 'Hold firm, concede steadily, concede later or react to asks']], y=2.62, widths=[3.9, 8.3], rowh=.73, size=19)
    z.text('Keep legal, distinct plans. AgenticPay includes OG-style schedules in the candidate bank.', .73, 5.69, 11.8, .42, 16, color=b.MUTED)
    z.takeaway('The search space contains strategies, not just alternative phrasings.')

    z.page('Step 6: compare the expected return of each plan', 'Planner / Balance transaction value and failure risk',
        '对每条计划，先假设卖方底价是某个值，用反应模型估计可能在哪轮、以什么价格成交，以及失败的可能性；然后按belief中各个底价的概率求平均。'
        '低报价即使成交时收益高，也可能因为成交机会低而输给稍高的报价。评分使用各环境自己的收益定义。这个预测是近似的，不会完整生成所有未来对话；好策略已经在候选里，也可能被错误的响应预测排到后面。', ['I01', 'S02', 'S08'])
    z.text('Plan value = belief-weighted average of predicted returns', .73, 1.64, 11.8, .60, 23, True, b.BLUE)
    z.table(['What is evaluated?', 'Why it matters'], [
        ['Deal price and timing', 'How much utility do we receive if a deal happens?'],
        ['Acceptance and continuation', 'How likely is each modeled outcome?'],
        ['Failure / exit', 'What happens if the negotiation ends without a deal?']], y=2.65, widths=[3.9, 8.3], rowh=.73, size=19)
    z.text('A useful candidate can still lose if the response model underestimates its value.', .73, 5.69, 11.8, .42, 17, color=b.AMBER)
    z.takeaway('Candidate coverage and evaluator quality are separate sources of success or failure.')

    z.page('Step 7: execute one action, then replan', 'Generator and protocol / Turn a decision into a real transaction',
        '最后比较最佳报价计划、立即接受和退出，选定这一步的动作。代码检查预算和协议，锁定价格与动作，再由LLM生成自然语言。AgenticPay还要完成精确价格的成交确认。'
        '只执行当前一步，收到真实回复后重新更新belief并规划。因此候选里包含OG路径，不代表最终整局一定沿着它走。语言仍会影响卖方，但生成器不能随意改掉规划出的数字。', ['I01', 'S02'])
    z.table(['Stage', 'Operation'], [
        ['Choose', 'Compare an offer, immediate acceptance and exit'],
        ['Check', 'Enforce budget and environment-specific deal rules'],
        ['Express', 'Let the LLM write the message for the locked action and price'],
        ['Repeat', 'Observe the real reply, update the belief and plan again']], y=1.93, widths=[2.8, 9.4], rowh=.73, size=19)
    z.text('Plan several steps ahead; commit to only the next action.', .73, 5.85, 11.8, .36, 20, True, b.TEAL)
    z.takeaway('The loop closes through actual seller feedback and confirmed transactions.')

    z.page('What is learned, and what transfers to a new task?', 'Scope / Keep training and generalization claims separate',
        '离线拟合的是prior、反应模型和部分证据模块；主planner做枚举和评分，没有端到端训练买方LLM。测试时这些参数冻结，更新的是当前谈判belief。'
        'Simple first-128按商品留出，不能自动解释为未见卖方模型。AgenticPay按场景组留出拟合，其冻结模型来自Qwen14B数据，再测试其他卖方模型；任务迁移与模型迁移是两条轴。'
        'Arena要区分直接迁移与重新拟合；AgenticPay调整线程和成交协议，ANL用结构化合同且没有语言生成。后续反复用于开发的Llama不能继续称为完全未触碰的盲测集。', ['I01', 'S18', 'S19', 'S13'])
    z.text('Fit prediction components offline; update the current belief online.\nThe main planner searches plans; it does not fine-tune the buyer LLM.', .73, 1.52, 11.8, .82, 20, True, b.BLUE)
    z.table(['Transfer question', 'Evaluation / adaptation'], [
        ['New tasks', 'Simple: held-out items. AgenticPay: held-out scenario groups.'],
        ['New sellers', 'Freeze Qwen14B-fitted AgenticPay models; test Qwen30B / Llama.'],
        ['New environments', 'Arena: transfer vs refit; AgenticPay: thread and deal adapters.'],
        ['Structured contracts', 'ANL adapts prediction and utility; no language generator.']], y=2.45, widths=[3.2, 9.0], rowh=.65, size=16)
    z.text('An unseen task is not automatically an unseen seller. Offline fitting is part of the cost.', .73, 5.89, 11.8, .28, 14, color=b.MUTED)
    z.takeaway('Reuse a decision process with explicit adapters, not one universal frozen policy.')

    z.page('The story: make predictions useful for choosing actions', 'Advisor discussion / Specific mechanism and measured limits',
        '七步连起来的story是：保留不确定性，用反应规律连接观察与未来，显式覆盖可执行策略，再根据预期收益作选择并用真实反馈重规划。'
        '已有证据支持Simple和Arena的部分系统收益，以及结构化候选覆盖的价值；不支持belief必然增益或AgenticPay稳定超过OG。三模块分工也已有先例，贡献需要落在具体搜索和可复查机制。'
        '请老师判断这个定位是否成立，以及是否优先补相同候选数量和计算预算的控制、忠实强baseline，而不是继续追逐某个seed的最优分数。', ['S08', 'S09', 'N06', 'L01'],
        '具体候选搜索与闭环决策是否足以构成主贡献？哪一个匹配对照最能改变论文判断？')
    z.box('Proposed contribution', 'Explicit negotiation strategies.\nPrediction-based comparison of plans.\nChecked actions and real feedback.\n\nEvidence for system gains and\nstructured candidate coverage.', .55, 1.80, 5.97, 4.12, b.TEAL)
    z.box('Boundaries to retain', 'No universal benefit from belief updates.\nNo stable AgenticPay win over fair OG.\nResponse mismatch can defeat search.\n\nNext: matched candidate budgets\nand faithful strong baselines.', 6.78, 1.80, 5.97, 4.12, b.AMBER)
    z.takeaway('Claim a tested decision mechanism, not novelty from the three-module diagram alone.')

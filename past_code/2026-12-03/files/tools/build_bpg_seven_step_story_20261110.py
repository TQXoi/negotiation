"""Short results-first briefing, followed by an implementation walkthrough."""
import hashlib
import json
import math
import re
from pathlib import Path

import build_wrapup_literature_update_20261110 as previous
from bpg_overview_figure import draw_overview

base=previous.base
OriginalDeck=previous.OriginalDeck
ROOT=base.ROOT
OUT=ROOT/'runs/seven_step_story_20261110'
PPT=base.DECKDIR/'2026-11-10_BPG_Core_Results_Seven_Step_Story_EN.pptx'
NOTES=base.SHARED/'2026-11-10_BPG_七步适度精简版_中文讲稿_CN.md'
FIG=base.DECKDIR/'2026-11-10_BPG_Seven_Step_Overview_EN'
REPORT=previous.REPORT
base.BUILD=OUT
base.PPT=PPT
base.PREVIEW=PPT.with_suffix('.pdf')
base.NOTES=NOTES
base.SOURCES['E01']=('Arena 五组同协议比较','docs/negotiationarena/2026-10-02_Arena_OS对比_R与S_结果_CN.md')
base.SOURCES['E02']=('Arena 私有成本协议与实现','docs/negotiationarena/2026-10-02_Arena_OS对比_R与S_设计_CN.md')


class DiscussionDeck(OriginalDeck):
    def text(self,text,*args,**kwargs):
        y=args[1] if len(args)>1 else kwargs.get('y',0)
        if y>=7:return None
        return OriginalDeck.text(self,text,*args,**kwargs)

    def bars(self,groups,series,values,maximum=100,y=2.85,height=1.90):
        # Reserve room above the chart for the environment/protocol introduction.
        x=.95;total=11.5;gw=total/len(groups);bottom=y+height
        palette=[base.MUTED,base.AMBER,base.TEAL,base.BLUE][:len(series)]
        for tick in range(0,maximum+1,20):
            yy=bottom-height*tick/maximum;self.rect(x,yy,total,.008,base.LINE)
            self.text(str(tick),.55,yy-.10,.35,.23,10,color=base.MUTED)
        for j,label in enumerate(series):
            xx=1.0+j*2.65;self.rect(xx,2.43,.16,.16,palette[j]);self.text(label,xx+.24,2.38,2.36,.3,14)
        for i,g in enumerate(groups):
            bw=min(.53,gw/(len(series)+1.5));start=x+i*gw+(gw-bw*len(series)-.1*(len(series)-1))/2
            for j,v in enumerate(values[i]):
                xx=start+j*(bw+.1);hh=height*max(v,0)/maximum;self.rect(xx,bottom-hh,bw,hh,palette[j])
                self.text(f'{v:.1f}',xx-.08,bottom-hh-.30,bw+.18,.25,12,True,palette[j])
            self.text(g,x+i*gw+.15,bottom+.16,gw-.3,.4,16,True)

    def page(self,title,kicker,notes,sources,question=''):
        OriginalDeck.page(self,title,kicker,notes,sources)
        self.notes[-1]['question']=question
        if question:self.s.notes_slide.notes_text_frame.text+='\n\nDiscussion prompt:\n'+question
        refs=[f'{k}: {previous.REFS[k][1]}' for k in sources if k in previous.REFS]
        if refs:self.s.notes_slide.notes_text_frame.text+='\n\nPrimary references:\n'+'\n'.join(refs)

    def finish(self):
        OriginalDeck.finish(self)
        intro=f'''# 核心结果与实现讨论：英文 PPT 中文讲稿

对应：[22页英文PPT]({PPT})、[PDF预览]({PPT.with_suffix('.pdf')})。正文22页，Step 1–7每步一页，简述目的、实现与含义，详细参数另见原26页版与完整报告。实验沿用{self.data['cutoff']}冻结快照，并恢复既有多baseline结果，不新增或重选实验。

**会议路线：**第1–4页开场、架构与baseline；第5–13页介绍环境并展示核心多baseline结果；第14–20页逐步讲解Step 1–7，建议每页约45–60秒；第21页说明训练、任务与模型迁移；第22页讨论论文定位。

**这次调整：**恢复完整七步链路，删去逐项特征、网格步长、核密度、完整校准公式等细节。每步只讲关键操作与意义；Step 1明确prior与posterior，第21页区分未见任务和未见卖方。此前版本保留。

**OG 专页：**第4页区分已确认的SimpleEnv收益、特定设置的在线token节省、尚未显著的30B买方均值优势，并说明OG不需要任务专用离线拟合。

**改进版覆盖范围：**旧版有111任务全集与旧联合版56多卖方研究；v1_probe与动态版的主要确认是14个一买多卖任务、14个多商品多卖方任务，各3seeds，并非111或56全覆盖。后续Llama修正主要在14个一买多卖任务上对Qwen/Llama两类卖方确认。冻结v1另有30B买方与30B卖方扩展；后续修正未完整重跑这些模型设置。重复seed不是新增任务。

**这次修订：**Simple恢复5组经典策略与4组OS实验；Arena恢复5组同协议矩阵，另保留跨卖方确认；AgenticPay保留4方法主矩阵和Llama三方法对照；ANL恢复Boulware、RUFL及静态/收缩/拟合版本。外部baseline与本方法消融明确分开。各环境首次出现均说明角色、信息、协议、样本和指标；不同实验批次不拼成单一排行榜。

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
        '先用一页讲清BPG和主要baseline分别怎么选动作，再按环境说明规则并展示多组结果。随后沿Step 1–7逐步讲清决策，每步只讲目的和关键操作，最后说明训练迁移与贡献定位。'
        '一句话结论是：部分本地对照有系统收益，候选覆盖有受控证据，但AgenticPay没有稳定超过公平OG。我们不会把三模块架构本身说成首创。', ['S08','S09','N06'])
    z.text('What works?\nWhat exactly produces the decision?\nWhat is the paper contribution?',.75,1.84,11.7,2.10,32,True)
    z.box('Meeting route','Method map -> environments and multi-baseline results\nSeven-step walkthrough -> training, transfer and paper story',.55,4.40,12.2,1.65,base.TEAL)
    z.takeaway('Local gains and candidate evidence; no stable AgenticPay win over fair OG.')

    draw_overview(z,FIG.with_suffix('.svg'))

    z.page('Before the results: how BPG and the baselines choose actions','Method map / Shared vocabulary',
        '先把名字讲清楚。BPG从公开历史更新卖方底价概率，用响应模型给报价路径评分，再锁定动作交给语言模型表达。不是先生成很多话术再选一句。'
        'Direct是LLM直接作一次决策。OS让LLM提出多个候选、模拟每个候选之后的对话并选收益最高者。OG由代码规定让步日程和接受阈值，LLM主要负责表达。'
        'BPG使用离线拟合模型和在线belief更新；OS主要做在线模拟，预算尚未完全匹配。环境里额外的Boulware、Bayes和RUFL会在出现时说明。OS+BPG以及static/transfer/refit是混合或消融，不是独立外部算法。', ['I01','S03','E01'])
    z.text('BPG: history -> belief -> planner -> generator\nInfer seller costs -> score price plans -> express the locked action',.73,1.60,11.8,.78,22,True,base.BLUE)
    z.table(['Method','How the next action is chosen'],[
        ['Direct / single-sample LLM','One prompted decision from the dialogue'],
        ['OS-adapted','LLM candidates -> simulated continuation -> best predicted return'],
        ['OG-adapted','Fixed concession schedule + acceptance threshold -> LLM wording'],
        ['BPG (ours)','Cost distribution + fitted responses -> score explicit price plans']],y=2.48,widths=[3.3,8.9],rowh=.64,size=17)
    z.text('Local protocol adaptations; no claim of identical training data or total compute budgets.',.73,5.90,11.8,.27,14,color=base.MUTED)
    z.takeaway('External baselines test system value; hybrids and ablations test which component matters.')

    from bpg_short_story_pages import draw_og
    draw_og(z,base)

    z.page('SimpleEnv: compare against several price-setting strategies','Environment 1 / AmazonHistoryPrice',
        '这是基于商品历史价格的单买单卖、单商品自然语言谈判。双方知道自己的预算或成本，买方看不到测试卖方真实成本，每局最多6轮；同样使用Qwen3-30B-A3B。'
        '本页是修复解析后的128商品乘4次rollout，每方法512局。OG按线性日程让步；Boulware把让步放到后期；ZS用报价更新成本belief再按规则出价。ASTRA这一行明确是加BPG belief的价格适配探索，不是原始ASTRA论文成绩。'
        'BPG+reader得分0.610，相对OG提升0.124，区间[0.084,0.164]；成交率几乎相同，但成交价更低。这一批没有同协议Direct和OS，因此不把下一页分数混进本表。原ASTRA价格版0.080来自另一批，仍保留在报告。', ['S03'])
    z.text('1 buyer / 1 seller / 1 item; private budget and cost; up to 6 rounds.\nQwen3-30B-A3B; 128 items x 4 rollouts per method. Higher reward is better.',.73,1.54,11.8,.80,18)
    a=d['restored']['simple_classical']['arms']
    rows=[]
    for key,label in [('og_narrator_v2','OG-Narrator v2 (linear)'),('boulware_llm_v2','Boulware + LLM (late concession)'),('zs_bayes_v2','ZS-style Bayes + pricing rule'),('astra_price_bpgbelief','ASTRA-price + BPG belief [exploratory]'),('bpgF_dt_reader','BPG + reader (ours)')]:
        r=a[key];rows.append([label,f'{r["reward"]:.3f}',f'{r["deal"]:.1%}',f'{r["price_share"]:.3f}'])
    z.table(['Method','Reward','Deal rate','Price / budget'],rows,y=2.62,widths=[6.0,1.7,1.9,2.6],rowh=.48,size=16)
    z.text('Reward: cost-normalized buyer surplus; no deal = 0. Price / budget uses completed deals.',.73,5.73,11.8,.33,14,color=base.MUTED)
    z.takeaway('BPG vs OG: +0.124 [0.084, 0.164]; similar deal rate, lower transaction price.')

    z.page('SimpleEnv: restore the full OS and hybrid comparison','Environment 1 / A separate repeated-game study',
        '这是Simple的另一项实验，32商品，每件20局，4方法，分别做保留历史R与每局重置S，共5120局。20是局数，不是单局轮数。'
        'Direct、OS、OS换BPG对手模块、完整BPG均列出，读者才能看到系统提升和中间变体。BPG在R为0.554，S为0.590，对应OS0.153与0.144；只替换对手模块没有收益。'
        '两列是同一实验的两种交互条件，但和上一页的商品子集、版本不同，不得把0.610拿来直接减这里OS。混合行也不是严格posterior-only消融，后面会看控制更细的机制实验。', ['S04'])
    z.text('Same bilateral 6-round task; 32 items x 20 games per setting and method.\nR retains public history; S resets both agents. Qwen3-30B-A3B on both sides.',.73,1.54,11.8,.80,18)
    z.table(['Method / role in comparison','Reward R','Reward S'],[
        ['Direct / single-sample LLM','0.015','0.042'],
        ['OS (N=5)','0.153','0.144'],
        ['OS + BPG opponent module [hybrid]','0.142','0.114'],
        ['Full BPG (ours)','0.554','0.590']],y=2.65,widths=[7.0,2.6,2.6],rowh=.60,size=18)
    z.text('Separate cohort from the classical-baseline table; the hybrid is not a posterior-only swap.',.73,5.89,11.8,.27,14,color=base.MUTED)
    z.takeaway('BPG - OS: R +0.401; S +0.446. Replacing the opponent module alone does not help.')

    z.page('Arena: Direct, OS, a hybrid, and two BPG variants','Environment 2 / NegotiationArena buyer-seller task',
        'Arena这里同样是单买单卖，不是多卖方市场。卖家先开价，买方估值固定63，卖方成本21到57且设为私有；每局10回合，每方最多4次提议，成交收益为63减价格，未成交为0。'
        '同一32卖方成本乘20局，在R/S分别测5组，共6400局；双方Qwen3-30B-A3B。Direct是strategic brainstorming单次采样，OS是5候选模拟。混合行用BPG推演整条后续路径，因此不只是更换belief。'
        '两版BPG分别直接加载Simple产物与使用512局训练对话在Arena重拟合。重拟合版R/S均胜OS；迁移版S低于OS，说明适配很重要。注意这一批卖方常在语言中透露成本，隐变量推断难度有限。后页的卖方变化是独立确认，不能混表。', ['E01','E02'])
    z.text('1 buyer / 1 seller; seller opens; buyer value 63, private seller cost 21-57.\n10 turns, <=4 proposals per side; 32 seller costs x 20 games; Qwen3-30B-A3B.',.73,1.54,11.8,.80,18)
    a=d['restored']['arena_matrix']['table']
    rows=[]
    for key,label,kind in [('direct','Direct / brainstorming','Baseline'),('os','OS (N=5)','Baseline'),('os_bpg','OS + BPG rollout evaluator','Hybrid'),('bpg_transfer','BPG: Simple artifacts','Transfer'),('bpg','BPG: Arena-fitted artifacts','Ours / refit')]:
        rows.append([label,kind,f'{a[key+"_R"]["mean"]:.2f}',f'{a[key+"_S"]["mean"]:.2f}'])
    z.table(['Method','Role','Reward R','Reward S'],rows,y=2.62,widths=[6.0,2.0,2.1,2.1],rowh=.48,size=16)
    z.text('Reward = 63 - deal price; no deal = 0. R: retained history; S: reset. Sellers often reveal cost.',.73,5.74,11.8,.35,14,color=base.MUTED)
    z.takeaway('Arena-fitted BPG - OS: R +2.32 [1.13, 3.58]; S +1.35 [0.26, 2.45].')

    z.page('Arena: gains depend on the seller and interaction setting','Environment 2 / Independent seller-shift confirmation',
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

    z.page('The clearest mechanism evidence is candidate coverage','Arena / Controlled candidate and evaluator swaps',
        '这页是最接近story核心的实验。固定OS候选和后续策略，只换成BPG评估器，真实收益变化为负0.825，没有改善证据。'
        '固定BPG评估器，只把OS候选换成结构化网格候选，收益增加1.742，Holm p约0.0469。60个固定状态、668条真实卖方分支提供了受控证据。'
        '但不能说我们已精确算出belief或planner贡献百分比；候选数量与计算预算的影响尚未完全排除。后半部分要解释的就是这些候选到底是什么。', ['S08'],
        '我们的增量是候选表示、候选数量，还是后续策略覆盖？需要什么最小控制来区分？')
    z.box('Same candidates and continuation','Swap OS evaluator -> BPG evaluator\n\nPayoff difference: -0.825\nHolm p = 0.1406\n\nNo improvement established.',.55,1.70,5.97,4.20,base.AMBER)
    z.box('Same evaluator and continuation','Swap OS candidates -> structured grid\n\nPayoff difference: +1.742\nHolm p = 0.0469\n\nCandidate coverage has evidence.',6.78,1.70,5.97,4.20,base.TEAL)
    z.takeaway('60 fixed states; 668 real branches. Candidate count / compute remain a confound.')

    z.page('AgenticPay: four methods under three model settings','Environment 3 / Multi-seller natural-language trading',
        'AgenticPay包含多买方多卖方多商品任务，但本页主协议固定一买多卖的14任务，每方法3seeds；最多20轮，使用官方BuyerScore，精确价格与成交确认必须一致。'
        '这张图是原冻结主表，三个买卖方组合，每格42局。BPG对Direct收益较大，对OS均值也高，但公平OG仍很强。'
        '考虑11个场景簇后，两个30B设置的OS比较保留显著，Q14校正p为0.0703。三组对OG均未显著，因此不能只盯30B买方那根更高柱子。'
        'OS使用的v3和v4格式适配不同，30B是MoE；完整协议细节在报告。本页保留这些最影响结论的限制，不再加整页统计表。', ['S09','S21','S22'])
    rows=base.main_rows(d)
    z.text('1 buyer / multiple sellers; up to 20 turns; official BuyerScore (higher is better).\n14 tasks x 3 seeds per method; public context and exact-price deal confirmation.',.73,1.52,11.8,.72,17)
    z.bars([r[0] for r in rows],['Direct','OS-adapted','Fair OG','BPG'],[[float(v) for v in r[1:]] for r in rows],y=2.85,height=1.90)
    z.text('Labels: buyer / seller model size. All OG contrasts are non-significant.\nScenario-cluster OS tests: Q14 p=0.0703; the two 30B settings remain significant.',.73,5.38,11.8,.58,15)
    z.text('OS v3: 14B/14B and 14B/30B; v4: 30B/14B. 30B = Qwen3-30B-A3B (MoE).',.73,6.02,11.8,.23,11,color=base.MUTED)
    z.takeaway('A gain over Direct or OS is not evidence of a stable gain over fair OG.')

    z.page('AgenticPay: the Llama seller exposes a transfer limitation','Environment 3 / Matched frozen-version comparison',
        '仍是一买多卖14任务乘3seeds，买方Qwen14B，卖方改成Llama-3.1-8B。原冻结BPG没有在Llama上拟合，OS补测也已经完成。'
        '这里三方法均使用匹配任务种子与成交确认：OS28.064，BPG42.314，公平OG55.641。BPG比OS高14.25，但场景区间[-10.94,33.23]跨零，不能说稳定泛化优势。'
        '这组没有完整匹配Direct，不拿早期Direct批次凑四列。随后最新432局优化属于另一个预定种子研究，其平滑版对父版在Llama和Qwen均未确认改善；不是拿后期最佳模型替换本表。多商品同协议的BPG78.382与OG78.753接近，完整表保留在报告，不是新的胜利证据。', ['S11','S10','N06'])
    z.text('Qwen-14B buyer / Llama-3.1-8B seller; same 14-task, 3-seed protocol.\nOriginal frozen BPG had no Llama fitting; this model has since been used for development.',.73,1.54,11.8,.80,18)
    z.table(['Method','BuyerScore','Protocol'],[
        ['OS-adapted v4',f'{d["llama"]["groups"]["os_v4"]["mean_score"]:.3f}','Matched context + confirmation'],
        ['Fair OG','55.641','Matched context + confirmation'],
        ['Frozen BPG v1_probe','42.314','Matched context + confirmation']],y=2.66,widths=[4.9,2.3,5.0],rowh=.65,size=17)
    z.text('Separate 432-episode repair study: smooth model - parent = -4.13 (Llama), -2.37 (Qwen).\nBoth intervals include zero; no confirmed repair gain. Full history remains in the report.',.73,5.49,11.8,.65,15,color=base.MUTED)
    z.takeaway('BPG - OS = +14.25 [-10.94, 33.23]; fair OG still has the highest mean.')

    z.page('ANL2025: external agents and internal prediction variants','Environment 4 / Structured multi-opponent negotiation',
        'ANL是中心代理和多个边缘对手谈结构化多议题合同，目标是多笔交易的组合效用，不调用自然语言generator。这里只测试center角色，关闭对手效用共享，不是官方完整比赛。'
        '本页统一使用最终12新场景乘3对手组合，每方法36局；对手组合由Boulware、Linear、Conceder三类策略构成。外部baseline是Boulware2025与RUFL兼容版；后三行是相同v2规划核心的静态、未训练收缩和拟合预测，属于我们自己的消融。'
        '拟合版0.7810明显高于RUFL0.6839，但没有超过Boulware0.7818；相对收缩版只有0.00454，区间跨零。拟合模型并不必然提高决策收益。7方法完整结果保留报告，重复参数版合并展示。', ['S13','S16'])
    z.text('Center negotiates multi-issue contracts with several opponents; combined utility; no text.\n12 scenarios x 3 opponent profiles = 36 tests / method; opponent utilities are private.',.73,1.54,11.8,.80,18)
    a=d['restored']['anl_status']['groups'];rows=[]
    for key,label,kind in [('boulware2025','Boulware2025 (late concession)','External baseline'),('rufl2025','RUFL2025 (compatibility wrapper)','External baseline'),('static_default','BPG: static prediction','Internal ablation'),('shrink_default','BPG: untrained shrinkage','Internal ablation'),('calibrated_tuned','BPG: fitted prediction + selected planner','Ours / fitted')]:
        rows.append([label,kind,f'{a["test/"+key]["mean"]:.4f}'])
    z.table(['Method','Role','Center utility'],rows,y=2.62,widths=[6.4,3.4,2.4],rowh=.48,size=16)
    z.text('All BPG rows share the v2 planning core. Local center-role tests; not an official tournament rank.',.73,5.76,11.8,.32,14,color=base.MUTED)
    z.takeaway('Fitted BPG - RUFL: +0.0972 [0.0399, 0.1528]; no established gain over Boulware.')

    z.page('One failure explains why we need to inspect the implementation','Bridge to implementation / An AgenticPay trajectory',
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

    from bpg_seven_step_pages import draw
    draw(z,base)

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
    # All overview objects are native vector shapes/text; no raster relationships.
    from copy import deepcopy
    single=base.Presentation();single.slide_width=p.slide_width;single.slide_height=p.slide_height
    slide=single.slides.add_slide(single.slide_layouts[6])
    for shape in p.slides[1].shapes:
        assert shape.shape_type != 13
        slide.shapes._spTree.insert_element_before(deepcopy(shape._element),'p:extLst')
    slide.notes_slide.notes_text_frame.text=p.slides[1].notes_slide.notes_text_frame.text
    single.save(FIG.with_suffix('.pptx'))
    one=fitz.open();one.insert_pdf(pdf,from_page=1,to_page=1);one.save(FIG.with_suffix('.pdf'));one.close()
    pdf[1].get_pixmap(matrix=fitz.Matrix(2.5,2.5),alpha=False).save(FIG.with_suffix('.png'))
    preview=OUT/'preview';preview.mkdir(exist_ok=True)
    thumbs=[]
    for i,page in enumerate(pdf):
        pix=page.get_pixmap(matrix=fitz.Matrix(.5,.5),alpha=False)
        thumbs.append(Image.frombytes('RGB',(pix.width,pix.height),pix.samples))
        if i in [1,3,13,14,15,16,17,18,19,20,21]:page.get_pixmap(matrix=fitz.Matrix(1.25,1.25),alpha=False).save(preview/f'slide_{i+1:02}.png')
    for j in range(math.ceil(len(thumbs)/12)):
        imgs=thumbs[j*12:(j+1)*12];w,h=imgs[0].size
        im=Image.new('RGB',(w*3,h*math.ceil(len(imgs)/3)),'#DCE3EC')
        for i,img in enumerate(imgs):im.paste(img,((i%3)*w,(i//3)*h))
        im.save(preview/f'montage_{j+1}.png')
    manifest={'slides':22,'main':22,'backup':0,'overview':2,'baselines':[3,4],'result_slides':list(range(5,14)),
              'step_slides':list(range(14,21)),'scope_slide':21,'story_slides':[2,22],
              'evidence_cutoff':d['cutoff'],'footers':False,
              'pdf_preview':'Same-source vector preview, not a native Office render.',
              'files':{str(f):{'bytes':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in [PPT,PPT.with_suffix('.pdf'),NOTES]+[FIG.with_suffix(e) for e in ['.pptx','.pdf','.png','.svg']]}}
    (OUT/'package_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    d=json.loads((previous.OUT/'evidence_snapshot.json').read_text())
    restored={'simple_classical':'runs/bpg/classical_baselines/rerun/online_report.json',
              'arena_matrix':'runs/arena_repeated/report.json',
              'anl_status':'runs/anl_fitted_20261104/status.json'}
    d['restored']={k:json.loads((ROOT/v).read_text()) for k,v in restored.items()}
    d['restored_source_sha256']={v:hashlib.sha256((ROOT/v).read_bytes()).hexdigest() for v in restored.values()}
    assert all(d['restored']['arena_matrix']['complete_runs'][k]==32 for k in d['restored']['arena_matrix']['complete_runs'])
    assert d['restored']['anl_status']['stage']=='complete'
    (OUT/'evidence_snapshot.json').write_text(json.dumps(d,ensure_ascii=False,indent=2))
    z=make(d)
    validate(z,d)

"""Build an editable English meeting deck from the audited October evidence."""
from pathlib import Path
import json
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_TICK_MARK
from pptx.chart.data import CategoryChartData
from pptx.enum.text import PP_ALIGN

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/presentations_final/cross_environment/2026-10-26_BPG_research_discussion_EN_v2.pptx'
R=Presentation();R.slide_width=Inches(13.333);R.slide_height=Inches(7.5)
C={'bg':'F5F4EE','ink':'202C29','muted':'657069','green':'215E49','pale':'E6ECDC','line':'D5DBCF','white':'FFFEF9','amber':'A75C3E','sand':'DCD3B2'}
def color(k):return RGBColor.from_string(C.get(k,k))
def box(s,x,y,w,h,fill='pale',line=None):
 q=s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h));q.fill.solid();q.fill.fore_color.rgb=color(fill)
 q.line.fill.background() if line is None else None
 if line:q.line.color.rgb=color(line)
 return q

def text(s,x,y,w,h,txt,size=22,fill='ink',bold=False):
 q=s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h));tf=q.text_frame;tf.word_wrap=True
 tf.margin_left=tf.margin_right=Inches(.02);tf.margin_top=tf.margin_bottom=0
 for i,line in enumerate(txt.split('\n')):
  p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line;p.font.name='Aptos';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=color(fill);p.space_after=Pt(4);p.space_before=Pt(0)
 return q

def slide(k,title,sub='',source='',note=''):
 s=R.slides.add_slide(R.slide_layouts[6]);s.background.fill.solid();s.background.fill.fore_color.rgb=color('bg')
 text(s,.55,.27,11,.3,'BPG  /  NEGOTIATION RESEARCH                                      '+k.upper(),10,'green',True)
 text(s,.55,.88,12.2,1.15,title,32,'ink',True)
 if sub:text(s,.58,2.04,12.05,.72,sub,17,'muted')
 box(s,.56,6.91,12.2,.012,'line');text(s,.58,7.04,11.7,.28,source or 'Research briefing · 26 October 2026 · Evidence through 12 October',9,'muted')
 text(s,12.2,7.03,.6,.28,f'{len(R.slides):02}',11,'green')
 s.notes_slide.notes_text_frame.text=note+'\n\nEvidence / source:\n'+source
 return s

def callout(s,x,y,w,title,body,green=False):
 box(s,x,y,w,2.3,'green' if green else 'white');text(s,x+.22,y+.2,w-.44,.65,title,24,'white' if green else 'green',True);text(s,x+.22,y+.9,w-.44,1.3,body,17 if w<4 else 18,'pale' if green else 'muted')

def bars(s,x,y,w,h,labels,vals,maxv,emphasis=()):
 d=CategoryChartData();d.categories=labels;d.add_series('Mean buyer score',vals)
 ch=s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x),Inches(y),Inches(w),Inches(h),d).chart
 ch.has_legend=False;ch.chart_style=10
 ch.category_axis.reverse_order=True;ch.category_axis.tick_labels.font.name='Aptos';ch.category_axis.tick_labels.font.size=Pt(14)
 ch.category_axis.tick_labels.font.color.rgb=color('ink');ch.category_axis.major_tick_mark=XL_TICK_MARK.NONE
 ch.value_axis.minimum_scale=0;ch.value_axis.maximum_scale=maxv;ch.value_axis.tick_labels.font.size=Pt(11);ch.value_axis.tick_labels.number_format='0.0';ch.value_axis.major_tick_mark=XL_TICK_MARK.NONE
 ch.value_axis.has_major_gridlines=True;ch.value_axis.major_gridlines.format.line.color.rgb=color('line')
 plot=ch.plots[0];plot.gap_width=65;plot.has_data_labels=True;plot.data_labels.position=XL_LABEL_POSITION.OUTSIDE_END;plot.data_labels.number_format='0.000';plot.data_labels.font.size=Pt(14);plot.data_labels.font.color.rgb=color('ink')
 for i,p in enumerate(ch.series[0].points):p.format.fill.solid();p.format.fill.fore_color.rgb=color('green' if i in emphasis else 'sand');p.format.line.fill.background()
 return ch

def table(s,x,y,width,rows,widths=None,fs=17,rowh=.64):
 sh=s.shapes.add_table(len(rows),len(rows[0]),Inches(x),Inches(y),Inches(width),Inches(rowh*len(rows)))
 t=sh.table
 if widths:
  for c,v in zip(t.columns,widths):c.width=Inches(v)
 for i,row in enumerate(rows):
  for j,v in enumerate(row):
   c=t.cell(i,j);c.text=v;c.fill.solid();c.fill.fore_color.rgb=color('green' if i==0 else ('white' if i%2 else 'pale'))
   c.margin_left=c.margin_right=Inches(.12);c.margin_top=Inches(.09)
   for p in c.text_frame.paragraphs:p.font.name='Aptos';p.font.size=Pt(fs);p.font.color.rgb=color('white' if i==0 else 'ink');p.font.bold=i==0
 return sh

E1=json.loads((ROOT/'runs/bpg/e1_dose_response/report.json').read_text())
OG=json.loads((ROOT/'runs/bpg/classical_baselines/rerun/online_report.json').read_text())
MS=json.loads((ROOT/'runs/bpg/multi_seller/report.json').read_text())

s=slide('Research discussion','Better beliefs.\nBetter negotiation decisions.',source='BPG · Belief → Planner → Generator | Research discussion | 26 October 2026',note='开场约45秒：我们想做一个能理解对手、规划行动、最后组织语言的买家。长期目标是通用谈判，今天聚焦已有证据与下一步研究选择。数据并未更新到10月26日，实验依据截止10月12日。')
text(s,.6,3.12,7.3,1.1,'From opponent prediction to effective buyer strategy',28,'green')
text(s,.6,4.5,7.1,1.25,'An evidence-led research discussion\nWhat works, what fails, and what to test next.',21,'muted')
for i,(a,b) in enumerate([('BELIEF','Understand the opponent'),('PLANNER','Compare the consequences'),('GENERATOR','Express a locked decision')]):
 box(s,8.55,2.65+i*1.23,4.15,1.02,'green' if i==1 else 'pale');text(s,8.78,2.8+i*1.23,3.7,.28,a,12,'white' if i==1 else 'green',True);text(s,8.78,3.15+i*1.23,3.7,.4,b,18,'white' if i==1 else 'ink')

s=slide('01 / Problem','One buyer. Several sellers. Limited chances.','The next decision is not only “what price?” — it is also “which seller, and when?”',note='约1分钟。用预算100、三个卖家的例子说明问题。卖家成本、强硬风格都未知；要在探索与让步间取舍。不是成交越多越好，而是平均自身收益。示意预算不是实验参数。')
box(s,.7,3.05,2.75,1.65,'green');text(s,.94,3.27,2.25,.45,'BUYER',18,'white',True);text(s,.94,3.85,2.25,.5,'Budget: 100',23,'white')
for i,name in enumerate(['Seller A','Seller B','Seller C']):
 text(s,3.65,3.1+i*.87,.7,.5,'→',28,'green');box(s,4.45,2.95+i*.9,3.05,.76,'pale');text(s,4.65,3.09+i*.9,2.65,.45,name+' / unknown cost',13)
text(s,8.05,3.05,4.5,2.8,'Offer a lower price?\nAccept an existing quote?\nTry another seller?\nStop negotiating?',23)
text(s,.72,6.12,11.7,.5,'Goal: maximize expected buyer payoff while respecting budgets and transaction rules.',18,'green',True)

s=slide('02 / Method','Understand → decide → express','A structured decision is selected before the language model writes the message.',note='约1分钟。Belief不是一句画像，而是概率分布。响应模型既参与后验更新，也供planner推演。Generator不得修改已定价格。此处描述当前价格谈判主线，不是所有环境都共享一个模型。')
for i,(h,b) in enumerate([('01  BELIEF','Which seller costs remain plausible?\nUpdate from actions and language.'),('02  PLANNER','Which action has the best expected outcome?\nBalance payoff and failure risk.'),('03  GENERATOR','How should we say it?\nRender the chosen action and price.')]):
 callout(s,.6+i*4.22,2.95,3.95,h,b,i==1)
box(s,.6,5.4,12.1,.65,'pale');text(s,.8,5.55,11.7,.4,'Shared seller response model: explains past observations and predicts future reactions.',19,'green',True)
text(s,.7,6.22,11.8,.4,'Implication: model errors can distort both belief updates and planning.',19,'amber')

s=slide('03 / Scope','Shared principles, not yet a universal policy','Current evidence is strongest in price negotiation; environment-specific assumptions remain.',note='约45秒。主动限定universal：共享分工与接口，有环境专用似然与策略。CaSiNo是旧多议题路线，不自动属于最新BPG。AgenticPay并非证明任意组合采购。',source='Code audit: framework/bpg/; Simple_Env/multi_seller/; report dated 2026-10-23')
table(s,.65,2.95,12.0,[['Setting','Current approach','Boundary'],['Simple: one buyer / seller','Cost posterior + schedule planning','Main causal and reader evidence'],['Simple: one buyer / 3 sellers','Per-seller beliefs + outside options','Different policy from AgenticPay joint'],['AgenticPay paper version','Specialized response + joint planning','Model refitting and risk assumptions'],['Long-term target','Multiple buyers, sellers, products','Arbitrary multi-issue strategy unproven']],fs=16,widths=[3.45,4.25,4.3],rowh=.66)

s=slide('04 / Information value','The same planner benefits from better information','E1: 128 items × 4 rollouts per arm; same planner, generator, and seller-model configuration.',source='E1: runs/bpg/e1_dose_response/report.json | Paired item-level bootstrap, 95% CI',note='约1分15秒。完整belief相对冻结显著提高。Oracle只是真实成本诊断，不是最优策略上界。不能因为这张图说planner没有改进空间。噪声oracle系列也呈剂量反应，但不展示外推拟合线。')
keys=['bpgF_dt_frozen','bpgF_dt','bpgF_dt_oracle'];bars(s,.6,2.85,7.3,3.5,['Frozen prior','Full belief','Oracle diagnostic'],[E1['arms'][k]['reward'] for k in keys],.75,(1,))
text(s,8.2,3.0,4.4,.5,'Full − frozen',20,'muted');text(s,8.2,3.6,4.4,.8,'+0.046',42,'green',True);text(s,8.2,4.5,4.4,.5,'95% CI [0.011, 0.082]',18,'green');text(s,8.2,5.25,4.35,1.15,'Evidence that belief updates can improve decisions in this setting.',21)

s=slide('05 / Practical improvement','A usable language reader also improves outcomes','The reader estimates whether our offer may already exceed the seller’s cost.',source='Reader study: 2026-10-09 report; replication: 2026-10-11 classical baseline report',note='约1分钟。区别原有离散标签通道与新TF-IDF reader。组合实验的belief误差是主判据，收益是次要证据。单独校准无效，不能把组合收益全部归给校准。后续reader单独收益重复出现。30B reader离线未通过晋级，不是在线失败。')
callout(s,.65,3.0,3.85,'−0.0074','Belief pinball loss\nReader + calibration vs base')
callout(s,4.75,3.0,3.85,'+0.042','Buyer payoff\n95% CI [0.006, 0.077]',True)
callout(s,8.85,3.0,3.85,'+0.041','Reader-only payoff gain\nLater batch: CI [0.010, 0.074]')
text(s,.75,5.55,11.8,.85,'Calibration alone did not help.\nThe remaining late-game error is partly directional, not just overconfidence.',22,'amber')

s=slide('06 / Stronger baseline','Similar deal rates. Better prices.','Same-batch comparison with OG-Narrator after fixing its response parsing.',source='runs/bpg/classical_baselines/rerun/online_report.json | 128 items × 4; paired 95% CI',note='约1分钟。采用解析修复后的OG。主收益来自买得更便宜，成交率接近。不能拿E1的0.589与这里0.610跨批相减，只有同批差有归因意义。')
bars(s,.6,2.9,6.85,2.9,['OG-Narrator v2','BPG + reader'],[OG['arms'][k]['reward'] for k in ['og_narrator_v2','bpgF_dt_reader']],.75,(1,))
text(s,8,3,4.5,.8,'+0.124',42,'green',True);text(s,8,3.85,4.5,.7,'95% CI [0.084, 0.164]',19,'green')
table(s,7.7,4.75,5,[['Metric','OG','BPG'],['Deal rate','79.3%','78.9%'],['Price / budget','0.784','0.696']],fs=16,widths=[2.3,1.35,1.35],rowh=.52)

s=slide('07 / Multi-seller','Joint planning helps — but a simple cap wins','Simple extension: 1 buyer, 3 sellers; 7 total messages, at most 3 per seller.',source='runs/bpg/multi_seller/report.json | 128 items × 4; paired item-level 95% CI',note='约1分15秒。联合比逐家强，但CANO式统一报价更好。强调这是负结果不是小附注。联合成交率92.8%，CANO74.4%，平均收益却更高。初步解释是筛选便宜卖家，不代表已因果证明。')
bars(s,.6,2.8,7.25,3.65,['Independent BPG','Joint BPG','CANO-style cap'],[MS['arms'][k]['reward'] for k in ['ms_bpg_indep','ms_bpg_joint','ms_cano']],.56,(1,))
text(s,8.1,2.95,4.4,.5,'Joint − independent',20,'muted');text(s,8.1,3.48,4.4,.7,'+0.116',34,'green',True);text(s,8.1,4.16,4.4,.4,'95% CI [0.091, 0.142]',16,'green')
text(s,8.1,4.8,4.4,.5,'Joint − CANO-style cap',20,'muted');text(s,8.1,5.33,4.4,.65,'−0.065',34,'amber',True);text(s,8.1,6.02,4.4,.4,'95% CI [−0.095, −0.034]',16,'amber')

s=slide('08 / Diagnosis','Why might a fixed low price beat adaptive planning?','Two explanations need to be separated experimentally.',note='约1分钟。不要把事后解释当结论。单卖家训练成本分布不匹配可能让模型不相信低价成交；现有退路仅取已报价，未充分探索未知卖家。用2x2拆解。',source='2026-10-12 Simple multi-seller design / results; hypotheses, not established causal findings')
callout(s,.65,3,5.85,'A. Prediction mismatch','The single-seller model may underestimate acceptance of low bids in this new market.')
callout(s,6.75,3,5.85,'B. Missing exploration value','A low bid across sellers can reveal the cheap option before we start conceding.',True)
text(s,.8,5.5,11.6,1.1,'An existing quote is an outside option.\nAn unexplored seller is a potential option — and may be worth a message.',20,'green')

s=slide('09 / Failure modes','Three limits that better search alone will not solve','We need to diagnose the model–decision feedback loop.',note='约1分钟。后期样本有选择效应，不能直接说轮数导致低估。早期optimizer curse由现策略数据修复。E4是环境特定失败定义，不能推广成现实中低价必然有害。',source='10-09 reader/calibration report; 10-02 BPG report; 10-09 E1/E4 report')
rows=[('01','Late-game underestimation','At decision 5+, true cost exceeds q90 in ~42% of baseline states. Hard cases also survive longer.'),('02','The planner exploits model error','Search prefers actions with optimistic predicted value. More search can amplify a misspecified model.'),('03','Seller constraint violations','In AgenticPay, sellers may quote below cost. Treating every quote as a cost bound becomes misleading.')]
for i,(n,h,b) in enumerate(rows):
 y=2.9+i*1.13;text(s,.7,y,.6,.5,n,25,'green');text(s,1.5,y,10.9,.5,h,23,'ink',True);text(s,1.5,y+.49,10.9,.61,b,18,'muted')

s=slide('10 / Discussion','Three questions for this meeting','The goal is to choose a minimal discriminating experiment, not a longer list of methods.',note='约1分钟提出，然后留20分钟讨论。优先让学长选一个问题深入。每个问题期望得到表示、判据、最小对照，而不只是推荐某个方法。')
for i,(h,b) in enumerate([('What should we predict?','Latent cost + behavior state, or action-conditional response probabilities?'),('How should we handle model uncertainty?','Conservative model ensembles first, or a small closed-loop search?'),('What is another seller worth?','How do we compare low-price probing with conceding to an existing seller?')]):
 y=2.92+i*1.15;text(s,.7,y,.7,.5,f'Q{i+1}',19,'green',True);text(s,1.65,y,10.8,.5,h,24,'ink',True);text(s,1.65,y+.52,10.8,.58,b,18,'muted')

s=slide('11 / Next experiment','Separate the model from the action set','Proposed 2 × 2 multi-seller experiment — not yet implemented or validated.',note='约1分钟。固定seller、语言、预算与协议，保留CANO。新开发数据用于重拟合，新冻结测试用于确认。若模型改善无收益，优先行动；若更深搜索只提高预测分数，优先修模型。',source='Proposed next step from the 2026-10-23 audit and meeting plan')
table(s,.7,2.95,11.95,[['','Original action set','Add shared low-price probes'],['Original response model','Reference','Change actions only'],['Refit on multi-seller data','Change model only','Change both']],fs=19,widths=[3.8,3.65,4.5],rowh=.85)
text(s,.8,5.8,11.6,.65,'Keep CANO as a baseline. Measure payoff, deals, violations, messages, and cheap-seller selection.',20,'green',True)

s=slide('12 / Takeaway','Beliefs can help. Competition changes the problem.','What we can defend today — and what we should decide next.',note='收尾约45秒。复述结论，不说已经通用。今天希望带走两个实验与停止条件。长期多买家目标需focal-only。以下附录按需使用。')
callout(s,.65,3,5.85,'Supported today','A structured planner can use better information; a practical language reader improves buyer payoff.',True)
callout(s,6.75,3,5.85,'Still open','How to remain reliable when the seller model shifts — and when exploring other sellers matters.')
text(s,.8,5.6,11.8,.9,'Meeting output: one priority hypothesis, two minimal comparisons,\nand a clear success / failure criterion.',24,'green',True)

s=slide('Appendix A / Safety','AgenticPay: fewer invalid deals, uncertain net gain','56 multi-seller tasks × 2 runs. Below-cost transactions count as buyer failures in this protocol.',source='2026-10-09_E1E4_结果_CN.md | E4 primary overall comparison did not pass',note='按需补充。joint_refit成功局收益高但失效多；hazard降低风险也让价格变高。所有任务结果是主结论，parallel8任务子集不能代替总体。机制在这些测试任务上发现，证据有乐观偏差风险。')
table(s,.65,2.95,12,[['Method','Buyer score','Below-cost deals','Score excluding failures'],['Pairwise BPG (full)','72.91','1 / 112','73.57'],['Joint + refit','77.53','12 / 112','86.92'],['Joint + refit + hazard','76.12','4 / 112','78.97']],fs=17,widths=[4.0,2.1,2.55,3.35],rowh=.7)
text(s,.8,6.0,11.7,.6,'Hazard − full: +3.21 [−1.26, 7.52]. Reducing violations did not establish a net payoff gain.',18,'amber')

s=slide('Appendix B / Validity','What the current evidence does not establish','Keep these boundaries explicit when presenting the project.',note='正常Simple不读卖家隐藏成本，oracle另作诊断。当前BPG paper runner对BuyerAgent类所有实例生效，因此不是单一focal竞争验证。旧V60不同代码不可直接替代。反复观察first128需要新的冻结测试。',source='Code audit dated 2026-10-23; tools/agenticpay_paper_repro.py; framework/bpg/')
for i,(h,b) in enumerate([('Not yet focal-only competition','The current AgenticPay BPG runner replaces all BuyerAgent instances. Keep rival buyers fixed in a new test.'),('Not yet arbitrary multi-issue generality','CaSiNo and earlier universal-framework results are separate implementations, not automatic BPG evidence.'),('Not a fresh independent test each time','First-128 has been reused across research iterations. Confirm the frozen method on new tasks and sellers.')]):
 y=2.9+i*1.17;text(s,.75,y,11.8,.45,h,23,'green',True);text(s,.75,y+.5,11.8,.65,b,18,'muted')

s=slide('Appendix C / Reproduction','Where to inspect the implementation and evidence','The deck uses the audited October reports and existing aggregate result files.',note='这页用于代码讨论。187 tests是上一轮10月23日核查的结果，不是本次重跑；范围以旧框架与协议为主。当前PPT未新增在线实验。数字保留来源路径。')
table(s,.65,2.85,12,[['Entry point','Purpose'],['framework/bpg/','Beliefs, seller models, planner, generator'],['Simple_Env/buyer/bpg_buyer.py','Simple adapter and bpgF_dt_reader registration'],['Simple_Env/multi_seller/','Multi-seller environment and buyer policies'],['runs/bpg/{e1_dose_response, reader_cal}/','E1 and reader aggregate evidence'],['runs/bpg/{multi_seller, classical_baselines/rerun}/','Competition and corrected-baseline evidence']],fs=15,widths=[6.7,5.3],rowh=.55)
text(s,.8,6.3,11.8,.45,'Prior audit: demo and 187 tests passed. No new online experiments in this update.',15,'muted')


# New evidence and benchmark section; reorder into the main narrative below.
s=slide('Evidence update / OS control','The opponent-module swap did not improve OS','Same candidate generation and rollout planner; replace the opponent simulation module.',source='docs/simple/2026-10-01_OS复现_重复博弈对比结果_CN.md | 32 items × 20 episodes × 4 arms × 2 settings',note='学长提出的第一个对照已经做了。B是OS，C保留候选生成和规划流程，替换对手模块。R表示双方保留跨局公开历史，S每局重置。C减B没有正收益，S还显著下降。注意替换包含后验、响应模型与模板话语，不是只替换一个概率分布。完整BPG显著更强，但不能据此说belief优于OS；候选与规划流程的改变也包含在差异中。原始OS论文的环境、模型、模拟预算与这里不同。')
table(s,.65,2.9,12,[['Method / contrast','Repeated memory (R)','Reset each episode (S)'],['OS','0.153','0.144'],['OS + BPG opponent module','0.142','0.114'],['Full BPG','0.554','0.590'],['Module swap − OS (95% CI)','−0.011 [−0.105, 0.083]','−0.031 [−0.055, −0.009]']],widths=[5,3.5,3.5],fs=17,rowh=.57)
text(s,.8,6,11.8,.65,'System-level gains do not establish a better opponent model. Candidate coverage remains a hypothesis.',20,'amber',True)

s=slide('Evidence update / AgenticPay','Shared belief has no established overall payoff gain','56 multi-seller tasks × 4 arms × 2 runs; task-paired bootstrap intervals.',source='docs/shared/2026-10-03_AgenticPay联合belief-planner_结果_CN.md',note='第二个问题已经有实现和消融，但还没拿到总体正结论。最关键比较是joint与joint_indep：planner和语言保持一致，只看共享belief有没有额外作用，结果负0.35且区间跨零。不能用joint对full的子集提升证明belief有效。单买家多卖家子集的收益更支持竞争报价话术的作用。多买家多卖家子集共享belief正1.90是局部信号，需要新测试确认。')
table(s,.65,2.85,12,[['Arm','BuyerScore','What changes'],['Pairwise BPG (full)','74.59','Reference'],['Joint + shared belief','73.70','Belief, planning, leverage language'],['Joint + independent beliefs','74.06','Same joint planner and language'],['Joint, no leverage language','73.31','Remove competitive leverage']],widths=[4.5,2,5.5],fs=16,rowh=.56)
text(s,.8,5.85,11.8,.7,'Shared − independent: −0.35 [−2.78, 2.08]\nOne positive task family is not evidence of robustness across settings.',20,'amber',True)

s=slide('Evidence update / Transfer','Transfer success is not yet belief-transfer evidence','AgenticPay: 111 tasks; buyer 14B, seller 30B, original response model fitted on 14B.',source='docs/simple/2026-10-01_换卖家_重拟合与AgenticPay换卖家结果_CN.md',note='换卖家后，BPG对原生买家确实大幅领先。但不更新belief反而点估计更高，更新减冻结为负1.5，区间跨零。所以可以说系统迁移有效，不能说belief迁移有效。这111个任务并非全是多卖家。Simple单卖家跨persona合并有正证据，也不能代替多卖家验证。')
table(s,.65,2.95,7.1,[['Method','BuyerScore'],['Native buyer','37.2'],['BPG: updated belief','75.7'],['BPG: frozen belief','77.2'],['BPG: refitted model','76.7']],widths=[5,2.1],fs=19,rowh=.57)
text(s,8.1,3.1,4.4,.55,'BPG − native',20,'muted');text(s,8.1,3.7,4.4,.7,'+38.5',36,'green',True)
text(s,8.1,4.65,4.4,.65,'Updated − frozen',20,'muted');text(s,8.1,5.3,4.4,1.2,'−1.5\n95% CI [−5.2, 2.3]',24,'amber',True)

s=slide('Benchmark shortlist / Natural language','Two external markets worth a feasibility pilot','Different seller mechanisms provide complementary evidence; neither is a drop-in replacement.',source='github.com/QwenLM/E-CommerceBench | github.com/microsoft/multi-agent-marketplace',note='E-CommerceBench很贴近多供应商采购，但卖家的经济决策由确定性内核控制，LLM负责表达。它能验证可重复的推断和选择，不能单独证明对LLM卖家的泛化。完整任务还包含库存和经营，抽取采购子任务必须明确是自定义评测。Magentic有LLM买卖双方、搜索、交流、提案和支付，适合测试选择与竞争；具体价格修改权限、成本标签与策略接口要先小规模检查，不能沿用旧报告不能谈判的断言。')
callout(s,.65,2.95,5.85,'E-CommerceBench','Multiple suppliers; repeated procurement.\nDeterministic seller decisions + language rendering.',True)
callout(s,6.75,2.95,5.85,'Magentic Marketplace','LLM buyers and sellers; discovery, communication, proposals, and payments.')
text(s,.8,5.65,11.7,.9,'Pilot first: verify hidden-state access, action constraints, seller identity,\nand whether a fixed outer policy can isolate negotiation quality.',20,'green')

s=slide('Benchmark shortlist / Strategic control','Structured markets isolate coordination decisions','Useful complements to natural-language evaluation, with different claims.',source='autoneg.github.io/anl2025/ | scml.readthedocs.io | github.com/lechmazur/bazaar',note='ANL2025的核心是依次和多个对手谈，奖励取决于整组合同，适合检验跨卖家机会成本。SCML有同时进行的多个买卖合同，能检验数量、价格与需求约束。两者都不是原生自然语言任务，增加语言包装属于改造。BAZAAR是双边市场拍卖，官方关闭代理间聊天，不应该称为自然语言谈判benchmark；当前公开仓库以日志和prompt为主，不能假定已有可直接运行的完整harness。')
table(s,.65,2.95,12,[['Environment','What it tests','Main limitation'],['ANL 2025','Sequential deals; coupled utility','Structured offers, not native NL'],['SCML OneShot / Standard','Concurrent contracts; supply constraints','Supply-chain objective and protocol'],['BAZAAR','Many buyers / sellers; price learning','Double auction; inter-agent chat off']],widths=[3,4.5,4.5],fs=18,rowh=.79)
text(s,.8,6.35,11.7,.35,'PACT / TERMS: bilateral diagnostics. LLM-Deliberation: multi-party agreement.',15,'muted')

s=slide('Evaluation plan','Prove belief value with a fixed decision pipeline','A new benchmark is useful only if it tests a clearly separated claim.',source='Proposed evaluation protocol; no new benchmark runs were performed for this update.',note='先问学长是否同意两个成功判据：固定planner和generator时belief带来收益；这种增益能在新的卖家和设置上复现。对照包括direct prompt、冻结、独立更新、共享更新和oracle诊断。对手模型替换和候选集合改变分开做。固定其他买家，只替换一个focal buyer。先做Simple新测试与ANL结构化对照，再做E-Commerce采购试点；Magentic先确认接口。不同环境分数不直接平均。')
for i,(h,b) in enumerate([('Hold the planner and language fixed','Frozen → independent updates → shared updates; keep direct prompt as a system baseline.'),('Test on genuinely new sellers and settings','Hold out seller identities, behavior families, cost correlation, and market size.'),('Measure prediction and payoff separately','Calibration + response accuracy; focal-buyer payoff, failures, messages, and compute.')]):
 y=2.9+i*1.12;text(s,.75,y,11.8,.45,h,23,'green',True);text(s,.75,y+.5,11.8,.6,b,18,'muted')

# Integrate additions after the existing baseline result, then before discussion.
order=[0,1,2,3,4,5,6,16,17,18,7,8,9,19,20,21,10,11,12,13,14,15]
ids=list(R.slides._sldIdLst)
for el in ids:R.slides._sldIdLst.remove(el)
for idx in order:R.slides._sldIdLst.append(ids[idx])
for i,sl in enumerate(R.slides,1):
 for sh in sl.shapes:
  if sh.has_text_frame and sh.left>Inches(12) and sh.top>Inches(7):sh.text_frame.paragraphs[0].runs[0].text=f'{i:02}'

R.core_properties.title='BPG: Better Beliefs, Better Negotiation Decisions'
R.core_properties.subject='Research discussion: evidence, model mismatch, and multi-seller planning'
R.core_properties.author='Negotiation Research'
R.core_properties.keywords='BPG, negotiation, belief, planner, multi-seller'
OUT.parent.mkdir(parents=True,exist_ok=True);R.save(OUT)
# Structural checks: every element stays within the slide; notes and editable charts exist.
check=Presentation(OUT);outside=[]
for i,s in enumerate(check.slides,1):
 assert s.notes_slide.notes_text_frame.text.strip()
 for q in s.shapes:
  if q.left<0 or q.top<0 or q.left+q.width>check.slide_width+5 or q.top+q.height>check.slide_height+5:outside.append((i,q.name))
assert not outside,outside
print(json.dumps({'file':str(OUT),'slides':len(check.slides),'editable_charts':sum(q.has_chart for s in check.slides for q in s.shapes),'notes':len(check.slides),'out_of_bounds':outside},indent=2))

script=ROOT/'docs/shared/2026-10-26_BPG英文PPT逐页中文讲稿_v2.md'
parts=['# BPG 英文 PPT v2 中文讲稿\n\n对应 22 页新版 PPT。完整介绍约 20–25 分钟；15 分钟交流建议讲第 1–3、5–6、8–12、14–17、19 页，其余按需。第 20–22 页为附录。新增页集中回答上次交流的两个问题，并说明 benchmark 选择。以下是讲述要点，数值详见对应幻灯片。\n']
for i,sl in enumerate(R.slides,1):
 title=sl.shapes[1].text.replace('\n',' ')
 note=sl.notes_slide.notes_text_frame.text.split('\n\nEvidence / source:')[0]
 parts.append(f'## 第 {i} 页：{title}\n\n{note}\n')
script.write_text('\n'.join(parts))

"""Update the actual September 30 PPTX, preserving its original narrative and charts."""
from pathlib import Path
from copy import deepcopy
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT.parent/'2026-09-30_16_bpg_progress_report_editable_en_new.pptx'
OUT=ROOT/'docs/presentations_final/cross_environment/2026-10-27_BPG_progress_report_based_on_0930_new_EN.pptx'
r=Presentation(SRC)
BLUE='1F5A85'; INK='111827'; MUTED='4B5563'
def replace(shape,lines,size=None):
 tf=shape.text_frame
 if shape.top<Inches(6.9) and shape.top+shape.height>Inches(6.95):shape.height=Inches(6.95)-shape.top
 proto=deepcopy(tf.paragraphs[0]._p)
 tf.clear()
 for i,line in enumerate(lines):
  p=tf.paragraphs[0] if i==0 else tf.add_paragraph()
  if proto.pPr is not None:p._p.insert(0,deepcopy(proto.pPr))
  run=p.add_run();run.text=line
  run.font.name='Calibri';run.font.size=Pt(size or 19);run.font.color.rgb=RGBColor.from_string(INK)
  p.space_after=Pt(12)
def txt(s,x,y,w,h,lines,size=19,color=INK):
 q=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));replace(q,lines,size)
 q.text_frame.word_wrap=True
 for p in q.text_frame.paragraphs:
  p.space_after=Pt(10)
  for z in p.runs:z.font.color.rgb=RGBColor.from_string(color)
 return q
def new(title,note,source):
 s=r.slides.add_slide(r.slide_layouts[6])
 for q in list(r.slides[1].shapes)[:2]:
  s.shapes._spTree.insert_element_before(deepcopy(q._element),'p:extLst')
 replace(s.shapes[0],[title],28)
 s.notes_slide.notes_text_frame.text=note+'\n\nSource: '+source
 txt(s,.55,7.05,12.2,.25,[source],9,MUTED)
 return s
def tab(s,headers,rows,widths,y=1.35,rowh=.65,size=17):
 q=s.shapes.add_table(len(rows)+1,len(headers),Inches(.55),Inches(y),Inches(12.2),Inches(rowh*(len(rows)+1)))
 for c,w in zip(q.table.columns,widths):c.width=Inches(w)
 for i,row in enumerate([headers]+rows):
  for j,v in enumerate(row):
   c=q.table.cell(i,j);c.text=v;c.margin_left=Inches(.12);c.margin_top=Inches(.1)
   c.fill.solid();c.fill.fore_color.rgb=RGBColor.from_string('F2F4F7' if i==0 else 'FFFFFF')
   for p in c.text_frame.paragraphs:
    p.font.name='Calibri';p.font.size=Pt(size);p.font.bold=(i==0);p.font.color.rgb=RGBColor.from_string(INK)
 return q
# Preserve the user's eleven-slide revised deck as the actual source.
replace(r.slides[0].shapes[1],["Belief → Planner → Generator: separate opponent inference, decisions, and language.","Simple_Env, AgenticPay, and the next multi-seller evaluation suite.","Updated October 27, 2026 · Based on the September 30 revised (_new) deck.","Existing experimental results and benchmark research; no new online runs."],22)
replace(r.slides[1].shapes[2],["BPG separates belief, planning and language. Strong full-system gains do not by themselves establish the contribution of belief.","Planner: earlier comparisons show +0.395 over a single LLM in Simple and +27.2 over accepting the ask in AgenticPay. These are system/component comparisons.","Belief: later fixed-planner E1 shows +0.046 [0.011, 0.082] over frozen belief; practical reader gains also appear. Multi-seller generality remains open.","OS: our opponent-module swap does not help; the reset setting is significantly worse. Full BPG is stronger, but changes the planning pipeline too.","AgenticPay: shared − independent belief = −0.35 [−2.78, 2.08]. Seller transfer preserves system gains without establishing a benefit from updating.","Next: fixed-planner belief ablations on new sellers; complement AgenticPay with controlled multi-contract and external procurement tests."],18)
t=r.slides[2].shapes[3].table
t.cell(3,3).text='Follow-up comparisons completed (Oct 2)'
replace(r.slides[4].shapes[0],["Result 1: belief improves; online value depends on the setting"],28)
replace(r.slides[4].shapes[2],["Earlier Simple offline study: CRPS falls from 0.114 to 0.057; nominal 80% intervals cover 71–77%. Direct LLM intervals cover only 19–43%.","The early +0.046 online point estimate was not significant. A later E1 batch independently finds +0.046 [0.011, 0.082] with the same planner and generator.","These are different batches. Similar point estimates do not imply identical evidence.","AgenticPay: early belief updates raise GlobalScore by +6.3 [2.9, 9.9], while buyer score changes by −0.5. Multi-seller attribution needs a separate test.","Oracle cost is an information diagnostic, not a bound on optimal strategy. Prediction quality and decision quality must both be measured.","CRPS measures distributional error, normalized by budget here; it is not simply the absolute error of a point estimate."],19)
replace(r.slides[5].shapes[3],["The planner scores offers with a learned seller-response model. The +0.046 RL gain is from an earlier run; a rerun found +0.017, not significant."],17)
replace(r.slides[6].shapes[4],["Historical comparison: BPG reaches 0.565 without training; the paper's best zero-shot entry is 0.402.","Planner training reaches 0.611 in this batch; RLVR's trained model reaches 0.766. The planner's RL gain did not hold up in a rerun.","At the same RL-game budget, end-to-end training reaches 0.210 and is still improving.","Generator RL is now complete: price-locked wording training did not help final payoff (−0.014). It is no longer an ongoing experiment."],18)
replace(r.slides[7].shapes[3],["BPG − native = +36.0 [29.7, 42.0] BuyerScore over 111 tasks. Updating adds +6.3 [2.9, 9.9] GlobalScore without an established buyer-score gain.","The paper's Qwen3-14B score is not reproduced exactly here; compare methods within our fixed protocol.","BuyerScore rewards early, favorable, valid transactions; failure and below-cost deals must remain in the aggregate.","Follow-up tests now include OS module replacement, shared-belief ablation and seller transfer. The next sections replace the original open TODOs with their results."],18)
replace(r.slides[8].shapes[2],["OS generates candidate strategies, simulates the opponent and selects a strategy by predicted outcome. The predict-and-plan idea overlaps with BPG.","Our posterior and fitted response model differ from an LLM simulator. This is a representation difference, not yet evidence of superior decisions.","The Simple control keeps OS candidate generation and rollout planning fixed, and swaps in the BPG opponent module. Results follow on the next slide.","The swap changes posterior sampling, response behavior and template utterances together; it is not a posterior-only intervention.","Cross-seller sharing has also been implemented. Its usefulness must be tested rather than inferred from the Bayesian architecture.","Arena follow-ups exist, but replace more of the rollout evaluator; they are not the same clean comparison as the Simple opponent-module test."],19)
replace(r.slides[9].shapes[2],["The original concern remains: a system can outperform direct prompting while belief updates add little to buyer payoff.","The new AgenticPay joint model uses a shared market-cost factor, independent seller uncertainty, joint planning and competitive leverage language.","To isolate sharing, compare it with independent beliefs under the same joint planner and language. The overall gain is not established.","Simple multi-seller tests expose a second issue: a fixed low-price cap beats current joint planning. Better prediction and better action coverage must be separated.","Seller-specific priors are tested in the transfer slide. A preserved system advantage is not sufficient evidence that belief updating generalizes."],20)
replace(r.slides[10].shapes[2],["Freeze candidates, planner, generator and budgets; compare frozen, independently updated and shared beliefs on fresh tasks.","Separate response-model refitting from low-price probing in a 2 × 2 multi-seller experiment. Keep a CANO-style fixed cap as a baseline.","For OS, compare a common candidate pool, then separately test adding the DT planner's best candidate.","The 30B reader did not pass later offline promotion; use the validated reader evidence rather than carrying forward the old deployment plan.","Hold out seller identities, behavior families and market settings. Replace only one focal buyer and keep competitors fixed.","The next slides compare external benchmarks and propose a staged evaluation portfolio."],19)
# Add follow-up evidence immediately after related original sections.
s=new('Result 1 update: better information and a usable reader','先讲固定planner的E1，再讲reader。两批数据不能跨批相减。校准只调证据权重，单独校准无增益。30B reader并未通过后续离线晋级，不应继续沿用旧稿“上线它”的计划。','E1 report.json; Oct 9 reader/calibration report; Oct 11 classical baseline report')
tab(s,['Comparison','Payoff change [95% CI]','Interpretation'],[['Full belief − frozen (E1)','+0.046 [0.011, 0.082]','Same planner and generator'],['Reader + calibration − base','+0.042 [0.006, 0.077]','Combined intervention'],['Reader alone, later batch','+0.041 [0.010, 0.074]','Independent later comparison']], [4.5,3.2,4.5],rowh=.8)
txt(s,.55,4.9,12.2,1.7,['Calibration alone did not help. Do not assign the combined gain entirely to calibration.','Calibration weights the evidence likelihood: p(r | h) ∝ p₀(r)L(h | r)^β. It can weaken or strengthen the evidence.','Later reader results support a practical information channel; multi-seller benefit still needs its own test.'],19)
s=new('Result 3 update: a corrected external baseline','这是同批修复解析后的OG对照。收益差主要表现为价格更好，不能拿旧批次分数相减。','runs/bpg/classical_baselines/rerun/online_report.json | 128 items × 4')
tab(s,['Method','Mean reward','Deal rate','Price / budget'],[['OG-Narrator v2','0.4854','79.3%','0.784'],['BPG + reader','0.6095','78.9%','0.696']],[4.5,2.4,2.4,2.9],rowh=.8)
txt(s,.55,4.3,12.2,1.8,['BPG + reader − OG = +0.124 [0.084, 0.164].','Similar deal rates, lower purchase prices. This is a full-method comparison, not a belief-only ablation.','Earlier RLVR figures remain on the previous slide as historical paper/protocol comparisons.'],21)
s=new('Problem 2 update: shared belief in AgenticPay','重点是joint与joint_indep。56任务总体不显著；不能用某个任务族正结果替代总体。','Oct 3 AgenticPay joint-belief report | 56 tasks × 4 arms × 2 runs')
tab(s,['Arm','BuyerScore','Controlled contrast'],[['Pairwise BPG (full)','74.59','System reference'],['Joint + shared belief','73.70','Belief + planning + leverage language'],['Joint + independent beliefs','74.06','Same joint planner and language'],['Joint without leverage','73.31','Language ablation']],[4.4,2,5.8],rowh=.63)
txt(s,.55,4.8,12.2,1.9,['Shared − independent: −0.35 [−2.78, 2.08]. Overall belief gain is not established.','Only-multi-seller subset: joint − no-leverage = +4.77 [1.39, 8.89], supporting a local language effect.','Multi-buyer/multi-seller subset: shared − independent = +1.90 [0.52, 3.46]; a local signal requiring fresh confirmation.'],19)
s=new('Problem 2 update: multi-seller planning is still incomplete','这是内部Simple扩展，不是独立外部benchmark。联合规划的优势不是共享belief的对照。固定低报价更好，提醒我们要分离响应模型失配和探索价值。','runs/bpg/multi_seller/report.json | 128 items × 4; 1 buyer, 3 sellers')
tab(s,['Policy','Mean reward','Paired comparison [95% CI]'],[['Independent BPG','0.2756','Reference'],['Joint BPG','0.3914','Joint − independent: +0.116 [0.091, 0.142]'],['CANO-style fixed cap','0.4561','Joint − cap: −0.065 [−0.095, −0.034]']],[4,2.2,6],rowh=.8)
txt(s,.55,4.7,12.2,1.8,['Joint planning helps, but a fixed low-price cap performs better.','Two hypotheses: the response model misjudges low bids; the planner undervalues exploring another seller.','Next test: original/refitted response model × original/probing action set.'],20)
s=new('Benchmark choice: natural-language markets','这两种环境都值得试点。E-Commerce的决策内核确定性，Magentic的协议支持协商但具体定价约束需核查。不能再简单声称Magentic无法谈判。','github.com/QwenLM/E-CommerceBench | github.com/microsoft/multi-agent-marketplace')
tab(s,['Environment','Why relevant','What it does not establish'],[['AgenticPay (existing)','LLM buyers/sellers; multiple products','System gains are not belief attribution'],['E-CommerceBench','Repeated procurement across suppliers','Deterministic seller decisions; LLM rendering'],['Magentic Marketplace','LLM agents; discovery, communication, proposals','Verify default price constraints and hidden-state access']],[3.2,4.4,4.6],rowh=.95,size=18)
txt(s,.55,5.5,12.2,1.1,['E-Commerce procurement extraction is a custom subtask, not the official full benchmark.','Magentic: run a feasibility pilot before claiming controlled price-negotiation evaluation.'],19)
s=new('Benchmark choice: controlled coordination environments','ANL是顺序多合同，SCML是并发供应链合同；都不原生支持自然语言。它们用于检验策略机制，而不是语言生成。BAZAAR关闭代理间聊天。','autoneg.github.io/anl2025/ | scml.readthedocs.io | github.com/lechmazur/bazaar')
tab(s,['Environment','Strategic challenge','Boundary'],[['ANL 2025','Sequential contracts; utility over all deals','Structured offers; not native language'],['SCML OneShot / Standard','Concurrent buying/selling; supply constraints','Different protocols and supply-chain objectives'],['BAZAAR','Many buyers and sellers; double auction','Inter-agent chat off; full runner availability unverified']],[3.3,4.4,4.5],rowh=.95,size=18)
txt(s,.55,5.5,12.2,1.1,['PACT and TERMS-Bench: bilateral diagnostics, not multi-seller evidence.','LLM-Deliberation: multi-party, multi-issue agreement; not supplier selection.'],19)
s=new('Recommended portfolio and evidence standard','请学长帮助确定表示与判据。先不同时接入所有benchmark。需要固定planner下的收益和新卖家设置下复现。','Proposal, not completed experiments | Detailed sources in the companion Chinese report')
txt(s,.55,1.3,12.2,5.4,['Keep AgenticPay for LLM negotiation; use fresh tasks and replace only one focal buyer.','Prioritize ANL 2025 for coupled-deal planning, then pilot E-CommerceBench procurement. Check Magentic interfaces before a larger integration.','Compare frozen, independent and shared belief under identical planning, language and budgets. Direct prompt remains a system baseline.','Hold out sellers, behavior families, task instances and market settings. Report task-paired intervals and subgroup results separately.','Success means better prediction AND an established overall payoff gain in a fixed pipeline, with replication in preselected new settings.','Decision for this meeting: what should belief predict, and which minimal experiment can reject our preferred explanation?'],20)

s=new('Problem 1 update: the controlled OS module comparison','这页回答上次交流的第一个问题。R是双方保留历史，S是每局重置。模块替换无正收益，S显著更差；完整BPG的优势不能归给belief。候选偏高是待检验解释。','docs/simple/2026-10-01_OS复现_重复博弈对比结果_CN.md')
tab(s,['Method / contrast','Repeated memory (R)','Reset each episode (S)'],[['OS','0.153','0.144'],['OS + BPG opponent module','0.142','0.114'],['Full BPG','0.554','0.590'],['Module swap − OS (95% CI)','−0.011 [−0.105, 0.083]','−0.031 [−0.055, −0.009]']],[5,3.6,3.6],rowh=.7)
txt(s,.55,5.2,12.2,1.4,['32 items × 20 episodes × 4 methods × 2 settings; both agents Qwen3-30B-A3B.','Full BPG changes candidate and planning choices. Its gains cannot isolate a single component.','This is an adapted Simple test, not an exact reproduction of every original OS setting.'],18)
s=new('Problem 3 update: does belief transfer to a new seller?','这是原稿最后提出的换卖家问题。111任务并非全是多卖家。系统优势保留，但更新比冻结没有证明收益。Simple单卖家persona有正信号，不等于多卖家泛化。','docs/simple/2026-10-01_换卖家_重拟合与AgenticPay换卖家结果_CN.md')
tab(s,['Method','BuyerScore','Comparison'],[['Native buyer','37.2','Reference'],['BPG: updated belief','75.7','BPG − native: +38.5 [32.2, 45.0]'],['BPG: frozen belief','77.2','Updated − frozen: −1.5 [−5.2, 2.3]'],['BPG: refitted model','76.7','Refit − old: +1.0 [−3.1, 5.0]']],[4.4,2,5.8],rowh=.7)
txt(s,.55,5.2,12.2,1.4,['111 AgenticPay tasks; buyer 14B, seller 30B; original response model fitted on 14B.','System transfer succeeds; an additional benefit from belief updates is not established.','Require new seller identities and settings with fixed planning before claiming general belief transfer.'],19)

order=[0,1,2,3,4,11,5,6,12,7,8,18,9,13,14,19,10,15,16,17]
ids=list(r.slides._sldIdLst)
for el in ids:r.slides._sldIdLst.remove(el)
for i in order:r.slides._sldIdLst.append(ids[i])
notes={2:'开场直接说明：系统有效不等于belief有效。今天重点汇报上次两个问题的结果。',3:'先讲Simple的收益公式。不同环境的分数不直接混合，Arena后续结果存在但本次重点是Simple的模块对照。',4:'沿用原稿三模块架构。响应模型既解释观测，也帮助planner预测；action lock保证语言不会改价。',5:'早期与后续E1恰好有相似的点估计，但区间不同。不要将两个批次当成同一个结果。',7:'保留原稿planner结果，补充RL增益复现不稳定。',8:'这是历史RLVR对照；generator RL已经结束且没有带来最终收益。',10:'保留原稿AgenticPay主结果，但解释收益可能来自规划和协议处理。',11:'介绍与OS的重叠，然后自然过渡到下一页确切的模块替换实验。',13:'这里解释为什么多卖家需要单独消融，随后两页讲共享belief与Simple多卖家结果。',17:'将原来的正在做改成明确下一步：固定planner，分开模型与候选，再测试新卖家。'}
for n,sl in enumerate(r.slides,1):
 if n>1:txt(sl,12.35,7.12,.4,.23,[str(n)],10,MUTED)
 if n in notes:sl.notes_slide.notes_text_frame.text=notes[n]
 if not sl.notes_slide.notes_text_frame.text.strip():sl.notes_slide.notes_text_frame.text='本页沿用用户提供的_new底稿结构；结合后续更新区分历史结果与新证据。'
# Preserve columns and charts while fitting revised prose to available space.
r.slides[0].shapes[1].height=Inches(3.5)
r.slides[6].shapes[3].height=Inches(1.1)
r.slides[12].shapes[0].width=Inches(12.2)
r.slides[12].shapes[2].height=Inches(5.5)
r.slides[16].shapes[2].height=Inches(5.5)
from PIL import ImageFont
def fit(tf,w,h):
 tf.margin_top=tf.margin_bottom=0
 for para in tf.paragraphs:para.space_after=Pt(4)
 def used():
  total=0;aw=(w-tf.margin_left-tf.margin_right)/914400*96
  for para in tf.paragraphs:
   if not para.text:continue
   size=max([z.font.size.pt for z in para.runs if z.font.size] or [para.font.size.pt if para.font.size else 18])
   font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',max(1,round(size*96/72)))
   count=1;line=''
   for word in para.text.split():
    candidate=(line+' '+word).strip()
    if font.getlength(candidate)>aw and line:count+=1;line=word
    else:line=candidate
   total+=count*size*96/72*1.17+4*96/72
  return total
 for attempt in range(20):
  if used()<=h/914400*96:break
  for para in tf.paragraphs:
   base=para.font.size.pt if para.font.size else 18
   para.font.size=Pt(max(9,base-0.5))
   for run in para.runs:
    if run.font.size:run.font.size=Pt(max(9,run.font.size.pt-0.5))
for sl in r.slides:
 for q in sl.shapes:
  if q.has_text_frame:fit(q.text_frame,q.width,q.height)
  if q.has_table:
   for a,row in enumerate(q.table.rows):
    for b,c in enumerate(row.cells):fit(c.text_frame,q.table.columns[b].width,row.height)
r.core_properties.title='BPG Progress Report — Updated from the September 30 revised deck'
r.save(OUT)
lines=['# 基于 0930 _new 底稿的新版 PPT：讲述要点','底稿：/work5/qixint/2026-09-30_16_bpg_progress_report_editable_en_new.pptx。20页；约20–25分钟。保留原稿任务、架构、四项结果、问题与下一步的顺序，新增证据嵌入对应章节。']
for i,sl in enumerate(r.slides,1):lines += [f'## 第 {i} 页：{sl.shapes[0].text}',sl.notes_slide.notes_text_frame.text]
(ROOT/'docs/shared/2026-10-27_基于0930_new_PPT讲述要点_CN.md').write_text('\n\n'.join(lines))
check=Presentation(OUT);bad=[]
for i,sl in enumerate(check.slides,1):
 for q in sl.shapes:
  if q.left<0 or q.top<0 or q.left+q.width>check.slide_width+10 or q.top+q.height>check.slide_height+10:bad.append((i,q.name))
print(OUT);print('Slides:',len(check.slides),'Charts:',sum(q.has_chart for sl in check.slides for q in sl.shapes),'Bounds warnings:',bad)

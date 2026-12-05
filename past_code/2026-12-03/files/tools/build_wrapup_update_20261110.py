"""Update the full supervisor briefing, preserving earlier dated artifacts.

Reuses the September 30 '_new' theme and original 25-slide narrative, corrects
stale status, inserts four evidence/next-experiment slides, and preserves notes.
"""
import hashlib
import json
from pathlib import Path
import re
import math
import build_wrapup_package_20261107 as base

ROOT=base.ROOT
BUILD=ROOT/'runs/wrapup_update_20261110'
REPORT=ROOT/'docs/shared/2026-11-10_BPG_Wrapup_导师汇报更新_CN.md'
PPT=base.DECKDIR/'2026-11-10_BPG_Wrapup_Supervisor_Update_EN.pptx'
NOTES=ROOT/'docs/shared/2026-11-10_BPG_Wrapup_PPT中文讲稿_CN.md'
base.BUILD=BUILD;base.PPT=PPT;base.PREVIEW=PPT.with_suffix('.pdf');base.NOTES=NOTES
base.SOURCES.update({
    'N01':('11月9日动态预测三种子结果','runs/ap_iterative_20261109/final_analysis.json'),
    'N02':('11月10日修正三种子结果','runs/ap_llama_repair_20261110/final_analysis.json'),
    'N03':('历史轨迹机制诊断','runs/ap_llama_repair_20261110/historical_diagnosis.json'),
    'N04':('新恢复候选实验协议','runs/ap_recovery_20261110/manifest.json'),
    'N05':('新恢复候选运行快照','runs/ap_recovery_20261110/status.json')})


def load(rel):return json.loads((ROOT/rel).read_text())


def data():
    d=base.snapshot()
    d['nov9']=load('runs/ap_iterative_20261109/status.json')
    d['nov10']=load('runs/ap_llama_repair_20261110/status.json')
    d['stats10']=load('runs/ap_llama_repair_20261110/final_analysis.json')
    d['next']=load('runs/ap_recovery_20261110/status.json')
    for folder,expected in [('ap_iterative_20261109',642),('ap_reconfirm_followup_20261109',42),('ap_llama_repair_20261110',516)]:
        audits=load(f'runs/{folder}/audits.json')
        assert sum(a['tasks'] for a in audits)==expected and all(a['passed'] for a in audits)
    assert d['nov9']['stage']==d['nov10']['stage']=='complete'
    (BUILD/'evidence_snapshot.json').write_text(json.dumps(d,ensure_ascii=False,indent=2))
    return d


def score(d,date,phase,block,arm):return d[date]['groups'][f'{phase}/{block}/{arm}']['mean']


def rows9(d):
    return [[name]+[f'{score(d,"nov9",phase,b,a):.2f}' for a in ['v1','r1_dynamics','og']]
            for name,phase,b in [('Q14 multi-seller','confirmation','primary'),('Q14 multi-product','confirmation','single_buyer_multi_product'),('Llama seller','transfer','unseen_seller')]]


def rows10(d):
    return [[name]+[f'{score(d,"nov10","confirmation",b,a):.2f}' for a in ['v1','r1_dynamics','combined_repair','og']]
            for name,b in [('Llama seller','unseen_seller'),('Qwen-14B seller','primary')]]


def report(d):
    old=(ROOT/'docs/shared/2026-11-08_BPG_Wrapup_框架与Story版_CN.md').read_text()
    body=old[old.index('**阅读路线：**'):]
    body=body.replace('## 8. AgenticPay：最新最终主结果','## 8. AgenticPay：原冻结主结果（与新修正批次分开）')
    body=body.replace('## 14. 目前收尾状态与是否还要实验','## 14. 原收尾矩阵与仍存在的范围缺口')
    body=body.replace('### 1.4 现在的结果把故事带到了哪里','### 1.4 现在的结果把故事带到了哪里\n\n11月9–10日两轮追加改进均未证明稳定战胜公平OG。新修正版本不取代原冻结主版本；Llama开发已反复使用该模型和任务，不能再称首次未见模型盲测。最新数字及进行中的实验见第0节。')
    next_completed=sum(g['completed'] for g in d['next']['groups'].values())
    intro=f'''# BPG 项目导师汇报：框架、Story 与最新实验证据

**快照：{d['cutoff']}（北京时间）。** 本报告保留完整框架、OS机制分析和各环境结果，新增两轮已完成改进的正负结果。英文PPT与本报告同步生成；旧日期版本保留。

## 0. 这次希望与导师讨论的核心结论

**完整belief–planner系统在部分本地OS/Direct对照上有收益，最直接的机制证据仍是结构化候选覆盖；我们尚未证明在AgenticPay上稳定优于公平OG。** 不把“发现模型失配”当成“修复已经提高收益”，也不把更多实验局数当成更强的独立泛化证据。

当前适合讨论论文范围和证据定位；不适合汇报“已经全面解决多卖方泛化”。新的候选/评估器流水线已经启动，尚无完整确认结论。是否继续追求AgenticPay优势，应以固定协议的结果与对论文主张的价值判断，不以某个seed是否领先决定。

### 0.1 两轮已完成追加实验

11月9日：两轮开发、三种子确认与Llama补充，合计684局有效记录，含12局smoke。11月10日第一轮修正：516局有效记录，含12局smoke，于04:53完成。合计1200局是执行工作量，**不是1200个独立场景**；多个版本复用了相同任务模板。

第一轮动态预测结果如下，每格14任务×3seeds。两类Qwen任务使用Qwen-14B买卖方；Llama设置买方仍为Qwen-14B。数值为官方BuyerScore，越高越好。

{base.mdtable(['设置','原改进版v1','动态版','公平OG'],rows9(d))}

动态版对Qwen两个设置的v1均值提高约4分，但Llama上下降3.11分；全部六项配对区间跨零。多商品对OG均值+3.93不是稳定优势。Llama单独确认修正得到43.55，对OG仅+0.85，同样不显著。[N01]

最新组合修正版冻结后结果：

{base.mdtable(['卖方设置','原改进版v1','动态父版','组合修正版','公平OG'],rows10(d))}

Llama组合版−动态父版 **+0.84，探索性95%区间[-14.45,12.05]**；组合版−OG **−8.35，区间[-34.18,8.27]**。Qwen组合版−动态父版−0.89。六项确认比较的区间均跨零，Holm校正p均为1.0。不能把不显著解释为方法等效。[N02]

Llama正收益成交：v1 20/42，动态父版22/42，组合版23/42，OG 28/42。组合版的非正收益成交从父版8局降至6局，但超时从12局增至13局；局部模式改善没有转化为明显总收益。开发阶段单改报价转移或单改belief分别为33.87、32.28，均低于动态父版48.88；组合49.37。只依据开发选组合，确认后没有再挑版本。

两轮种子不同，不能拿某方法旧批次分数与另一个方法新批次分数作公平排名。最新动态父版反而高于v1，也说明上一轮平均退步并不是已经确认的确定性机制。

### 0.2 查到什么，以及还不能归因什么

第一，旧动态评估器会降低精确接受概率，却在失败后的模拟中保持原报价。实际Llama动态轨迹有471次按卖方报价接受，仅31次同价回复，其余127次涨价、313次降价。Qwen对应51次均同价。计数包含同一局反复尝试，不是独立样本。[N03]

第二，卖方报价并不总是合法底价证据。Llama可能报出低于自身底价的价格，价格一致也可能得到负BuyerScore。旧posterior会过度相信连续低报价；新anchor保留不确定性，但同历史重放显示更谨慎的belief未必改变选择，甚至会出现差几分钱的报价。这提示仍需检查候选与评估器的组合。

第三，失败轨迹不是自动成立的因果对照：614次可比较决策中只有93次与旧评估器动作或价格不同；有些损失对局双方价格动作相同，卖方文字却已不同。不能将全部−3.11归因为动态模型，不能用隐藏底价指导部署策略。隐藏标签只作事后诊断。

### 0.3 正在进行的下一轮：固定belief，拆开候选与评估器

新流水线状态：`{d['next']['stage']}`，截至快照有效完成{next_completed}/432局。这是运行进度，不是性能结论。[N04][N05]

| 研究版本 | 唯一主要变化 | 要回答的问题 |
|---|---|---|
| smooth_response | 附近报价共享失败反馈；近价回应平滑处理 | 评估器是否错误奖励了价格边界附近的策略？ |
| recovery_bank | 增加此前失败报价及belief分位数生成的合法恢复报价 | 是否没有可用的回退/恢复动作？ |
| smooth_recovery | 两项结合 | 是否需要候选与评估器同时修正？ |

三个研究版本共用上一轮组合版的belief、生成器和交易协议；不修改卖方prompt，不读取当前隐藏底价，不按模型名称分支，不新增离线拟合。沿用旧离线模型的成本仍需披露。

协议：12局smoke；六方法×两个卖方设置×14任务共168局开发；只按完整开发均值选一个版本并冻结；随后选定版/组合父版/OG，在两个设置各14任务×3seeds，共252局确认。总上限432局。完整保存源码、参数、选择理由、失败尝试和负结果。新seeds是重复验证，不是新的任务盲测。

### 0.4 建议向导师如实这样讲

“我们的主线仍然是把对手预测转成可执行决策。Simple和Arena的本地系统结果以及固定候选/评估器实验，支持结构化候选搜索的价值。但在AgenticPay，公平OG很强；我们追加了两轮诊断和改进，仍没有稳定胜出。Llama上的失败帮助我们定位了响应模型与协议执行的失配，不过修复后的收益很小。现在进一步固定belief，只比较评估器和候选覆盖。希望与您确认：论文是否以结构化决策及其适用边界为主线，AgenticPay作为严格外部验证；还是必须先达到跨卖方稳定优于OG，再扩大主张。”

建议确认的取舍：保留有受控证据的系统与候选贡献；将普适belief优势、training-free及所有卖方通胜排除出摘要；对仍缺的56任务完整拓扑覆盖、真正未见任务/卖方、同资源预算比较单独列明，不宣称本轮已补齐。

最新证据：[动态迭代](/work5/qixint/negotiation_final/runs/ap_iterative_20261109/final_analysis.json)、[修正确认](/work5/qixint/negotiation_final/runs/ap_llama_repair_20261110/final_analysis.json)、[新流水线实时报告](/work5/qixint/negotiation_final/docs/shared/2026-11-10_BPG响应概率与恢复候选_流水线_CN.md)。

以下第1–16节保留完整框架与原冻结研究；历史批次按原定义报告，未用新修正版的最佳分数替换。

'''
    REPORT.write_text(intro+body)


OriginalDeck=base.Deck


class UpdatedDeck(OriginalDeck):
    def page(self,title,kicker,notes,sources):
        if title=='The paper story should match the strongest evidence':self.updates()
        if title=='BPG Negotiation: Wrapup':
            notes=notes.replace('Llama OS正在补齐，状态以本页快照为准。','Llama OS已完成。两轮追加修正未证明稳定超过OG，新增页将展示全部结论。')
        if title=='AgenticPay: the final matched comparisons':title='AgenticPay: original frozen comparisons'
        if title=='The frozen improvement helps, but does not beat fair OG':kicker='14 / Earlier frozen cohort; before Nov 9 repairs'
        if title=='Llama transfer remains a difficult boundary':kicker='15 / Original frozen transfer cohort'
        if title=='Lower online token use is a qualified result':kicker='16 / Cost in the original frozen cohorts'
        if title=='The paper story should match the strongest evidence':
            notes='主张保持克制：结构化候选的受控证据较强，AgenticPay尚未稳定超过公平OG。Llama OS已完成；两轮修正均没有证明稳定提升。新流水线正在检查候选和评估器，不能提前写成功。请导师确认论文范围、强基线差距与停止继续开发的判断标准。'
            sources=['S08','N01','N02','N04']
        super().page(title,kicker,notes,sources)

    def text(self,text,*args,**kwargs):
        text=text.replace('Finish the matched Llama OS control.','Llama OS control is complete.\nNew repairs have not beaten OG.')
        text=text.replace('Ready for a scope / story discussion; complete the remaining control honestly.','Discuss scope now; the new pipeline has no confirmed gain yet.')
        text=text.replace('Chinese wrapup report, editable DOCX and PDF.','Updated Chinese Markdown report and PDF slide preview.')
        return super().text(text,*args,**kwargs)

    def updates(self):
        d=self.data
        super().page('Nov 9: dynamic prediction did not establish a win','New evidence / 684 audited episodes, including smoke',
            '这一轮684局包括开发、确认、补充和smoke，不能当成684个独立任务。动态版在Qwen两组相对旧版均值提高约4分，但Llama下降。所有主对比区间跨零，不能宣称多商品已经稳定胜过OG。表内使用同一批种子配对，不能跨表取最优值。',['N01'])
        self.table(['Setting','BPG v1','Dynamic','Fair OG'],rows9(d),widths=[4.1,2.7,2.7,2.7],rowh=.84,size=20)
        self.text('Each cell: 14 tasks x 3 seeds. Higher BuyerScore is better.\nMulti-product vs OG: +3.93; 95% interval [-7.35, 21.43].',.73,5.28,11.8,.77,18)
        self.takeaway('A promising development ranking did not become a stable confirmation gain.')

        super().page('Nov 10: the repair adds little over its dynamic parent','New evidence / 516 audited episodes; confirmation complete',
            '最新516局均完成。表是冻结后的三种子结果。组合修正版在Llama仅比动态父版高0.84分，仍比OG低8.35分。正收益成交父版22、组合23、OG28，均为42局。Qwen比动态父版下降0.89。全部区间跨零。单改响应和单改belief在开发中也未胜出，不能只展示组合的最好开发点。',['N02'])
        self.table(['Seller','BPG v1','Dynamic','Repair','Fair OG'],rows10(d),widths=[3.4,2.2,2.2,2.2,2.2],rowh=.86,size=18)
        self.text('Llama repair - parent: +0.84; 95% interval [-14.45, 12.05].\nLlama repair - OG: -8.35; 95% interval [-34.18, 8.27].',.73,4.49,11.8,.84,19,True,base.AMBER)
        self.text('Positive-score deals on Llama: parent 22/42; repair 23/42; OG 28/42.',.73,5.57,11.8,.43,17)
        self.takeaway('No stable improvement. Preserve the original main version and negative results.')

        super().page('A model mismatch is real; its reward impact is not isolated','Diagnosis / Public histories and controlled replay',
            '旧动态模型降低接受概率，却在失败分支保持报价不变；Llama却不断改价。旧belief还可能过分相信低报价。结构性失配可以从代码和轨迹确认，但不能把小幅退步全归因于它：同历史614次比较仅93次动作或价格不同，而且相同seed并不保证语言轨迹相同。只改belief不一定改变最终行动。',['N03','N02'])
        self.box('Observed mismatch','471 exact-price attempts on Llama:\n31 repeats, 127 increases, 313 decreases.\n\nQwen: 51 / 51 repeat the price.',.55,1.7,5.97,3.96,base.AMBER)
        self.box('What this does not prove','Repeated actions are not independent samples.\n\nBetter belief estimates do not automatically select better actions.',6.78,1.7,5.97,3.96,base.BLUE)
        self.takeaway('Repair response scoring and candidate coverage; verify actual payoff, not just belief.')

        super().page('Next pipeline: separate evaluator and candidate changes','In progress / Fixed protocol, archived versions',
            '新实验已经启动，尚无完整确认结果。三个研究版本固定相同belief、生成器及协议，只改评估器、候选或二者。12局smoke、168局开发、252局确认，上限432。只在开发中选版本，之后三种子确认对照父版和OG。不修改卖方，不读测试底价，不把新seed叫新任务盲测。',['N04','N05'])
        self.table(['Research arm','Change under a fixed belief'],[
            ['Response only','Share failure evidence across nearby offers'],
            ['Candidates only','Allow explicit recovery offers above the current ask'],
            ['Both','Test whether scoring and coverage must change together']],widths=[3.3,8.9],rowh=.82,size=18)
        count=sum(g['completed'] for g in d['next']['groups'].values())
        self.text(f'Snapshot: {d["next"]["stage"]}; {count}/432 valid episodes completed.\n12 smoke + 168 development + 252 confirmation episodes.',.73,5.18,11.8,.84,18)
        self.takeaway('An active experiment is not evidence of improvement. No automatic version replacement.')


def validate(d):
    import pymupdf as fitz
    from PIL import Image,ImageDraw
    deck=base.Presentation(PPT);assert len(deck.slides)==29
    assert all(s.notes_slide.notes_text_frame.text.strip() for s in deck.slides)
    pdf=fitz.open(PPT.with_suffix('.pdf'));assert len(pdf)==29
    preview=BUILD/'preview';preview.mkdir(exist_ok=True)
    thumbs=[]
    for i,page in enumerate(pdf):
        pix=page.get_pixmap(matrix=fitz.Matrix(.48,.48),alpha=False)
        im=Image.frombytes('RGB',[pix.width,pix.height],pix.samples);thumbs.append(im)
        if i in range(20,25):page.get_pixmap(matrix=fitz.Matrix(1.2,1.2),alpha=False).save(preview/f'slide_{i+1:02d}.png')
    w,h=thumbs[0].size;montage=Image.new('RGB',(w*4,h*math.ceil(len(thumbs)/4)),'#DCE3EC')
    for i,im in enumerate(thumbs):montage.paste(im,((i%4)*w,(i//4)*h))
    montage.save(preview/'montage.png')
    alltext='\n'.join(sh.text for s in deck.slides for sh in s.shapes if sh.has_text_frame)
    assert 'Finish the matched Llama OS control' not in alltext
    for s in deck.slides:
        for sh in s.shapes:
            assert sh.left>=0 and sh.top>=0 and sh.left+sh.width<=deck.slide_width+2000 and sh.top+sh.height<=deck.slide_height+2000
    files=[REPORT,PPT,PPT.with_suffix('.pdf'),NOTES]
    manifest=dict(cutoff=d['cutoff'],slides=29,original_narrative_slides=25,new_slides=4,
        editable_tables=sum(sh.has_table for s in deck.slides for sh in s.shapes),
        preview='Same-source vector PDF, not a PowerPoint/LibreOffice render.',
        files={str(p):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files})
    (BUILD/'package_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2));print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':
    d=data();report(d);base.Deck=UpdatedDeck;base.make_deck(d);validate(d)

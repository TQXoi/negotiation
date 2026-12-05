"""Build editable English slides and Chinese reports from one evidence snapshot.

PPTX and its vector PDF preview share the same layout primitives. No experiment
files are edited. The original September 30 '_new' deck supplies the theme and
the narrative order; outdated claims are rewritten against current evidence.
"""
import hashlib
import html
import json
import math
from pathlib import Path
import re
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

sys.path.insert(0,'/tmp/bpg_wrapup_docdeps')
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from docx import Document
from docx.shared import Inches as DI, Pt as DP
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]
SHARED=ROOT/'docs/shared'
DECKDIR=ROOT/'docs/presentations_final/cross_environment'
BUILD=ROOT/'runs/wrapup_package_20261107'
TEMPLATE=ROOT.parent/'2026-09-30_16_bpg_progress_report_editable_en_new.pptx'
PPT=DECKDIR/'2026-11-07_BPG_Wrapup_EN.pptx'
PREVIEW=PPT.with_suffix('.pdf')
REPORT=SHARED/'2026-11-07_BPG完整Wrapup报告_CN.md'
NOTES=SHARED/'2026-11-07_BPG_Wrapup_PPT中文讲稿_CN.md'
W,H=13.3333333333,7.5
INK='111827';BLUE='2563EB';TEAL='0F766E';AMBER='B45309';MUTED='64748B';LIGHT='F1F5F9';LINE='DCE3EC';WHITE='FFFFFF';RED='B42318'

SOURCES={
 'S01':('架构、训练来源与历史结果总览','docs/shared/2026-11-05_BPG_Wrapup_导师汇报版_CN.md'),
 'S02':('OG 实现、固定轨迹与候选估值诊断','docs/shared/2026-11-05_补测进展与OG机制解释_CN.md'),
 'S03':('Simple 经典 baseline 修复与结果','docs/shared/2026-10-11_经典baseline补充_结果_CN.md'),
 'S04':('Simple OS 20局与重复博弈','docs/simple/2026-10-01_OS复现_重复博弈对比结果_CN.md'),
 'S05':('Simple 无离线拟合策略筛选','docs/shared/2026-11-02_无离线拟合策略筛选_实时报告_CN.md'),
 'S06':('单体 RL 对照及预算限制','docs/simple/2026-09-30_同预算单体RL对照结果_CN.md'),
 'S07':('Arena OS 复现与跨卖方复核','docs/shared/2026-10-31_OS复现与跨卖家对比_复核报告_CN.md'),
 'S08':('固定候选／评估器机制实验','docs/shared/2026-11-01_OS与BPG评估器和候选机制_实验结果_CN.md'),
 'S09':('AgenticPay 最终原定配对统计','runs/wrapup_final_20261107/paired_analysis.json'),
 'S10':('AgenticPay 逐版本开发、确认与迁移','runs/ap_refinement_20261104/paired_analysis.json'),
 'S11':('Llama 冻结 BPG 与 OS 匹配对照','runs/llama_os_control_20261107/status.json'),
 'S12':('单局学习三种子验证','docs/shared/2026-11-03_BPG单局学习_三seed配对分析_CN.md'),
 'S13':('ANL2025 外部迁移与兼容层复核','docs/shared/2026-11-04_ANL2025迁移复核_持续更新_CN.md'),
 'S14':('ANL belief guard 研究','docs/shared/2026-11-04_ANL_belief诊断与改进_持续更新_CN.md'),
 'S15':('ANL 停止交易与组合规划','docs/shared/2026-11-04_ANL组合规划与停止交易_持续更新_CN.md'),
 'S16':('ANL 拟合与最终测试比较','runs/anl_fitted_20261104/test_comparison.json'),
 'S17':('ANL 同参数重复性复核','docs/shared/2026-11-05_ANL同参数重复性复核_CN.md'),
 'S18':('旧111任务论文版 AgenticPay','docs/agenticpay/2026-09-29_论文版本对齐_BPG_Qwen3-14B结果_CN.md'),
 'S19':('旧56任务联合belief研究','docs/shared/2026-10-03_AgenticPay联合belief-planner_结果_CN.md'),
 'S20':('内部 Simple 多卖方扩展','docs/shared/2026-10-12_SimpleEnv多卖家版_结果_CN.md'),
 'S21':('11场景簇统计敏感性','runs/wrapup_final_20261107/scenario_cluster_sensitivity.json'),
 'S22':('收益、成交、轮次、token 成本表','runs/wrapup_final_20261107/descriptive_summary.json'),
}


def read(rel):return json.loads((ROOT/rel).read_text())


def snapshot():
    now=datetime.now(ZoneInfo('Asia/Shanghai'))
    data=dict(cutoff=now.strftime('%Y-%m-%d %H:%M'),cutoff_en=now.strftime('%d %b %Y, %H:%M CST'),
              main=read('runs/wrapup_final_20261107/descriptive_summary.json'),
              paired=read('runs/wrapup_final_20261107/paired_analysis.json')['comparisons'],
              robust=read('runs/wrapup_final_20261107/scenario_cluster_sensitivity.json')['comparisons'],
              llama=read('runs/llama_os_control_20261107/status.json'),
              llama_audits=read('runs/llama_os_control_20261107/audits.json'))
    data['llama_valid']=sum(a['tasks'] for a in data['llama_audits'] if a['phase']=='formal' and a.get('passed'))
    data['llama_complete']=data['llama']['stage']=='complete' and data['llama_valid']==42
    if data['llama_complete']:data['llama_paired']=read('runs/llama_os_control_20261107/paired_analysis.json')
    data['source_sha256']={key:dict(path=str(ROOT/path),sha256=hashlib.sha256((ROOT/path).read_bytes()).hexdigest())
                           for key,(_,path) in SOURCES.items()}
    BUILD.mkdir(parents=True,exist_ok=True)
    (BUILD/'evidence_snapshot.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
    return data


def main_rows(d):
    lookup={(r['setting'],r['method']):r for r in d['main']}
    return [[name]+[f'{lookup[block,arm]["mean_score"]:.2f}' for arm in ['direct','os','og_handshake','v1_probe']]
            for block,name in [('q14_final','14B / 14B'),('buyer30b','30B / 14B'),('seller30b','14B / 30B')]]


def mdtable(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|']+
                     ['| '+' | '.join(map(str,r))+' |' for r in rows])


def write_report(d):
    valid=d['llama_valid'];ll=d['llama'];n=ll['completed_new_formal']
    if d['llama_complete']:
        status='42/42 局正式实验全部完成并通过协议审计'
        p=d['llama_paired']['primary'];lo,hi=p['exploratory_ci95']
        llama=f'三个种子均有效。OS v4 BuyerScore 为 {ll["groups"]["os_v4"]["mean_score"]:.3f}，冻结 BPG 为 42.314，公平 OG 为 55.641。'
        llama+=f'按预声明的11场景簇分析，BPG−OS = {p["mean_delta"]:+.3f}，探索性95%区间 [{lo:.3f},{hi:.3f}]，双侧精确 p={p["exact_sign_flip_p"]:.5f}。'
        llama+=f'与此前九项场景比较合计十项的敏感性 Holm p={d["llama_paired"]["joint_family10_sensitivity_holm_p"]:.5f}。原九项主检验不改。'
    else:
        status=f'已结束 {n}/42 局，其中完整批次通过审计 {valid}/42 局；状态 {ll["stage"]}'
        llama=f'截至快照，{status}。BPG/OG 各42局已完整冻结；OS 未形成完整三种子比较。本报告与PPT不展示不等样本量的并排收益排名，也不依据单个种子判定胜负。'
    rows=[]
    for block,name in [('q14_final','Q14'),('buyer30b','30B买方'),('seller30b','30B卖方')]:
        for ref,label in [('os','OS'),('og_handshake','OG')]:
            key=block+'/v1_probe_minus_'+ref;r=d['paired'][key];q=d['robust'][key];lo,hi=r['exploratory_ci95']
            rows.append([name+' vs '+label,f'{r["mean_delta"]:+.3f}',f'[{lo:.3f}, {hi:.3f}]',f'{r["holm_p_family9"]:.4f}',f'{q["holm_p_family9"]:.4f}'])
    text=(ROOT/'tools/wrapup_20261107/report_cn.md.in').read_text()
    replacements={'CUTOFF':d['cutoff'],'LLAMA_STATUS':status,'LLAMA_SECTION':llama,
        'AP_MAIN_TABLE':mdtable(['买方 / 卖方','Direct','OS-adapted','公平OG','BPG v1_probe'],main_rows(d)),
        'AP_STATS_TABLE':mdtable(['比较','均值差','任务级探索性95% CI','任务级Holm p','场景级Holm p'],rows),
        'SOURCES':'\n\n'.join(f'[{k}] [{label}]({ROOT/path})' for k,(label,path) in SOURCES.items())}
    for k,v in replacements.items():text=text.replace('{{'+k+'}}',v)
    assert '{{' not in text
    REPORT.write_text(text)
    return text


FONTDIR=Path('/usr/share/fonts/truetype/liberation')
for name,file in [('Deck','LiberationSans-Regular.ttf'),('DeckBold','LiberationSans-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(FONTDIR/file)))
pdfmetrics.registerFont(UnicodeCIDFont('STSong-Light'))


def wrap(text,width,font,size):
    lines=[]
    for paragraph in str(text).split('\n'):
        words=paragraph.split(' ');line=''
        for word in words:
            nxt=(line+' '+word).strip()
            if line and pdfmetrics.stringWidth(nxt,font,size)>width:
                lines.append(line);line=word
            else:line=nxt
        lines.append(line)
    return lines


class Deck:
    def __init__(self,data):
        self.data=data;self.p=Presentation(str(TEMPLATE))
        for sid in list(self.p.slides._sldIdLst):
            self.p.part.drop_rel(sid.rId);self.p.slides._sldIdLst.remove(sid)
        self.p.slide_width=Inches(W);self.p.slide_height=Inches(H)
        DECKDIR.mkdir(parents=True,exist_ok=True)
        self.pdf=canvas.Canvas(str(PREVIEW),pagesize=(W*72,H*72));self.pdf.setTitle('BPG Negotiation: Wrapup')
        self.notes=[];self.checks=[];self.n=0

    def rect(self,x,y,w,h,fill=WHITE,line=None):
        sh=self.s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        sh.fill.solid();sh.fill.fore_color.rgb=RGBColor.from_string(fill)
        if line:sh.line.color.rgb=RGBColor.from_string(line);sh.line.width=Pt(.7)
        else:sh.line.fill.background()
        self.pdf.setFillColor(colors.HexColor('#'+fill))
        self.pdf.setStrokeColor(colors.HexColor('#'+(line or fill)))
        self.pdf.rect(x*72,(H-y-h)*72,w*72,h*72,fill=1,stroke=bool(line))
        return sh

    def text(self,text,x,y,w,h,size=20,bold=False,color=INK):
        font='DeckBold' if bold else 'Deck';lines=wrap(text,w*72-2,font,size);leading=size*1.16
        needed=(len(lines)-1)*leading+size*1.2
        assert needed<=h*72+2,f'Slide {self.n}: text overflow {needed:.1f}>{h*72:.1f}: {text[:70]}'
        assert x>=0 and y>=0 and x+w<=W+.01 and y+h<=H+.01
        sh=self.s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=sh.text_frame
        tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0;tf.word_wrap=False
        for i,line in enumerate(lines):
            p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=line
            p.font.name='Arial';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=RGBColor.from_string(color)
            p.space_before=p.space_after=Pt(0);p.line_spacing=1.16
        self.pdf.setFont(font,size);self.pdf.setFillColor(colors.HexColor('#'+color))
        for i,line in enumerate(lines):self.pdf.drawString(x*72,(H-y)*72-size*.94-i*leading,line)
        self.checks.append(dict(slide=self.n,text=text,lines=len(lines),size=size,bounds=[x,y,w,h]))
        return sh

    def page(self,title,kicker,notes,sources):
        if self.n:self.pdf.showPage()
        self.n+=1;self.s=self.p.slides.add_slide(self.p.slide_layouts[6])
        self.rect(0,0,W,H)
        self.text(kicker.upper(),.55,.20,11.7,.23,11,True,TEAL)
        self.text(title,.55,.58,12.15,.65,27,True)
        self.rect(.55,1.30,12.2,.018,BLUE)
        self.text('BPG  /  '+self.data['cutoff_en'],.55,7.09,6.0,.22,10,color=MUTED)
        self.text(' | '.join(sources),7.0,7.09,5.0,.22,10,color=MUTED)
        self.text(f'{self.n:02d}',12.29,7.04,.45,.3,13,True,MUTED)
        self.s.notes_slide.notes_text_frame.text=notes+'\n\nEvidence:\n'+'\n'.join(k+': '+str(ROOT/SOURCES[k][1]) for k in sources)
        self.notes.append(dict(slide=self.n,title=title,notes=notes,sources=sources))

    def box(self,title,body,x,y,w,h,accent=BLUE):
        self.rect(x,y,w,h,LIGHT);self.rect(x,y,.045,h,accent)
        self.text(title,x+.18,y+.15,w-.36,.54,20,True,accent)
        self.text(body,x+.18,y+.84,w-.36,h-.96,18)

    def takeaway(self,text,y=6.28):
        self.rect(.55,y,12.2,.57,'EAF2FF')
        self.text(text,.73,y+.12,11.84,.35,17,True,BLUE)

    def table(self,headers,rows,x=.55,y=1.63,widths=None,rowh=.63,size=17):
        widths=widths or [12.2/len(headers)]*len(headers)
        allrows=[headers]+rows
        table=self.s.shapes.add_table(len(allrows),len(headers), Inches(x), Inches(y), Inches(sum(widths)),Inches(rowh*len(allrows))).table
        for j,w in enumerate(widths):table.columns[j].width=Inches(w)
        for i,row in enumerate(allrows):
            xx=x
            for j,value in enumerate(row):
                fill=INK if i==0 else (LIGHT if i%2 else WHITE);color=WHITE if i==0 else INK
                cell=table.cell(i,j);cell.fill.solid();cell.fill.fore_color.rgb=RGBColor.from_string(fill)
                cell.margin_left=Inches(.12);cell.margin_right=Inches(.08);cell.margin_top=Inches(.10);cell.margin_bottom=0
                cell.vertical_anchor=MSO_ANCHOR.TOP
                lines=wrap(str(value),(widths[j]-.20)*72,'DeckBold' if i==0 else 'Deck',size)
                assert len(lines)*size*1.16<=rowh*72-8,f'Table overflow slide{self.n} cell{i},{j}: {value}'
                tf=cell.text_frame;tf.word_wrap=False
                for k,line in enumerate(lines):
                    p=tf.paragraphs[0] if k==0 else tf.add_paragraph();p.text=line;p.font.name='Arial';p.font.size=Pt(size)
                    p.font.bold=i==0;p.font.color.rgb=RGBColor.from_string(color);p.space_after=Pt(0);p.line_spacing=1.16
                self.pdf.setFillColor(colors.HexColor('#'+fill));self.pdf.rect(xx*72,(H-y-(i+1)*rowh)*72,widths[j]*72,rowh*72,fill=1,stroke=0)
                self.pdf.setFont('DeckBold' if i==0 else 'Deck',size);self.pdf.setFillColor(colors.HexColor('#'+color))
                for k,line in enumerate(lines):self.pdf.drawString((xx+.12)*72,(H-y-i*rowh-.10)*72-size*.94-k*size*1.16,line)
                xx+=widths[j]
        return y+len(allrows)*rowh

    def bars(self,groups,series,values,maximum=100,y=2.05,height=3.65):
        x=.95;total=11.5;gw=total/len(groups);base=y+height
        palette=[MUTED,AMBER,TEAL,BLUE][:len(series)]
        for tick in range(0,maximum+1,20):
            yy=base-height*tick/maximum;self.rect(x,yy,total,.008,LINE)
            self.text(str(tick),.55,yy-.10,.35,.23,10,color=MUTED)
        for j,label in enumerate(series):
            xx=1.0+j*2.65;self.rect(xx,1.57,.16,.16,palette[j]);self.text(label,xx+.24,1.52,2.36,.3,14)
        for i,g in enumerate(groups):
            bw=min(.53,gw/(len(series)+1.5));start=x+i*gw+(gw-bw*len(series)-.1*(len(series)-1))/2
            for j,v in enumerate(values[i]):
                xx=start+j*(bw+.1);hh=height*max(v,0)/maximum;self.rect(xx,base-hh,bw,hh,palette[j])
                self.text(f'{v:.1f}',xx-.08,base-hh-.30,bw+.18,.25,12,True,palette[j])
            self.text(g,x+i*gw+.15,base+.16,gw-.3,.4,16,True)

    def finish(self):
        self.p.core_properties.title='BPG Negotiation: Wrapup and Evidence Boundaries'
        self.p.core_properties.subject='Structured search, opponent prediction, and executable negotiation'
        self.p.core_properties.comments='Updated from the narrative/style of 2026-09-30 _new. All numerical claims use the recorded evidence snapshot.'
        self.p.save(PPT);self.pdf.save()
        NOTES.write_text('# 英文 PPT 对应中文讲稿\n\n结果快照：'+self.data['cutoff']+'（北京时间）。\n\n'+
            '\n\n'.join(f'## 第 {n["slide"]} 页：{n["title"]}\n\n{n["notes"]}\n\n证据：'+', '.join(n['sources']) for n in self.notes))
        (BUILD/'slide_content_and_layout.json').write_text(json.dumps(dict(notes=self.notes,text_checks=self.checks),ensure_ascii=False,indent=2))


def make_deck(d):
    z=Deck(d)
    z.page('BPG Negotiation: Wrapup','Research discussion',
        '今天的重点是收尾后的证据究竟支持什么。我们保留belief、planner、generator三模块，但将主要贡献收窄到结构化搜索和可执行规划。各环境的负结果与公平性限制都会一起展示。Llama OS正在补齐，状态以本页快照为准。',['S01','S09'])
    z.text('Structured search and executable planning\nfor language-based negotiation',.73,1.85,11.7,1.40,35,True)
    z.text('Belief -> Planner -> Generator',.75,3.55,11.3,.6,26,False,BLUE)
    z.text('SimpleEnv / AmazonHistoryPrice  |  NegotiationArena\nAgenticPay  |  ANL2025',.75,4.43,11.3,.9,21,color=MUTED)
    z.takeaway('Full-system gains are supported. A universal belief advantage is not.')

    z.page('One-minute summary','01 / What we can claim',
        '先给结论。系统对Direct和部分OS有明确收益；固定评估器的机制实验支持结构化候选覆盖。AgenticPay没有稳定超过公平OG，Llama和ANL都有局限。我们不再把belief必须在每个环境显著作为论文前提。',['S08','S09','S21'])
    z.box('Supported','Full-system gains over local Direct / OS controls.\n\nStructured candidate coverage has controlled evidence.',.55,1.65,3.93,4.15,TEAL)
    z.box('Conditional','Lower buyer inference tokens on Qwen14B.\n\nBenefits depend on seller behavior and execution protocol.',4.70,1.65,3.93,4.15,BLUE)
    z.box('Not established','A universally better belief evaluator.\n\nStable gains over fair OG or across all seller families.',8.85,1.65,3.93,4.15,AMBER)
    z.takeaway('Position the paper around reliable decisions, with explicit limits.')

    z.page('The task changes across environments','02 / Problem and metrics',
        '四类环境的分数不能横向比较。Simple和Arena主要是单卖方谈判，AgenticPay有多卖方多商品，ANL是结构化多对手组合效用而不是自然语言。我们共享方法结构，但并不是一套完全不变的代码。',['S01','S13','S18'])
    z.table(['Environment','Interaction','Primary outcome'],[
        ['SimpleEnv','One buyer, one seller; price','Normalized buyer reward'],
        ['NegotiationArena','Single / repeated negotiation','Buyer payoff'],
        ['AgenticPay','Multiple sellers / products','Official BuyerScore'],
        ['ANL2025','Structured multi-deal negotiation','Center combined utility']],widths=[3.0,5.2,4.0],rowh=.80,size=17)
    z.takeaway('Do not compare raw scores across benchmarks or protocol versions.')

    z.page('One buyer, three responsibilities','03 / Framework',
        '用三个简单问题解释架构：对方可能怎么回应，我应该采取什么动作，我该怎样表达。离线响应模型是独立训练产物；在线只用公开历史更新判断。价格和接受动作由代码锁定。多卖方环境仍需要线程、商品和成交协议适配。',['S01','S02'])
    for x,title,body in [(.55,'1. Predict','What might the seller accept?\nHow might it counter?'),(4.72,'2. Plan','Compare explicit prices and continuation schedules.'),(8.89,'3. Express','Lock the action and price.\nGenerate language that executes it.')]:
        z.box(title,body,x,2.05,3.87,2.55)
    z.text('>',4.46,2.99,.27,.40,25,True,BLUE);z.text('>',8.63,2.99,.27,.40,25,True,BLUE)
    z.text('Input: public history + buyer budget / utility + protocol',.65,1.57,11.9,.4,19,True)
    z.rect(.55,4.95,12.2,.91,LIGHT)
    z.text('Offline response models inform prediction and planning.\nNew public feedback updates the next decision.',.76,5.10,11.7,.65,18)
    z.takeaway('No buyer-LLM fine-tuning does not mean no task-specific training.')

    z.page('OS and OG are substantive baselines','04 / What differs',
        'OS本身也是生成候选、模拟未来、选择最好，所以best-of-N不是创新点。OG则用规则决定价格、LLM负责表达，是直接挑战我们贡献的强基线。本地OG还拿到了相同上下文和成交确认适配。BPG与OS的训练资源并不完全相同。',['S02','S08'])
    z.table(['Method','Decision rule','Opponent / language model'],[
        ['Direct','LLM chooses the next move','Native prompting'],
        ['OS-adapted','N=5 candidates + dialogue rollouts','Online LLM simulation'],
        ['OG-adapted','Linear concession; accept at threshold','Shared narrator + confirmation'],
        ['BPG','Structured plans + expected value','Fitted responses + online belief']],widths=[2.30,5.0,4.9],rowh=.85,size=16)
    z.takeaway('The contribution must exceed “we predict, then choose the best action.”')

    z.page('Evidence is organized by question','05 / Experimental map',
        '这里区分系统有效、机制、迁移和边界，不把不同批次凑成一个排行榜。当前504局AgenticPay主表含420新增和84复用；各行有开发和复用样本，不能简单加总为独立样本量。',['S04','S07','S08','S09','S16'])
    z.table(['Question','Study','Evidence unit'],[
        ['Does the system help?','Simple / Arena / AgenticPay','Paired items, sequences or tasks'],
        ['Why does it help?','60 states; 668 real branches','Fixed candidates / evaluator'],
        ['Does it transfer?','Seller style, backbone, products','Frozen versions + matched seeds'],
        ['Where does it fail?','Fair OG, Llama, online-only, ANL','Negative results retained']],widths=[3.0,4.65,4.55],rowh=.83,size=16)
    z.takeaway('420 new + 84 reused valid episodes in the final AgenticPay main table.')

    z.page('SimpleEnv: gains beyond direct prompting','06 / Result 1',
        'Simple的本地实验是比较强的系统证据。基础BPG相对native有很大提升；另一个修复解析后的OG对照中，reader版0.610对OG0.485，两者成交率接近，因此不是单纯多成交。注意这些是不同批次，不将其当同一表中的完全等预算消融。',['S03','S06'])
    z.table(['Local comparison','Baseline','BPG','Paired difference'],[
        ['128 items x 4; base system','Native: -0.001','Base: 0.565','+0.566 [0.498, 0.633]'],
        ['Corrected classical baseline','OG: 0.485','+ reader: 0.610','+0.124 [0.084, 0.164]']],widths=[4.0,2.3,2.5,3.4],rowh=1.0,size=16)
    z.box('Price quality matters','OG and BPG + reader both close about 79% of deals.\nPurchase price / budget: about 0.78 for OG vs 0.70 for BPG.',.55,4.15,12.2,1.65,TEAL)
    z.takeaway('Local paired evidence; not an exact reproduction of RLVR paper numbers.')

    z.page('OS: twenty games, not twenty turns','07 / Result 2: SimpleEnv',
        '这里的20是20次谈判局。R跨局保留历史，S每局重置。完整BPG明显超过OS，但仅把BPG对手模块接到OS并没有提升，因此不能把全部差值归给belief。两个方法还存在离线数据与结构变化，不能声称完全同训练预算。',['S04'])
    z.table(['Method','R: history retained','S: reset each game'],[
        ['LLM baseline','0.015','0.042'],['OS','0.153','0.144'],
        ['OS + BPG opponent module','0.142','0.114'],['Full BPG','0.554','0.590']],widths=[6.0,3.1,3.1],rowh=.72,size=18)
    z.text('Full BPG - OS: R +0.401 [0.309, 0.491]; S +0.446 [0.352, 0.534]',.70,5.57,11.8,.43,18,True,BLUE)
    z.takeaway('32 items x 20 games x 4 methods x R/S = 5,120 episodes.')

    z.page('Arena: seller behavior changes the result','08 / Result 3',
        'Arena完成3800局。表里是保留历史的R设置，统计单位是十条完整序列，而非所有单局。三个30B卖方行为条件有优势，4B条件没有；独立局S的四个条件均未显著。我们复现了部分OS现象，但没有对上原论文全部绝对数字。',['S07'])
    z.table(['Seller, repeated setting','OS','BPG','Difference','Holm p'],[
        ['Qwen30B brainstorm','18.920','21.900','+2.980','0.0078'],
        ['Qwen30B fairness','15.600','21.890','+6.290','0.0078'],
        ['Qwen30B cunning','2.885','9.975','+7.090','0.0117'],
        ['Qwen4B brainstorm','20.385','21.055','+0.670','0.3379']],widths=[4.55,1.85,1.85,2.1,1.85],rowh=.77,size=17)
    z.text('Independent-game setting: no significant gain in the four seller conditions.',.72,5.77,11.8,.4,17,color=AMBER)
    z.takeaway('Not every seller benefits; repeated sequences are the inference unit.')

    z.page('Candidate coverage has the clearest mechanism evidence','09 / Controlled intervention',
        '控制实验把候选和评估器分开，后续策略与话术保持一致，再用真实卖方重放。换评估器并不更好；固定评估器换结构化候选有收益。这是我们把贡献落在结构化搜索的最直接依据。区间未多重校正，主结论按Holm检验。',['S08'])
    z.box('Same OS candidates','Swap only the evaluator:\nOS -> BPG\n\nActual gain: -0.825\nHolm p = 0.1406\nNo evidence of improvement.',.55,1.65,5.97,4.35,AMBER)
    z.box('Same BPG evaluator','Swap the candidates:\nOS -> structured grid\n\nActual gain: +1.742\nHolm p = 0.0469\nSupports better candidate coverage.',6.78,1.65,5.97,4.35,TEAL)
    z.takeaway('60 fixed states, 668 real-seller branches; not a percentage attribution.')

    z.page('AgenticPay: the final matched comparisons','10 / Result 4',
        '这是当前最重要的外部主表，每格42局。BPG对Direct明显更好，相对OS也有较大均值优势，但OG很强。30B是MoE。OS在30B买方采用v4格式约束，在另两组为v3，要在论文表注中公开区分。均值图的不确定性在下一页。',['S09','S21','S22'])
    rows=main_rows(d);z.bars([r[0] for r in rows],['Direct','OS-adapted','Fair OG','BPG'],[[float(v) for v in r[1:]] for r in rows],height=3.35)
    z.text('OS v3: 14B/14B and 14B/30B; v4: 30B/14B. 30B = Qwen3-30B-A3B-Instruct-2507 (MoE).',.75,6.01,11.7,.23,11,color=MUTED)
    z.takeaway('Buyer / seller models; 14 tasks x 3 seeds per cell. Means only.')

    z.page('Related tasks make uncertainty more important','11 / Statistical robustness',
        '原定统计按14任务，后来注意Task1到4是同一夹克场景，补做11场景聚类。两个30B设置的OS比较仍显著，Q14校正p到0.070。因此不能写所有设置都稳健显著。这个敏感性分析没有改变均值，也没有替换数据。',['S09','S21'])
    z.table(['BPG - OS','Mean gain','Holm p: 14 tasks','Holm p: 11 scenarios'],[
        ['14B / 14B','+25.964','0.0161','0.0703'],['30B / 14B','+37.483','0.0011','0.0088'],
        ['14B / 30B','+26.790','0.0044','0.0293']],widths=[3.1,2.1,3.2,3.8],rowh=.82,size=17)
    z.text('All three comparisons against fair OG remain non-significant.\n30B buyer: +7.985; task-bootstrap 95% CI [-7.212, 26.437].',.75,5.24,11.7,.76,18,color=AMBER)
    z.takeaway('Keep the prespecified test and the scenario-cluster sensitivity side by side.')

    z.page('Why a simple OG policy can be hard to beat','12 / Strong baseline',
        'OG不是直接prompt。它由代码从半预算开始线性让步；卖方价低于计划价就精确接受。语言模型只负责表达，还共享上下文和确认适配。这种慢让步能利用愿意继续降价的卖方，因此我们不能把复杂度本身当作优势。',['S02'])
    z.text('Planned offer = budget x (0.5 + 0.5 x normalized time)',.73,1.72,11.8,.62,23,True,BLUE)
    z.box('Budget = 150; horizon = 20','Planned offers: 75 -> 78.95 -> 82.89 -> 86.84 -> 90.79 ...\nAccept the exact seller ask once it is below the planned offer.',.55,2.66,12.2,1.90,TEAL)
    z.text('No fitted seller model. One constrained narrator call per decision.\nSame public context and exact-price confirmation as BPG.',.77,4.98,11.7,.88,20)
    z.takeaway('Beating Direct does not show that belief-based planning beats a strong rule.')

    z.page('A good candidate can still be ranked too low','13 / A concrete failure trace',
        '两边先报价75，卖方同样回120。BPG直接接受，OG继续慢让步最后90成交。当时BPG有2723个候选，其中也有OG日程，所以这个例子不是没生成好策略，而是模型低估了继续谈判。它只是可核查轨迹，不是全部任务上的因果归因。',['S02'])
    z.text('Task1, Qwen14B, seed 202611042. Budget = 150.',.72,1.58,11.8,.42,19,color=MUTED)
    z.box('Shared price history','Buyer offers 75\nSeller counters at 120',.55,2.26,3.5,2.45,BLUE)
    z.box('BPG','Accepts 120 immediately.\nFinal purchase: 120',4.32,2.26,4.07,2.45,AMBER)
    z.box('OG','Keeps conceding slowly.\nFinal purchase: 90',8.66,2.26,4.09,2.45,TEAL)
    z.text('2,723 candidates already include the OG schedule.\nPredicted value: immediate acceptance 71.82; best added reactive plan 62.07.',.73,5.08,11.8,.87,19)
    z.takeaway('Search cannot rescue a useful plan if the response model undervalues it.')

    z.page('The frozen improvement helps, but does not beat fair OG','14 / Versioned development',
        '我们保留了所有中间版本。条件模型和组合版在开发中没有达到更好结果，最后选的是一次半预算探测。冻结后主多卖方有改善，但多商品区间跨零；对公平OG没有稳定优势。不拿最好的开发seed充当最终结果。',['S10'])
    z.table(['Confirmed setting','Old BPG + handshake','BPG v1_probe','Fair OG'],[
        ['Q14 multi-seller','68.682','76.049','76.691'],
        ['Q14 multi-product','74.856','78.382','78.753']],widths=[3.7,3.0,2.8,2.7],rowh=.90,size=17)
    z.text('v1: one half-budget probe before the existing planner.\nConditional-response and combined variants remain archived as negative results.',.73,4.75,11.7,1.0,20)
    z.takeaway('Select on development, freeze before confirmation, preserve all versions.')

    pending=f'OS control: {d["llama_valid"]}/42 episodes in audited complete batches; still running.'
    if d['llama_complete']:pending=f'OS v4 complete: score {d["llama"]["groups"]["os_v4"]["mean_score"]:.3f}; paired analysis is available.'
    z.page('Llama transfer remains a difficult boundary','15 / Model-family transfer',
        'Llama没有参与拟合，但此前已经看过模型输出，所以不是首次盲测。完整BPG和OG确认集分别为42.314和55.641，BPG的token也更多。OS对照的状态动态读取快照，未完成前不拿部分均值与完整三种子并排。'+pending,['S10','S11'])
    z.table(['Frozen Llama cohort','BPG v1_probe','Fair OG'],[
        ['BuyerScore; 42 episodes each','42.314','55.641'],
        ['Positive-score agreements','23 / 42','29 / 42'],
        ['Buyer input + output tokens','718,401','649,302']],widths=[6.2,3.0,3.0],rowh=.83,size=18)
    z.text(pending,.72,5.30,11.85,.78,19,True,AMBER)
    z.takeaway('No Llama refitting; no established win over fair OG; not a new blind test.')

    z.page('Lower online token use is a qualified result','16 / Cost and outcome',
        '成本口径仅为买方输入加输出token，不是总成本。两个Q14确认集减少61.26%，但是BPG更早结束谈判也是调用减少的原因。离线训练成本另算，而且Llama上没有这个优势。不要把同等均值当作统计等效。',['S10','S22'])
    z.box('212,923','BPG buyer tokens\nQ14 multi-seller + multi-product\n84 episodes',.55,1.80,3.93,3.08,BLUE)
    z.box('549,604','Fair OG buyer tokens\nSame paired cohorts\n84 episodes',4.70,1.80,3.93,3.08,TEAL)
    z.box('61.26% lower','Online buyer tokens only.\nNot total training cost.\nNot a wall-clock guarantee.',8.85,1.80,3.93,3.08,AMBER)
    z.text('Q14 multi-seller: 3.52 rounds for BPG vs 7.05 for OG.\nLlama: the token advantage does not persist.',.73,5.24,11.7,.80,19)
    z.takeaway('Report utility, agreement quality, rounds and resource costs together.')

    z.page('Training-free inference is not the current winning story','17 / Data and fairness',
        '我们不微调基础买方LLM，但主方法使用拟合模型。AgenticPay基础产物有1164响应样本和隐藏底价训练标签，测试不能读隐藏底价。Simple免拟合小实验不如OG，AgenticPay单局学习三seed也未取得优势，因此不能写training-free。',['S01','S05','S12'])
    z.table(['Question','What the evidence says'],[
        ['Does the main method fine-tune the buyer LLM?','Usually no; it fits separate opponent models.'],
        ['Is offline task data used?','Yes: priors / response dynamics / some readers.'],
        ['Can single-game inference replace fitting?','No stable superiority shown in current trials.'],
        ['Are total resources matched to OS / RLVR?','No; disclose offline data and online cost.']],widths=[5.8,6.4],rowh=.90,size=17)
    z.takeaway('Use “no buyer-LLM fine-tuning,” not “no training.”')

    z.page('ANL: better safeguards, limited generalization','18 / Structured external environment',
        'ANL没有自然语言，是另一个结构化多对手协议。静态belief比较强，一部分原因是连续更新会错误降低接受目标。允许停止交易能解决一个目标数量例子的过度购买，但组合DP在独立确认集没有胜过静态。不要把诊断例子的1.0当泛化结果。',['S14','S15'])
    z.table(['Independent study','Static / reference','Modified version','Boulware'],[
        ['Belief guard; 60 episodes / arm','Old static: 0.7107','Guard: 0.7112','0.7252'],
        ['Continuation; 60 episodes / arm','Old static: 0.7655','DP: 0.7539','0.7704']],widths=[4.3,2.9,2.8,2.2],rowh=1.0,size=16)
    z.box('A mechanism is not a benchmark win','A fixed quantity diagnostic improves from 0.194 to 1.000 when the agent stops overbuying.\nThat gain does not generalize to the new-scenario confirmation set.',.55,4.27,12.2,1.72,AMBER)
    z.takeaway('ANL is a boundary / transfer study, not an official tournament ranking.')

    z.page('ANL: fitting was tested, and the gain is small','19 / Controlled training study',
        '452局研究已经完整做完：训练公开响应逻辑回归，再用训练集选planner参数，独立测试。所有受控版本共用规划核心。拟合只比未训练收缩模型高0.00454且区间跨零，和Boulware几乎同均值。样本正例少，低Brier不能说明预测已经好。',['S16','S17'])
    z.table(['Same planning core','Test utility'],[
        ['Static prediction','0.772434'],['Untrained shrinkage','0.776481'],
        ['Fitted response prediction','0.781019'],['Boulware2025','0.781759'],['RUFL2025 compatibility wrapper','0.683857']],widths=[8.7,3.5],rowh=.66,size=18)
    z.text('Fitted - untrained shrinkage: +0.00454; CI [-0.00027, 0.01351].',.73,5.92,11.7,.34,17,color=AMBER)
    z.takeaway('No established gain over Boulware. Retain the negative result.',y=6.46)

    z.page('The paper story should match the strongest evidence','20 / Wrapup decision',
        '最终建议把贡献集中在结构化搜索和可执行规划。正文用Simple/Arena和机制实验，AgenticPay展示外部应用、强基线与成本边界。ANL和免拟合负结果可放附录。剩余新实验是已授权的Llama OS；不为了追求显著性不断加seed或修改版本。',['S01','S08','S11','S21'])
    z.box('Core claim','Separate prediction, structured plan search and executable language.\n\nShow system gains and controlled candidate-coverage evidence.',.55,1.70,5.97,4.30,TEAL)
    z.box('Scope decisions','Finish the matched Llama OS control.\n\nDecide whether ANL belongs in the main paper or appendix.\n\nDo not promise universal wins.',6.78,1.70,5.97,4.30,AMBER)
    z.takeaway('Ready for a scope / story discussion; complete the remaining control honestly.')

    z.page('Historical AgenticPay results are not the final cohort','Appendix A / Earlier protocols',
        '旧111任务给出很强的系统收益，但full与frozen差异不显著；56任务联合版本也没有总体优势。它们与最终14任务三seed版本不同，不能混成同条件排行榜。多买方旧实验替换了全部买方，也不是目标买方竞争优势。',['S18','S19'])
    z.table(['Historical study','Finding','Limit'],[
        ['111 tasks: full vs native','74.7 vs 38.7; gain +36.0','Different cohort / version'],
        ['111 tasks: full vs frozen','Gain -0.5; CI [-5.0, 4.2]','No online-update gain shown'],
        ['56 tasks: joint vs pairwise','73.70 vs 74.59','No overall joint advantage'],
        ['Multi-buyer experiments','All buyers were replaced','Not focal-only competition']],widths=[4.2,4.1,3.9],rowh=.85,size=16)
    z.takeaway('Keep protocol, model, split and version visible in every result table.')

    z.page('Online-only variants have useful negative evidence','Appendix B / Prediction sources',
        'Simple的免离线拟合探索中online达到0.240，比Direct好，但低于OG0.495。AgenticPay三seed单局学习相对原context和OG也没有优势。两个新增seed是在看到开发负结果后补的，必须注明追加验证，不称预注册确认。',['S05','S12'])
    z.table(['Simple confirmation; 16 items','Reward'],[
        ['Direct','0.074'],['OS','0.130'],['OG with shared narrator','0.495'],['Online path prediction','0.240']],widths=[8.7,3.5],rowh=.68,size=18)
    z.text('AgenticPay: online learning - offline context = -9.914 / -10.470\nfor multi-seller / multi-product; both three-seed intervals include zero.',.73,5.35,11.7,.78,18)
    z.takeaway('A promising architecture is not evidence that online inference replaces fitting.')

    z.page('ANL training protocol and reproducibility checks','Appendix C / Audit details',
        '训练阶段与测试明确分开。32局采集加16校准开发、96参数搜索、56策略开发、252最终测试共452。Conceder未参与这次训练但以前见过。静态同参数一次异常的12次复核一致，原异常保留不解释为调参效果。',['S16','S17'])
    z.table(['Stage','Episodes','Purpose'],[
        ['Training collection','32','Public acceptance / counteroffer labels'],
        ['Calibration development','16','Check fitted response predictions'],
        ['Planner search','96','Four prespecified parameter combinations'],
        ['Policy development','56','Check frozen variants'],
        ['Final test','252','12 scenarios x 3 profiles x 7 methods']],widths=[4.4,1.5,6.3],rowh=.72,size=17)
    z.takeaway('12 targeted reruns agree; the old one-case discrepancy is disclosed.')

    z.page('Traceable artifacts, not an aggregate leaderboard','Appendix D / Reproduction',
        '所有正式结果可回到manifest、逐任务JSON、原始调用、成本和源码快照。PPT采用可编辑图表和表格，每页备注有证据路径。旧失败样本和负版本保留。查看实时Llama报告，不要为得到更高分重复运行已完成批次。',['S09','S11','S21','S22'])
    z.text('Final tables: runs/wrapup_final_20261107/\nLlama control: runs/llama_os_control_20261107/\nVersion snapshots: checkpoints/bpg_version_archive_20261104/',.73,1.85,11.8,1.43,20)
    z.box('What accompanies this deck','Chinese wrapup report, editable DOCX and PDF.\nChinese speaker notes for every slide.\nEvidence snapshot, table CSV, paired statistics and source hashes.',.55,3.72,12.2,2.10,TEAL)
    z.takeaway('Read the Chinese report for full provenance, training costs and limitations.')
    z.finish()
    return z


def plain(s):
    s=re.sub(r'\[([^\]]+)\]\([^)]+\)',r'\1',s)
    # CID Chinese PDF fonts do not reliably include U+2212. Preserve negative
    # values with a visible ASCII minus in both exported document formats.
    return s.replace('**','').replace('`','').replace('  ',' ').replace('\u2212','-')


def blocks(markdown):
    lines=markdown.splitlines();i=0
    while i<len(lines):
        line=lines[i].strip()
        if not line:i+=1;continue
        if line.startswith('|'):
            rows=[]
            while i<len(lines) and lines[i].strip().startswith('|'):
                values=[plain(v.strip()) for v in lines[i].strip().strip('|').split('|')]
                if not all(re.fullmatch(r'[-: ]+',v) for v in values):rows.append(values)
                i+=1
            yield 'table',rows;continue
        m=re.match(r'^(#{1,4})\s+(.+)',line)
        if m:yield 'h'+str(len(m[1])),plain(m[2]);i+=1;continue
        if line.startswith('- '):yield 'bullet',plain(line[2:]);i+=1;continue
        paragraph=[line];i+=1
        while i<len(lines) and lines[i].strip() and not lines[i].startswith(('#','|','- ')):
            paragraph.append(lines[i].strip());i+=1
        yield 'p',plain(' '.join(paragraph))


def export_report(markdown,d):
    items=list(blocks(markdown));doc=Document()
    sec=doc.sections[0];sec.top_margin=DI(.72);sec.bottom_margin=DI(.65);sec.left_margin=sec.right_margin=DI(.72)
    for name,size in [('Normal',10.5),('Title',23),('Heading 1',16),('Heading 2',13),('Heading 3',11.5)]:
        sty=doc.styles[name];sty.font.name='Calibri';sty.font.size=DP(size)
        sty._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'Microsoft YaHei')
    doc.styles['Normal'].paragraph_format.space_after=DP(6)
    footer=sec.footer.paragraphs[0];footer.text='BPG Wrapup  |  '+d['cutoff']+' CST  |  '
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    for kind,item in items:
        if kind.startswith('h'):doc.add_heading(item,0 if kind=='h1' else int(kind[1:])-1)
        elif kind=='table':
            table=doc.add_table(rows=1,cols=len(item[0]));table.style='Light Shading Accent 1'
            for j,value in enumerate(item[0]):table.rows[0].cells[j].text=value
            for row in item[1:]:
                cells=table.add_row().cells
                for j,value in enumerate(row):cells[j].text=value
            for row in table.rows:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        for run in p.runs:run.font.size=DP(9)
            doc.add_paragraph()
        else:doc.add_paragraph(item,style='List Bullet' if kind=='bullet' else None)
    doc.save(REPORT.with_suffix('.docx'))
    styles={
      'p':ParagraphStyle('p',fontName='STSong-Light',fontSize=10.5,leading=16,spaceAfter=7,wordWrap='CJK'),
      'bullet':ParagraphStyle('bullet',fontName='STSong-Light',fontSize=10.5,leading=16,spaceAfter=5,leftIndent=11,firstLineIndent=-8,wordWrap='CJK'),
      'h1':ParagraphStyle('title',fontName='STSong-Light',fontSize=23,leading=31,spaceAfter=15,textColor=colors.HexColor('#'+INK)),
      'h2':ParagraphStyle('section',fontName='STSong-Light',fontSize=15.5,leading=22,spaceBefore=13,spaceAfter=8,keepWithNext=True,textColor=colors.HexColor('#'+BLUE)),
      'h3':ParagraphStyle('sub',fontName='STSong-Light',fontSize=12.5,leading=19,spaceBefore=9,spaceAfter=5,keepWithNext=True),
      'cell':ParagraphStyle('cell',fontName='STSong-Light',fontSize=8.3,leading=12,wordWrap='CJK'),
      'head':ParagraphStyle('head',fontName='STSong-Light',fontSize=8.3,leading=12,wordWrap='CJK',textColor=colors.white)}
    story=[];available=A4[0]-92
    for kind,item in items:
        if kind=='table':
            n=len(item[0]);widths=[available/n]*n
            if n==2:widths=[available*.68,available*.32]
            elif n>=4:widths=[available*.28]+[available*.72/(n-1)]*(n-1)
            table=Table([[Paragraph(html.escape(v),styles['head' if i==0 else 'cell']) for v in row] for i,row in enumerate(item)],colWidths=widths,repeatRows=1,hAlign='LEFT')
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#'+INK)),
                ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#F1F5F9'),colors.white]),('VALIGN',(0,0),(-1,-1),'TOP'),
                ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7)]))
            story.extend([table,Spacer(1,10)])
        else:
            s=styles.get(kind,styles['p']);txt=html.escape(item)
            if kind=='bullet':txt='• '+txt
            story.append(Paragraph(txt,s))
    def decorate(c,doc):
        c.setFont('STSong-Light',8);c.setFillColor(colors.HexColor('#'+MUTED))
        c.drawString(46,26,'BPG 项目收尾报告 | '+d['cutoff']+' CST')
        c.drawRightString(A4[0]-46,26,str(doc.page))
    SimpleDocTemplate(str(REPORT.with_suffix('.pdf')),pagesize=A4,rightMargin=46,leftMargin=46,topMargin=40,bottomMargin=45,
        title='BPG 完整 Wrapup 报告',author='Negotiation project').build(story,onFirstPage=decorate,onLaterPages=decorate)


def validate_and_preview(z,d):
    import pymupdf as fitz
    check=Presentation(PPT);assert len(check.slides)==25
    assert all(s.notes_slide.notes_text_frame.text.strip() for s in check.slides)
    pdf=fitz.open(PREVIEW);assert len(pdf)==len(check.slides)
    report=fitz.open(REPORT.with_suffix('.pdf'))
    assert 'BPG' in report[0].get_text()
    previews=BUILD/'preview';previews.mkdir(exist_ok=True)
    from PIL import Image,ImageOps,ImageDraw
    thumbs=[]
    for i,page in enumerate(pdf):
        pix=page.get_pixmap(matrix=fitz.Matrix(.55,.55),alpha=False);im=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
        canvasim=Image.new('RGB',(im.width,im.height+23),'white');canvasim.paste(im,(0,0));ImageDraw.Draw(canvasim).text((8,im.height+4),f'Slide {i+1}',fill='black');thumbs.append(canvasim)
        if i in [3,9,10,11,12,14,15,18]:page.get_pixmap(matrix=fitz.Matrix(1.35,1.35),alpha=False).save(previews/f'slide_{i+1:02d}.png')
    tw,th=thumbs[0].size;montage=Image.new('RGB',(tw*4,th*math.ceil(len(thumbs)/4)),'#DCE3EC')
    for i,im in enumerate(thumbs):montage.paste(im,((i%4)*tw,(i//4)*th))
    montage.save(previews/'slides_montage.png')
    for i in [0,min(4,len(report)-1),len(report)-1]:report[i].get_pixmap(matrix=fitz.Matrix(1.3,1.3),alpha=False).save(previews/f'report_page_{i+1:02d}.png')
    files=[REPORT,REPORT.with_suffix('.pdf'),REPORT.with_suffix('.docx'),PPT,PREVIEW,NOTES]
    info=dict(cutoff=d['cutoff'],slide_count=len(check.slides),report_pages=len(report),native_editable_tables=sum(sh.has_table for s in check.slides for sh in s.shapes),
        ppt_text_shapes=sum(sh.has_text_frame for s in check.slides for sh in s.shapes),
        preview='Vector PDF generated from the same primitives; not a Microsoft PowerPoint rendering.',
        source_template=str(TEMPLATE),files={str(p):dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in files})
    (BUILD/'package_manifest.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
    print(json.dumps(info,ensure_ascii=False,indent=2))


if __name__=='__main__':
    d=snapshot();text=write_report(d);z=make_deck(d);export_report(text,d);validate_and_preview(z,d)

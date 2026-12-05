"""Editable overview: native PPT shapes, vector PDF and standalone SVG."""
import html
import math
from pptx.enum.shapes import MSO_CONNECTOR
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt
from reportlab.lib.colors import HexColor

GREEN='215D4B';INK='202F2A';MUTED='66766E';PALE='F4F7F1';SAGE='E4ECDD'
WHITE='FFFFFF';LIGHT='D9E6DE';ACCENT='B8DBAB'

NOTES='''这张图可以用一分半讲完。我们的核心问题是：怎样让对对手的预测真正改变买方的决策，而不只是产生一段对手分析？

先看左边。belief维护卖方底价的概率分布，从历史先验开始，结合实际行动、报价和语言更新；保留多种可能性，不把一个点估计当成事实。小柱图只是示意，不是实验数据。

中间是这次story的重点，刻意画得更宽。第一步覆盖策略空间：显式构造不同开价、终价和让步形状的路径，而不只是采样几句回复。第二步预测后果：对每条路径和各个成本假设，预测接受、还价或退出。第三步比较决策价值：按belief加权的预期收益排序，成交概率和谈崩风险进入评分，再与立即接受或退出比较。这里风险并不表示我们另学了一个风险惩罚项。

右边是执行。先锁定报价和动作，再生成自然语言，并检查预算、价格和成交协议。只执行当前一步，观察真实卖方回复后再更新、再规划。我们没有假设语言完全不影响结果，也没有精确展开所有未来对话和belief分支。

下方响应模型服务两个方向：对belief，它解释“在某种成本下为何看到这个回复”；对planner，它预测“如果我报这个价格，对方会怎样反应”。模型参数来自历史轨迹的离线拟合，在线变化的是当前对手belief。Simple和AgenticPay使用不同响应参数化；这张图描述价格谈判核心，不代表ANL也有自然语言generator，更不代表所有卖方线程都做联合最优规划。

最后收束story：我们希望论证显式候选、后果评估和受约束执行如何把预测转化为收益。已有控制实验更支持候选覆盖的价值；响应模型失配时，好计划也可能被错误排序。因此这张图讲可检验的决策机制，不宣称三个方框本身是首创，也不宣称belief已在所有环境带来收益。'''


class Figure:
    def __init__(self,deck):
        self.d=deck
        self.svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 960 540">',
                  '<title>BPG overview: understand, decide, express</title>',
                  '<desc>Cost belief feeds structured plan search and expected-return evaluation. A fitted response model supports belief updates and planning. A generator expresses the locked action. Real replies close the replanning loop. Small plots are schematic.</desc>']

    def rect(self,x,y,w,h,fill,line=None):
        self.d.rect(x,y,w,h,fill,line)
        self.svg.append(f'<rect x="{72*x}" y="{72*y}" width="{72*w}" height="{72*h}" fill="#{fill}" stroke="#{line or fill}" stroke-width="0.7"/>')

    def text(self,s,x,y,w,h,size=16,bold=False,color=INK):
        self.d.text(s,x,y,w,h,size,bold,color)
        from build_wrapup_package_20261107 import wrap
        lines=wrap(s,w*72-2,'DeckBold' if bold else 'Deck',size)
        for i,t in enumerate(lines):
            self.svg.append(f'<text x="{72*x}" y="{72*y+size*.94+i*size*1.16}" font-family="Arial, Liberation Sans, sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="#{color}">{html.escape(t)}</text>')

    def line(self,points,color=GREEN,width=1.3,arrow=False):
        p=self.d.pdf;p.setStrokeColor(HexColor('#'+color));p.setLineWidth(width)
        for (x,y),(xx,yy) in zip(points,points[1:]):
            sh=self.d.s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,Inches(x),Inches(y),Inches(xx),Inches(yy))
            sh.line.color.rgb=RGBColor.from_string(color);sh.line.width=Pt(width)
            p.line(x*72,(7.5-y)*72,xx*72,(7.5-yy)*72)
        self.svg.append('<polyline points="'+' '.join(f'{x*72},{y*72}' for x,y in points)+f'" fill="none" stroke="#{color}" stroke-width="{width}"/>')
        if arrow:
            (x,y),(xx,yy)=points[-2:];a=math.atan2(yy-y,xx-x)
            for off in [-.48,.48]:
                tip=(xx-.085*math.cos(a+off),yy-.085*math.sin(a+off))
                self.line([tip,(xx,yy)],color,width)


def draw_overview(z,svg_path):
    z.page('Understand -> decide -> express','Architecture overview',NOTES,['I01','S08','S02'],
           '哪些候选、后续策略和评分设计构成可检验的贡献？如何区分候选覆盖和预测准确性的作用？')
    # Replace the ordinary slide furniture with the reference's restrained green style.
    for sh in list(z.s.shapes):
        sh._element.getparent().remove(sh._element)
    z.checks=[c for c in z.checks if c['slide']!=z.n]
    f=Figure(z);f.rect(0,0,13.333333,7.5,WHITE)
    f.text('BPG  /  ARCHITECTURE OVERVIEW',.5,.24,12,.24,11,True,GREEN)
    f.text('Understand → decide → express',.5,.65,12.2,.58,31,True,INK)
    f.text('Turn uncertain opponent predictions into explicit plans and executable actions.',.52,1.29,12.1,.38,17,color=MUTED)

    f.rect(.5,1.93,12.33,.47,PALE)
    f.text('DECISION INPUT',.68,2.055,1.73,.23,12,True,GREEN)
    f.text('Public dialogue + offers     |     Own private budget     |     Round and deal rules',2.55,2.035,9.95,.29,14,color=MUTED)
    f.line([(2.04,2.40),(2.04,2.69)],GREEN,1.2,True)
    f.line([(6.66,2.40),(6.66,2.69)],GREEN,1.2,True)

    # The planner gets more width: it is the decision mechanism under discussion.
    f.rect(.5,2.70,3.10,2.92,PALE,'DEE5DA')
    f.rect(3.95,2.70,5.45,2.92,GREEN)
    f.rect(9.75,2.70,3.08,2.92,PALE,'DEE5DA')
    f.text('01  BELIEF',.70,2.93,2.7,.40,22,True,GREEN)
    f.text('Which costs remain plausible?',.70,3.48,2.7,.55,16,True,INK)
    f.text('Start with a prior. Update from\nactions, prices and language.',.70,4.10,2.7,.58,14,color=MUTED)
    for i,val in enumerate([.08,.19,.43,.79,1,.74,.41,.18,.07]):
        f.rect(.94+i*.235,5.16-val*.37,.14,val*.37,GREEN if i in [3,4,5] else 'AEC5B6')
    f.line([(.82,5.18),(3.30,5.18)],'8CA394',.7)
    f.text('A distribution, not one guess',.70,5.30,2.75,.23,12,True,GREEN)

    f.text('02  PLANNER',4.17,2.93,4.95,.40,22,True,WHITE)
    f.text('Which plan has the best expected outcome?',4.17,3.46,4.95,.36,17,False,LIGHT)
    xs=[4.17,5.90,7.63]
    for x in xs:f.rect(x,4.01,1.55,1.03,'F0F5ED')
    for x,title,body in zip(xs,['COVER','PREDICT','SELECT'],['Price paths +\ncontinuations','Accept, counter\nor exit','Belief-weighted\nexpected return']):
        f.text(title,x+.12,4.13,1.31,.23,13,True,GREEN)
        f.text(body,x+.12,4.49,1.31,.43,12,color=INK)
    f.line([(5.75,4.53),(5.87,4.53)],LIGHT,1.2,True)
    f.line([(7.48,4.53),(7.60,4.53)],LIGHT,1.2,True)
    f.text('Compare offer / accept / exit; execute one step.',4.17,5.27,4.95,.28,14,True,WHITE)

    f.text('03  GENERATOR',9.95,2.93,2.70,.40,21,True,GREEN)
    f.text('How should we say it?',9.95,3.48,2.7,.36,16,True,INK)
    f.text('Lock the action and price.\nWrite a grounded reply.\nCheck budget + deal protocol.',9.95,4.08,2.65,.95,14,color=MUTED)
    f.text('Send → observe → replan',9.95,5.30,2.65,.24,12,True,GREEN)
    f.line([(3.63,4.0),(3.92,4.0)],GREEN,1.8,True)
    f.line([(9.43,4.0),(9.72,4.0)],GREEN,1.8,True)

    # Only belief and planning consume the fitted response model directly.
    f.rect(.5,5.96,8.90,.66,SAGE)
    f.text('FITTED SELLER RESPONSE MODEL',.70,6.065,8.50,.24,13,True,GREEN)
    f.text('Learned from historical replies: explains observations and predicts candidate outcomes.',.70,6.36,8.50,.22,12,color=GREEN)
    f.line([(2.04,5.94),(2.04,5.66)],GREEN,1.1,True)
    f.line([(6.66,5.94),(6.66,5.66)],GREEN,1.1,True)

    f.line([(11.29,5.66),(11.29,6.84),(.28,6.84),(.28,2.165),(.46,2.165)],'8DA594',1.1,True)
    f.rect(3.36,6.70,5.60,.28,WHITE)
    f.text('REAL SELLER REPLY → update the belief and replan',3.49,6.72,5.36,.24,12,True,GREEN)
    f.svg.append('</svg>');svg_path.write_text('\n'.join(f.svg))


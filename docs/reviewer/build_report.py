"""Build a self-contained illustrated reviewer PDF from the frozen evidence.json.

No model calls and no writes to runs/. Requires matplotlib, markdown-it-py,
WeasyPrint, PyMuPDF and a Chinese font. See README_CN.md for the local command.
"""
import argparse
import json
import os
from pathlib import Path
import re

os.environ.setdefault('MPLCONFIGDIR', '/tmp/slm-harness-mpl')
ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ASSETS = HERE / 'assets'
LABELS = {
    'direct':'Direct', 'og':'OG', 'a_base':'A-base', 'a_cap':'A-cap',
    'a_feedback':'A-feedback', 'b_repaired_h6':'B-online',
    'b_repaired_frozen':'B-frozen', 'b_hybrid_monotone':'B-hybrid',
    'b_belief_proposal':'B-belief-proposal', 'b_llm_arbitrator':'B-arbitrator',
    'ab_residual':'AB-residual',
}
ORDER = [(a, 'numeric') for a in ('og','a_base','a_cap','a_feedback','b_repaired_h6','b_repaired_frozen','ab_residual')]
ORDER += [(a,m) for a in ('direct','b_hybrid_monotone','b_belief_proposal','b_llm_arbitrator') for m in ('buyer','buyer30')]
INK='#16324b'; TEAL='#16877c'; GOLD='#d29438'; RED='#bf5261'; BLUE='#387cb0'


def label(r):
    return LABELS[r['arm']] + ('' if r['model']=='numeric' else ' · '+('9B' if r['model']=='buyer' else '30B'))


def selected(e, persona='all'):
    ix={(r['arm'],r['model']):r for r in e['summaries'] if r['split']=='Dev62' and r['persona']==persona}
    return [ix[key] for key in ORDER]


def table(headers, rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join('---' for _ in headers)+'|']+['|'+'|'.join(map(str,r))+'|' for r in rows])


def figure_setup(font):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
        'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False,
        'axes.edgecolor':'#bccbd5','axes.labelcolor':INK,'text.color':INK,
        'xtick.color':INK,'ytick.color':INK,'svg.fonttype':'path','axes.unicode_minus':False,
        'svg.hashsalt':'bpg-review-20261206'})
    return plt


def diagrams(plt):
    from matplotlib.patches import FancyBboxPatch
    def canvas(height):
        fig,ax=plt.subplots(figsize=(10.4,height));ax.set_xlim(0,10.4);ax.set_ylim(0,height);ax.axis('off');return fig,ax
    def box(ax,x,y,w,h,title,body='',color=TEAL):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.025,rounding_size=.10',fc='#f0f6f8',ec=color,lw=1.2))
        ax.text(x+w/2,y+h*.70 if body else y+h*.5,title,ha='center',va='center',fontsize=12,color=color,weight='bold')
        if body:ax.text(x+w/2,y+h*.32,body,ha='center',va='center',fontsize=9.2,linespacing=1.7)
    def arrow(ax,start,end,color=INK):
        ax.annotate('',end,start,arrowprops=dict(arrowstyle='->',color=color,lw=1.5))
    def save(fig,name):
        fig.savefig(ASSETS/(name+'.svg'),bbox_inches='tight',pad_inches=.08,metadata={'Date':None});plt.close(fig)
    fig,ax=canvas(3.3)
    for x,t,b,c in [(0.1,'BELIEF','公开证据 → 行为假设',BLUE),(3.65,'PLANNER','受约束的候选与选择',TEAL),(7.2,'GENERATOR','锁定动作 → 对外表达',GOLD)]:box(ax,x,1.3,3,1.35,t,b,c)
    arrow(ax,(3.18,2),(3.6,2));arrow(ax,(6.72,2),(7.15,2));ax.text(5.2,.48,'本局反馈闭环  /  不访问卖家私有成本  /  每局重置',ha='center',fontsize=12)
    save(fig,'cover')
    fig,ax=canvas(2.3)
    for x,t,b,c in [(0.1,'历史 BPG','prior / 拟合 / 环境定制',BLUE),(3.65,'A vs B','固定控制 vs 在线评估',TEAL),(7.2,'AB + SLM','证据调节节奏；读 / 提 / 说',GOLD)]:box(ax,x,.6,3,1.25,t,b,c)
    arrow(ax,(3.18,1.25),(3.6,1.25));arrow(ax,(6.72,1.25),(7.15,1.25));save(fig,'story')
    fig,ax=canvas(4.7)
    box(ax,.1,3.35,3,1.1,'公开状态','商品 / Talk / 正式动作 / 轮数',BLUE)
    box(ax,3.65,3.35,3,1.1,'B：卖家响应模型','accept / counter / reject / walk',TEAL)
    box(ax,7.2,3.35,3,1.1,'P：候选与规划','可行域 + EV + 风险约束',TEAL)
    arrow(ax,(3.18,3.9),(3.6,3.9));arrow(ax,(6.72,3.9),(7.15,3.9))
    box(ax,7.2,1.65,3,1.05,'G：锁价表达','模板或自然语言',GOLD);arrow(ax,(8.7,3.3),(8.7,2.75))
    box(ax,3.65,1.65,3,1.05,'卖家 / 环境','原始响应 → 监管动作',BLUE);arrow(ax,(7.15,2.2),(6.7,2.2))
    arrow(ax,(3.6,2.2),(1.6,3.3));ax.text(1.65,2.03,'只回传公开内容',ha='center',fontsize=10)
    box(ax,3.65,.1,6.55,1,'独立评估器：可读取 C 与完整轨迹','隐藏成本和卖家 Thought 不进入买方决策',RED);arrow(ax,(5.2,1.6),(5.2,1.16),RED)
    save(fig,'architecture')
    fig,ax=canvas(3.4)
    box(ax,.1,1.3,2,1.2,'930 商品','本地 AmazonHistory',BLUE)
    box(ax,3,2,3,1.1,'First-128','反复评测的固定测试基准',GOLD)
    box(ax,3,.25,3,1.1,'补集 802','本轮不训练权重',TEAL)
    box(ax,7.1,.25,3.1,1.1,'Dev78 = 16 + 62','确定性哈希 + 类别轮询',TEAL)
    arrow(ax,(2.16,2),(2.95,2.5));arrow(ax,(2.16,1.55),(2.95,.8));arrow(ax,(6.05,.8),(7.05,.8))
    ax.text(8.6,2.5,'本轮新计划仅在开发集\nFirst-128 不自动执行',ha='center',va='center',fontsize=11,linespacing=1.8)
    save(fig,'data')
    fig,ax=canvas(3.6)
    box(ax,.1,2.1,3,1.15,'A 的中心节奏','.30B → .92B',BLUE)
    box(ax,3.65,2.1,3,1.15,'局内 B + 语言证据','分位数 / 不确定性 / readiness',TEAL)
    box(ax,7.2,2.1,3,1.15,'可行域与 6–8 个候选','预算 / 步长 / 余量 / 正式挂单',GOLD)
    arrow(ax,(3.15,2.7),(3.6,2.7));arrow(ax,(6.7,2.7),(7.15,2.7))
    box(ax,2.4,.2,5.7,1.15,'H6 EV − 偏离中心惩罚','锁定动作 → minimal 或 natural_v2',TEAL)
    arrow(ax,(8.7,2.05),(7.1,1.4));ax.text(.2,.75,'假说待测\n没有新整局分数',fontsize=10,color=RED,linespacing=1.7)
    save(fig,'trust')
    fig,ax=canvas(3.3)
    for x,t,b in [(.1,'配置 / pipeline','审核commit、门禁、阶段'),(3.65,'campaign / formal','任务、公共状态、环境'),(7.2,'agent / core / verbal','证据、候选、锁定动作')]:box(ax,x,1.9,3,1.1,t,b,TEAL)
    arrow(ax,(3.18,2.45),(3.6,2.45));arrow(ax,(6.72,2.45),(7.15,2.45))
    box(ax,.1,.1,3,1.1,'report / monitor','配对汇总、小时报告、前端',BLUE)
    box(ax,3.65,.1,3,1.1,'episodes + ledger','轨迹、哈希、原始调用',BLUE)
    box(ax,7.2,.1,3,1.1,'transport / serve','预算、缓存、专属模型服务',GOLD)
    arrow(ax,(8.7,1.85),(8.7,1.25));arrow(ax,(7.15,.65),(6.7,.65));arrow(ax,(3.6,.65),(3.15,.65));save(fig,'code')


def charts(plt,e):
    import numpy as np
    def save(fig,name):
        fig.savefig(ASSETS/(name+'.svg'),bbox_inches='tight',pad_inches=.06,metadata={'Date':None});plt.close(fig)
    fig,ax=plt.subplots(figsize=(10.4,2.55),layout='constrained');x=np.arange(4)
    for i,(name,vs,c) in enumerate([('OG',[.503,.376,.156,.005],BLUE),('Z3',[.569,.540,.281,.044],TEAL),('F3',[.557,.522,.308,.041],GOLD),('L3',[.601,.502,.319,.069],RED)]):ax.bar(x+(i-1.5)*.19,vs,.18,label=name,color=c)
    ax.set_xticks(x,['neutral','begging','insulting','unyielding']);ax.set_ylabel('历史 reward');ax.legend(ncol=4,fontsize=9,frameon=False);ax.set_ylim(0,.72);save(fig,'history_simple')
    fig,ax=plt.subplots(figsize=(10.4,2.15),layout='constrained')
    names=['官方14B · 27×2','guard30B · 28×2','后续27×2','更难14B neutral','更难30B neutral','更难14B unyielding']
    m=np.array([-2.07,.58,1.55,8.74,-2.14,-3.81]);lo=np.array([-4.57,.20,.77,-.62,-11.86,-9.23]);hi=np.array([1.42,1.13,2.44,18.53,5.50,.82])
    ax.errorbar(m,np.arange(6),xerr=np.array([m-lo,hi-m]),fmt='o',color=TEAL,capsize=3);ax.axvline(0,color=RED,lw=1,ls='--');ax.set_yticks(np.arange(6),names,fontsize=9);ax.invert_yaxis();ax.set_xlabel('历史 Δ BuyerScore 与 95% CI（不同协议分行展示）',fontsize=9);save(fig,'ap')
    rows=selected(e)
    fig,ax=plt.subplots(figsize=(10.4,2.35),layout='constrained')
    colors=[TEAL if r['model']=='numeric' else BLUE if r['model']=='buyer' else GOLD for r in rows]
    ax.bar(np.arange(15),[r['reward'] for r in rows],color=colors);ax.axhline(0,c=INK,lw=.7)
    ax.set_xticks(np.arange(15),[label(r) for r in rows],rotation=35,ha='right',fontsize=8);ax.set_ylabel('Dev62 reward');save(fig,'dev62')
    fig,ax=plt.subplots(figsize=(10.4,2.6),layout='constrained');ps=['neutral','begging','insulting']
    a=np.array([[r['reward'] for r in selected(e,p)] for p in ps]);im=ax.imshow(a,cmap='RdYlGn',aspect='auto',vmin=-.3,vmax=.7)
    ax.set_yticks(range(3),ps);ax.set_xticks(range(15),[label(r) for r in rows],rotation=40,ha='right',fontsize=8)
    for y in range(3):
        for x in range(15):ax.text(x,y,f'{a[y,x]:.2f}',ha='center',va='center',fontsize=8,color='#142d3e')
    fig.colorbar(im,ax=ax,fraction=.02,pad=.02,label='Reward');save(fig,'personas')
    fig,ax=plt.subplots(figsize=(10.4,2.45),layout='constrained');m=e['offline']['probes']['metrics'];x=np.arange(3)
    for offset,key,c,lab in [(-.22,'baseline',BLUE,'旧修复版预测'),(0,'damping',GOLD,'新阻尼预测')]:ax.bar(x+offset,[100*m[p+'/'+key]['predicted'][0] for p in ps],.20,color=c,label=lab)
    ax.bar(x+.22,[100*m[p+'/baseline']['observed'][0] for p in ps],.20,color=TEAL,label='真实单步响应')
    ax.plot([1.6,2.5],[6,6],ls='--',color=RED,label='insulting准入目标6%');ax.set_xticks(x,ps);ax.set_ylabel('接受率 (%)');ax.set_ylim(0,27);ax.legend(ncol=2,frameon=False,fontsize=9);save(fig,'calibration')


CSS = '''
@font-face {font-family: ReportCJK; src:url("__FONT__");}
@page {size:A4; margin:17mm 16mm 17mm;
 @top-left {content:"BPG / SLM HARNESS · REVIEW HANDOFF";font:8pt ReportCJK;color:#628091;}
 @top-right {content:"代码快照 8890c7f · 2026-12-06";font:8pt ReportCJK;color:#628091;}
 @bottom-left {content:"本地证据汇总 · 未启动新模型实验";font:8pt ReportCJK;color:#628091;}
 @bottom-right {content:counter(page) " / " counter(pages);font:8pt ReportCJK;color:#628091;}}
@page:first {@top-left{content:none} @top-right{content:none} @bottom-left{content:none}}
* {box-sizing:border-box}
body {font:10.1pt/1.65 ReportCJK,sans-serif;color:#203b50;margin:0;}
h1,h2,h3 {color:#143349;line-height:1.3;}
h2 {font-size:19pt;border-bottom:2px solid #16877c;padding-bottom:9px;margin:0 0 15px;bookmark-level:1;}
p {margin:10px 0;text-align:justify;orphans:3;widows:3;}
strong {font-weight:bold;color:#153d54;}
a {color:#147a80;text-decoration:none;overflow-wrap:anywhere;}
img {width:100%;height:auto;display:block;margin:12px 0;}
table {width:100%;border-collapse:collapse;font-size:8.55pt;line-height:1.5;margin:12px 0;table-layout:auto;}
thead {display:table-header-group;}
th {background:#163e53;color:white;text-align:left;font-weight:normal;padding:7px 7px;}
td {padding:6px 7px;border-bottom:1px solid #dbe4e9;vertical-align:top;overflow-wrap:anywhere;}
tr:nth-child(even) td {background:#f0f6f7;}
tr {break-inside:avoid;}
code {font-family:ReportCJK,sans-serif;font-size:.91em;background:#eef3f5;overflow-wrap:anywhere;word-break:break-all;}
pre {white-space:pre-wrap;background:#eef3f5;border-left:3px solid #16877c;padding:12px;font-size:8.7pt;line-height:1.6;}
pre code {background:none;}
.page {break-before:page;}
.cover h1 {font-size:35pt;margin:25px 0 12px;line-height:1.45;letter-spacing:.3px;}
.cover .eyebrow {font-size:11pt;letter-spacing:2px;color:#16877c;margin-top:15mm;}
.subtitle {font-size:13pt;color:#517284;line-height:1.9;}
.cover img {margin:30px 0 25px;}
.cover-meta {background:#edf5f6;border-left:4px solid #16877c;padding:18px;font-size:11pt;line-height:2;}
.cover-note {font-size:10pt;color:#915849;margin-top:20px;}
.callout {padding:12px 15px;background:#eaf5f2;border-left:4px solid #16877c;margin:15px 0;font-size:9.5pt;}
.toc {font-size:9pt;line-height:1.8;color:#597789;}
.toc a::after {content:"（第 " target-counter(attr(href), page) " 页）";}
'''


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--font',default=os.environ.get('BPG_REPORT_FONT','/tmp/bpg-NotoSansCJKsc-Regular.otf'))
    args=ap.parse_args();font=Path(args.font).resolve();assert font.is_file(), 'Pass an installed Chinese font with --font'
    e=json.loads((HERE/'evidence.json').read_text());ASSETS.mkdir(exist_ok=True)
    plt=figure_setup(font);diagrams(plt);charts(plt,e)
    for svg in ASSETS.glob('*.svg'):
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    md=(HERE/'REPORT_CN.template.md').read_text()
    rows=selected(e)
    aggregate=table(['方法 / 实际模型','Reward','成交率','成交数 / 372'],[[label(r),f"{r['reward']:.4f}",f"{r['deal_rate']:.1%}",str(r['deals'])+'/372'] for r in rows])
    md=md.replace('{{AGGREGATE_TABLE}}',aggregate)
    for persona in ['neutral','begging','insulting']:
        formatted=[]
        for r in selected(e,persona):
            formatted.append([label(r),f"{r['reward']:.4f}",f"{r['deal_rate']:.1%}",f"{r['low_offer_eps']/r['n']:.1%}",f"{r['low_accept_eps']/r['n']:.1%}",f"{r['losses']}/{r['deals']}" if r['deals'] else 'NA'])
        md=md.replace('{{'+persona.upper()+'_TABLE}}',table(['方法 / 实际模型','Reward','成交率','低价报价/局','低价接受/局','亏本/成交'],formatted))
    md=md.replace('<div class="toc"></div>','<div class="toc">快速定位：<a href="#chapter-04">环境</a> · <a href="#chapter-13">主结果</a> · <a href="#chapter-20">失败门禁</a> · <a href="#chapter-23">代码入口</a> · <a href="#chapter-26">审查流程</a></div>')
    (HERE/'REPORT_CN.md').write_text(md)
    from markdown_it import MarkdownIt
    from weasyprint import HTML
    renderer=MarkdownIt('commonmark',{'html':True}).enable('table')
    blocks=md.split('<!-- PAGE -->')
    rendered=[]
    for i,b in enumerate(blocks):
        body=renderer.render(b)
        body=re.sub(r'<h2>(\d\d)',lambda m:f'<h2 id="chapter-{m[1]}">{m[1]}',body)
        rendered.append('<section'+(' class="page"' if i else '')+'>'+body+'</section>')
    css=CSS.replace('__FONT__',font.as_uri())
    document='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>BPG / SLM Harness 外部审查交接报告</title><meta name="author" content="BPG research project"><style>'+css+'</style></head><body>'+''.join(rendered)+'</body></html>'
    (HERE/'report.html').write_text(document)
    output=ROOT/'report.pdf';HTML(string=document,base_url=str(HERE)).write_pdf(output)
    import pymupdf
    pdf=pymupdf.open(output);text='\n'.join(p.get_text() for p in pdf)
    assert '{{' not in text
    for required in ['10,872','3,276','gate_pass=false','B-belief-proposal','8890c7f','21','0.4513']:
        assert required in text,required
    headings=[];off_page=[];bookmarks=pdf.get_toc()
    assert len(bookmarks)==28, bookmarks
    for p in pdf:
        s=p.get_text();heads=[v[1] for v in bookmarks if v[2]==p.number+1]
        headings.append(dict(page=p.number+1,headings=heads,chars=len(s)))
        for b in p.get_text('blocks'):
            if b[0]<-1 or b[1]<-1 or b[2]>p.rect.width+1 or b[3]>p.rect.height+1:
                off_page.append(dict(page=p.number+1,bbox=b[:4]))
    assert not off_page, off_page
    validation=dict(pages=len(pdf),bytes=output.stat().st_size,text_chars=len(text),headings=headings,
        code_snapshot=e['code_commit'],model_calls=0,
        off_page_text_blocks=off_page, hyperlinks=sum(len(p.get_links()) for p in pdf),
        note='Text extraction and required-string checks; inspect rendered representative pages for layout.')
    (HERE/'pdf_validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(validation,ensure_ascii=False))


if __name__=='__main__':main()
